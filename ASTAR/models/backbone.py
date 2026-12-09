"""E2E backbone for anchor-aware spatio-temporal imputation."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ASTAR.utils.adj import compute_support_gwn
from ASTAR.models.layers import (
    Conv1d_with_init,
    TemporalLearning,
    SpatialLearning,
)
from ASTAR.utils.ablations import normalize_ablations, normalize_ablation_set


class STKImputer(nn.Module):
    def __init__(self, config, inputdim=1, target_dim=36):
        super().__init__()
        self.channels = int(config["channels"])
        self.feat_dim = int(config["feat_dim"])
        self.time_dim = int(config["time_dim"])
        self.use_spatial_attn = bool(config.get("use_spatial_attn", True))
        self.ablations = normalize_ablations(config.get("ablations", []))

        self.node_in_proj = nn.Sequential(
            nn.Linear(self.feat_dim, self.channels),
            nn.ReLU(),
            nn.Linear(self.channels, self.channels),
        )

        self.input_projection = Conv1d_with_init(inputdim, self.channels, 1)
        self.output_projection1 = Conv1d_with_init(self.channels, self.channels, 1)
        self.output_projection2 = Conv1d_with_init(self.channels, 1, 1)
        nn.init.zeros_(self.output_projection2.weight)

        # --- adjacency ---
        if "adj" in config and config["adj"] is not None:
            self.adj = config["adj"]
        else:
            raise ValueError("config['adj'] must be provided (pre-computed adjacency matrix).")

        self.device = config["device"]
        adj_dir = config.get("adj_dir", None)
        self.support = compute_support_gwn(
            self.adj,
            device=config["device"],
            dir_path=adj_dir,
            ablation_mode_list=self.ablations,
            seed=config["seed"],
            graph_transform=config.get("graph_transform"),
        )

        self.is_adp = config["is_adp"]
        if self.is_adp:
            node_num = self.adj.shape[0]
            self.nodevec1 = nn.Parameter(
                torch.randn(node_num, 10).to(self.device), requires_grad=True,
            ).to(self.device)
            self.nodevec2 = nn.Parameter(
                torch.randn(10, node_num).to(self.device), requires_grad=True,
            ).to(self.device)
            self.support.append([self.nodevec1, self.nodevec2])

        # --- E2E anchor residual (shared weights across layers) ---
        self.enable_anchor_residual = config.get("enable_anchor_residual", False)
        anchor_residual_config = dict(config.get("anchor_residual", {}))
        anchor_ablation_tags = normalize_ablations(anchor_residual_config.get("ablations", self.ablations))
        anchor_residual_config["ablations"] = anchor_ablation_tags
        self.shared_state_encoder = None
        self.shared_renderer = None

        if self.enable_anchor_residual:
            from ASTAR.models.anchor import AnchorStateEncoder, AnchorRenderer

            anchor_model_dim = int(anchor_residual_config.get("model_dim", self.channels))
            sigma_floor_km = float(anchor_residual_config.get("sigma_floor_km", 0.1))
            self.shared_state_encoder = AnchorStateEncoder(
                bg_hidden_dim=self.channels,
                time_dim=config["time_dim"],
                model_dim=anchor_model_dim,
                sigma_floor_km=sigma_floor_km,
                gather_sigma_floor_km=float(anchor_residual_config.get("gather_sigma_floor_km", 5.0)),
                ablation_mode=anchor_ablation_tags,
            )
            self.shared_renderer = AnchorRenderer(
                model_dim=anchor_model_dim,
                ablation_mode=anchor_ablation_tags,
                fixed_sigma_km=float(anchor_residual_config.get("fixed_sigma_km", sigma_floor_km)),
            )

        self.layers = nn.ModuleList(
            [
                STKBlock(
                    channels=self.channels,
                    time_dim=config["time_dim"],
                    nheads=config["nheads"],
                    target_dim=target_dim,
                    proj_t=config["proj_t"],
                    device=config["device"],
                    is_adp=config["is_adp"],
                    ablation_mode=self.ablations,
                    enable_anchor_residual=self.enable_anchor_residual,
                    anchor_config=anchor_residual_config if self.enable_anchor_residual else None,
                    use_spatial_attn=self.use_spatial_attn,
                )
                for _ in range(config["num_layers"])
            ]
        )

        # Assign shared encoder / renderer references to each block
        if self.enable_anchor_residual:
            for layer in self.layers:
                layer.anchor_state_encoder = self.shared_state_encoder
                layer.anchor_renderer = self.shared_renderer

    def _normalize_feature_embed(self, feature_embed, B, K, L):
        """Normalize feature_embed to [B, K, feat_dim].

        Handles several common shapes produced by get_side_info:
        - [K, feat_dim]
        - [B, K, feat_dim]
        - [B, L, K, feat_dim]
        - [B, feat_dim, K, L]
        """
        if feature_embed is None:
            return None

        if feature_embed.ndim == 2:
            # [K, F] -> [B, K, F]
            return feature_embed.unsqueeze(0).expand(B, -1, -1)

        if feature_embed.ndim == 3:
            # [B, K, F]
            return feature_embed

        if feature_embed.ndim == 4:
            if feature_embed.shape[1] == L and feature_embed.shape[2] == K:
                # [B, L, K, F] -> take any time-step
                return feature_embed[:, 0, :, :]
            if feature_embed.shape[2] == K and feature_embed.shape[3] == L:
                # [B, F, K, L] -> take any time-step
                return feature_embed[:, :, :, 0].permute(0, 2, 1)  # [B, K, F]

        raise ValueError(f"Unsupported feature_embed shape: {feature_embed.shape}")

    def forward(self, x, time_embed, feature_embed, anchor_context=None):
        """
        Args:
            x: (B, inputdim, K, L)
            time_embed: (B, L, time_dim)
            feature_embed: (B, K, feat_dim)
            anchor_context: optional dict for E2E anchor residual

        Returns:
            dict with keys ``prediction`` and ``last_layer_render_out``
        """
        B, inputdim, K, L = x.shape

        # 1) Input projection
        x_ = x.reshape(B, inputdim, K * L)
        x_ = self.input_projection(x_)
        x_ = F.relu(x_)
        x_ = x_.reshape(B, self.channels, K, L)

        # 2) Inject feature_embed once
        fe = self._normalize_feature_embed(feature_embed, B, K, L)  # [B, K, F]
        fe_c = self.node_in_proj(fe)                                 # [B, K, C]
        fe_c = fe_c.permute(0, 2, 1).unsqueeze(-1)                   # [B, C, K, 1]
        x_ = x_ + fe_c.expand(-1, -1, -1, L)                         # [B, C, K, L]

        # 3) Residual blocks
        skip = []
        last_layer_render_out = None
        for layer in self.layers:
            x_, skip_connection, layer_render_out = layer(
                x_, self.support, time_embed,
                anchor_context=anchor_context,
            )
            if layer_render_out is not None:
                last_layer_render_out = layer_render_out
            skip.append(skip_connection)

        # 4) Output head
        hidden_state = torch.sum(torch.stack(skip), dim=0) / math.sqrt(len(self.layers))
        x_ = hidden_state.reshape(B, self.channels, K * L)
        x_ = self.output_projection1(x_)
        x_ = F.relu(x_)
        x_ = self.output_projection2(x_)
        x_ = x_.reshape(B, K, L)

        return {
            "prediction": x_,
            "last_layer_render_out": last_layer_render_out,
        }


class STKBlock(nn.Module):
    def __init__(
        self,
        channels: int,
        time_dim: int,
        nheads: int,
        target_dim: int,
        proj_t: int,
        order: int = 2,
        include_self: bool = True,
        device=None,
        is_adp: bool = False,
        ablation_mode=None,
        enable_anchor_residual: bool = False,
        anchor_config: dict = None,
        use_spatial_attn: bool = True,
    ):
        super().__init__()

        self.channels = channels
        self.time_dim = time_dim
        self.enable_anchor_residual = enable_anchor_residual
        self.ablation_tags = normalize_ablation_set(ablation_mode)

        # Shared AnchorStateEncoder / AnchorRenderer references (set by STKImputer)
        self.anchor_state_encoder = None
        self.anchor_renderer = None

        self.time_pos_proj = Conv1d_with_init(time_dim, channels, 1)

        self.forward_time = TemporalLearning(channels=channels, nheads=nheads, is_cross=False)
        self.forward_feature = SpatialLearning(
            channels=channels,
            nheads=nheads,
            target_dim=target_dim,
            order=order,
            include_self=include_self,
            device=device,
            adj_file=None,
            proj_t=proj_t,
            is_cross=True,
            ablation_mode=ablation_mode,
            is_adp=is_adp,
            enable_anchor_residual=enable_anchor_residual,
            anchor_model_dim=anchor_config.get("model_dim") if anchor_config else None,
            use_spatial_attn=use_spatial_attn,
        )

        # Gated residual
        self.mid_projection = Conv1d_with_init(channels, 2 * channels, 1)
        self.output_projection = Conv1d_with_init(channels, 2 * channels, 1)

    def _normalize_time_embed(self, time_embed, B, K, L):
        """Normalize time_embed to [B, time_dim, K, L].

        Accepted inputs:
        - [B, L, time_dim]
        - [B, time_dim, 1, L] or [B, time_dim, K, L]
        """
        if time_embed is None:
            return None

        if time_embed.ndim == 3:
            # [B, L, T] -> [B, T, 1, L]
            time_embed = time_embed.permute(0, 2, 1).unsqueeze(2)

        if time_embed.ndim == 4:
            if time_embed.shape[2] == 1:
                time_embed = time_embed.expand(-1, -1, K, -1)
            return time_embed

        raise ValueError(f"Unsupported time_embed shape: {time_embed.shape}")

    def forward(self, x, support, time_embed=None, anchor_context=None):
        """
        Args:
            x: [B, C, K, L]
            support: list of adjacency supports
            time_embed: [B, L, time_dim] or [B, time_dim, 1, L]
            anchor_context: optional dict for E2E anchor residual

        Returns:
            (output, skip, layer_render_out) — always a 3-tuple
        """
        B, C, K, L = x.shape
        base_shape = x.shape

        # Flatten
        x_flat = x.reshape(B, C, K * L)
        y = x_flat

        # 1) Inject time positional encoding before temporal attention
        t = self._normalize_time_embed(time_embed, B, K, L)  # [B, T, K, L]
        if t is not None:
            t_flat = t.permute(0, 3, 2, 1).reshape(B, self.time_dim, K * L)
            y = y + self.time_pos_proj(t_flat)  # [B, C, K*L]

        # 2) Temporal attention
        if L > 1 and "no_temporal_attn" not in self.ablation_tags:
            y = self.forward_time(y, base_shape, itp_y=None)

        # 3) Anchor residual: run StateEncoder + Renderer before spatial GCN
        anchor_signal = None
        layer_render_out = None
        if (anchor_context is not None
                and self.anchor_state_encoder is not None
                and self.anchor_renderer is not None):
            state_out = self.anchor_state_encoder(
                anchor_semantics=anchor_context["anchor_semantics"],
                anchor_positions_km=anchor_context["anchor_positions_km"],
                bg_hidden=x.permute(0, 2, 3, 1),
                observed_values=anchor_context["observed_values"],
                available_mask=anchor_context["available_mask"],
                time_features=anchor_context["time_features"],
                station_coords_km=anchor_context["station_coords_km"],
            )
            layer_render_out = self.anchor_renderer(
                anchor_positions_km=anchor_context["anchor_positions_km"],
                station_coords_km=anchor_context["station_coords_km"],
                emit_feature=state_out["emit_feature"],
                magnitude=state_out["magnitude"],
                sigma_km=state_out["sigma_km"],
            )
            # delta_features [B, K, L, D] -> project to [B, C, K*L]
            sf = layer_render_out["delta_features"].reshape(B, K * L, -1)  # [B, K*L, D]
            spa_layer = self.forward_feature.feature_layer  # SpatialBranchFusion
            anchor_signal = spa_layer.anchor_signal_proj(sf)  # [B, K*L, C]
            anchor_signal = anchor_signal.permute(0, 2, 1)    # [B, C, K*L]

        # 4) Spatial GCN with anchor_signal
        y = self.forward_feature(
            y, base_shape, support,
            anchor_signal=anchor_signal,
        )

        # 5) Gated residual
        y = self.mid_projection(y)  # [B, 2C, K*L]
        gate, filt = torch.chunk(y, 2, dim=1)
        y = torch.sigmoid(gate) * torch.tanh(filt)  # [B, C, K*L]

        y = self.output_projection(y)  # [B, 2C, K*L]
        residual, skip = torch.chunk(y, 2, dim=1)

        residual = residual.reshape(B, C, K, L)
        skip = skip.reshape(B, C, K, L)

        out = (x + residual) / math.sqrt(2.0)

        return out, skip, layer_render_out
