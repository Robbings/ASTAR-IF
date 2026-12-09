"""ASTAR module."""



import math
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ASTAR.utils.ablations import normalize_ablation_set


class GeoAnchorExtractor(nn.Module):
    """GeoAnchorExtractor implementation."""

    def __init__(
        self,
        grid_feature_dim: int,
        model_dim: int,
        num_anchors: int,
        attention_temperature: float = 0.7,
        coord_token_scale: float = 1.0,
        spatial_bias_scale: float = 2.0,
        anchor_prior_sigma: float = 0.35,
    ):
        super().__init__()
        self.model_dim = model_dim
        self.num_anchors = num_anchors
        self.attention_temperature = max(float(attention_temperature), 1e-3)
        self.coord_token_scale = float(coord_token_scale)
        self.spatial_bias_scale = float(spatial_bias_scale)
        self.anchor_prior_sigma = max(float(anchor_prior_sigma), 1e-3)

        self.grid_proj = nn.Sequential(
            nn.Linear(grid_feature_dim, model_dim),
            nn.GELU(),
            nn.Linear(model_dim, model_dim),
        )
        self.coord_proj = nn.Sequential(
            nn.Linear(10, model_dim),
            nn.GELU(),
            nn.Linear(model_dim, model_dim),
        )
        self.grid_norm = nn.LayerNorm(model_dim)
        self.query_seed = nn.Parameter(torch.randn(num_anchors, model_dim) * 0.02)
        self.anchor_coord_seed = nn.Parameter(self._build_initial_anchor_layout(num_anchors))

    def forward(
        self,
        grid_features: torch.Tensor,
        grid_coords_km: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        if grid_features.dim() != 2:
            raise ValueError(f"grid_features must be [M, D], got {tuple(grid_features.shape)}")
        if grid_coords_km.dim() != 2 or grid_coords_km.shape[-1] != 2:
            raise ValueError(f"grid_coords_km must be [M, 2], got {tuple(grid_coords_km.shape)}")
        if grid_features.shape[0] != grid_coords_km.shape[0]:
            raise ValueError("grid_features and grid_coords_km must share the same M dimension")

        coord_stats = self._normalize_coords(grid_coords_km)
        coord_features = self._build_coord_features(coord_stats["coords_norm"])
        coord_tokens = self.coord_proj(coord_features)
        grid_tokens = self._build_grid_tokens(grid_features, coord_tokens)

        anchor_prior_norm = self.anchor_coord_seed.tanh()
        anchor_prior_km = coord_stats["center"] + anchor_prior_norm * coord_stats["scale"]
        anchor_query = self.grid_norm(
            self.query_seed + self.coord_token_scale * self.coord_proj(self._build_coord_features(anchor_prior_norm))
        )

        logits = self._compute_logits(anchor_query, grid_tokens, coord_stats["coords_norm"], anchor_prior_norm)
        logits = logits / self.attention_temperature
        attention = torch.softmax(logits, dim=-1)

        anchor_semantics = torch.matmul(attention, grid_tokens)
        anchor_positions_km = torch.matmul(attention, grid_coords_km)
        orthogonal_loss = self._compute_orthogonal_loss(attention)

        return {
            "anchor_semantics": anchor_semantics,
            "anchor_positions_km": anchor_positions_km,
            "anchor_prior_positions_km": anchor_prior_km,
            "attention": attention,
            "orthogonal_loss": orthogonal_loss,
        }

    def _build_grid_tokens(self, grid_features, coord_tokens):
        return self.grid_norm(
            self.grid_proj(grid_features) + self.coord_token_scale * coord_tokens
        )

    def _compute_logits(self, anchor_query, grid_tokens, coords_norm, anchor_prior_norm):
        semantic_logits = torch.matmul(
            anchor_query, grid_tokens.transpose(0, 1)
        ) / math.sqrt(self.model_dim)
        spatial_distance_sq = (
            (coords_norm.unsqueeze(0) - anchor_prior_norm.unsqueeze(1)).pow(2).sum(dim=-1)
        )
        spatial_logits = -spatial_distance_sq / (2.0 * (self.anchor_prior_sigma ** 2))
        return semantic_logits + self.spatial_bias_scale * spatial_logits

    def _compute_orthogonal_loss(self, attention):
        attention_norm = F.normalize(attention, p=2, dim=-1)
        gram = torch.matmul(attention_norm, attention_norm.transpose(0, 1))
        identity = torch.eye(self.num_anchors, device=attention.device, dtype=attention.dtype)
        gram_error = gram - identity
        pair_count = max(self.num_anchors * max(self.num_anchors - 1, 1), 1)
        return gram_error.pow(2).sum() / pair_count

    def _build_coord_features(self, coords_norm):
        x = coords_norm[..., 0]
        y = coords_norm[..., 1]
        return torch.stack([
            x, y, x * y, x.pow(2), y.pow(2),
            torch.sin(math.pi * x), torch.sin(math.pi * y),
            torch.cos(math.pi * x), torch.cos(math.pi * y),
            torch.sqrt(x.pow(2) + y.pow(2) + 1e-6),
        ], dim=-1)

    def _normalize_coords(self, grid_coords_km):
        coord_min = grid_coords_km.min(dim=0).values
        coord_max = grid_coords_km.max(dim=0).values
        coord_center = (coord_min + coord_max) * 0.5
        coord_scale = ((coord_max - coord_min) * 0.5).clamp_min(1e-6)
        coords_norm = (grid_coords_km - coord_center) / coord_scale
        return {"coords_norm": coords_norm, "center": coord_center, "scale": coord_scale}

    def _build_initial_anchor_layout(self, num_anchors):
        if num_anchors <= 1:
            return torch.zeros(1, 2)
        angles = torch.linspace(0.0, 2.0 * math.pi, steps=num_anchors + 1)[:-1]
        radius = 0.75
        return torch.stack([radius * torch.cos(angles), radius * torch.sin(angles)], dim=-1)


class AnchorStateEncoder(nn.Module):
    """AnchorStateEncoder implementation."""

    def __init__(
        self,
        bg_hidden_dim,
        time_dim,
        model_dim,
        sigma_floor_km=0.1,
        gather_sigma_floor_km=5.0,
        ablation_mode=None,
    ):
        super().__init__()
        self.model_dim = model_dim
        self.sigma_floor_km = sigma_floor_km
        self.gather_sigma_floor_km = gather_sigma_floor_km
        self.ablation_tags = normalize_ablation_set(ablation_mode)

        station_input_dim = bg_hidden_dim + time_dim + 2
        self.station_context = nn.Sequential(
            nn.Linear(station_input_dim, model_dim), nn.GELU(), nn.Linear(model_dim, model_dim),
        )
        self.query_proj = nn.Linear(model_dim, model_dim, bias=False)
        self.key_proj = nn.Linear(model_dim, model_dim, bias=False)
        self.value_proj = nn.Linear(model_dim, model_dim, bias=False)
        self.state_fusion = nn.Sequential(
            nn.Linear(model_dim * 2, model_dim), nn.GELU(), nn.Linear(model_dim, model_dim),
        )
        self.emit_head = nn.Sequential(
            nn.Linear(model_dim, model_dim), nn.GELU(), nn.Linear(model_dim, model_dim),
        )
        self.station_norm = nn.LayerNorm(model_dim)
        self.emit_norm = nn.LayerNorm(model_dim)
        self.gather_sigma_head = nn.Linear(model_dim, 1)
        self.magnitude_head = nn.Linear(model_dim, 1)
        self.sigma_head = nn.Linear(model_dim, 1)
        self._init_physics_heads()

    def _init_physics_heads(self):
        nn.init.normal_(self.magnitude_head.weight, std=0.01)
        nn.init.constant_(self.magnitude_head.bias, 0.5)
        nn.init.normal_(self.sigma_head.weight, std=0.01)
        nn.init.constant_(self.sigma_head.bias, 2.0)

    def forward(self, anchor_semantics, anchor_positions_km, bg_hidden,
                observed_values, available_mask, time_features, station_coords_km):
        if time_features.dim() != 3:
            raise ValueError(f"time_features must be [B, L, T], got {tuple(time_features.shape)}")

        batch_size, num_stations, seq_len, _ = bg_hidden.shape
        if anchor_positions_km.dim() == 2:
            anchor_positions_km = anchor_positions_km.unsqueeze(0).expand(batch_size, -1, -1)
        if station_coords_km.dim() == 2:
            station_coords_km = station_coords_km.unsqueeze(0).expand(batch_size, -1, -1)

        gather_sigma_km = F.softplus(self.gather_sigma_head(anchor_semantics)).squeeze(-1) + self.gather_sigma_floor_km
        anchor_expand = anchor_semantics.unsqueeze(0).unsqueeze(0).expand(batch_size, seq_len, -1, -1)

        if "static_anchors_only" in self.ablation_tags:
            num_anchors = anchor_semantics.shape[0]
            dynamic_features = anchor_expand.new_zeros(batch_size, seq_len, num_anchors, self.model_dim)
            gather_attention = anchor_expand.new_zeros(batch_size, seq_len, num_anchors, num_stations)
            fused_state = anchor_expand.permute(0, 2, 1, 3)
        else:
            time_expand = time_features.unsqueeze(1).expand(-1, num_stations, -1, -1)
            if "no_time_feature" in self.ablation_tags:
                time_expand = torch.zeros_like(time_expand)
            station_inputs = torch.cat([
                bg_hidden, observed_values.unsqueeze(-1), available_mask.unsqueeze(-1), time_expand,
            ], dim=-1)
            station_ctx = self.station_norm(self.station_context(station_inputs)).permute(0, 2, 1, 3)

            value = self.value_proj(station_ctx)

            if "no_gather_content_attention" in self.ablation_tags:
                scores = station_ctx.new_zeros(
                    batch_size,
                    seq_len,
                    anchor_semantics.shape[0],
                    num_stations,
                )
            else:
                query = self.query_proj(anchor_semantics).unsqueeze(0).unsqueeze(0)
                key = self.key_proj(station_ctx)
                scores = torch.einsum(
                    "blkd,blnd->blkn",
                    query.expand(batch_size, seq_len, -1, -1),
                    key,
                )
                scores = scores / math.sqrt(self.model_dim)

            if "no_gather_distance_decay" not in self.ablation_tags:
                gather_sigma_sq = gather_sigma_km.view(1, -1, 1).pow(2).clamp_min(1e-6)
                gather_displacement = station_coords_km.unsqueeze(1) - anchor_positions_km.unsqueeze(2)
                gather_distance_sq = gather_displacement.pow(2).sum(dim=-1)
                spatial_bias = -gather_distance_sq / (2.0 * gather_sigma_sq)
                scores = scores + spatial_bias.unsqueeze(1)

            mask = available_mask.permute(0, 2, 1).unsqueeze(2).bool()
            scores = scores.masked_fill(~mask, -1e9)
            gather_attention = torch.softmax(scores, dim=-1) * mask.float()
            denom = gather_attention.sum(dim=-1, keepdim=True)
            gather_attention = torch.where(
                denom > 0,
                gather_attention / (denom + 1e-8),
                torch.zeros_like(gather_attention),
            )

            dynamic_features = torch.einsum("blkn,blnd->blkd", gather_attention, value)
            fused_state = anchor_expand + self.state_fusion(torch.cat([anchor_expand, dynamic_features], dim=-1))
            fused_state = fused_state.permute(0, 2, 1, 3)

        emit_feature = self.emit_norm(self.emit_head(fused_state))
        magnitude = F.softplus(self.magnitude_head(fused_state)).squeeze(-1)
        sigma_km = F.softplus(self.sigma_head(fused_state)).squeeze(-1) + self.sigma_floor_km

        return {
            "emit_feature": emit_feature, "magnitude": magnitude, "sigma_km": sigma_km,
            "dynamic_features": dynamic_features.permute(0, 2, 1, 3),
            "gather_attention": gather_attention.permute(0, 2, 1, 3),
            "gather_sigma_km": gather_sigma_km.unsqueeze(0).expand(batch_size, -1),
        }


class AnchorRenderer(nn.Module):
    """AnchorRenderer implementation."""

    def __init__(self, model_dim: int, ablation_mode=None, fixed_sigma_km=None):
        super().__init__()
        self.ablation_tags = normalize_ablation_set(ablation_mode)
        self.fixed_sigma_km = None if fixed_sigma_km is None else float(fixed_sigma_km)
        self.output_head = nn.Linear(model_dim, 1, bias=False)
        self.output_scale = nn.Parameter(torch.tensor(0.5))

    def forward(self, anchor_positions_km, station_coords_km, emit_feature, magnitude, sigma_km):
        batch_size, num_anchors, seq_len, _ = emit_feature.shape
        if anchor_positions_km.dim() == 2:
            anchor_positions_km = anchor_positions_km.unsqueeze(0).expand(batch_size, -1, -1)
        if station_coords_km.dim() == 2:
            station_coords_km = station_coords_km.unsqueeze(0).expand(batch_size, -1, -1)

        displacement = station_coords_km.unsqueeze(1) - anchor_positions_km.unsqueeze(2)
        distance_sq = displacement.pow(2).sum(dim=-1)
        if "fixed_sigma" in self.ablation_tags:
            fixed_sigma = 1.0 if self.fixed_sigma_km is None else self.fixed_sigma_km
            sigma_km_for_render = sigma_km.new_full(sigma_km.shape, fixed_sigma)
        else:
            sigma_km_for_render = sigma_km
        sigma_sq = sigma_km_for_render.unsqueeze(2).pow(2).clamp_min(1e-6)
        logits = -distance_sq.unsqueeze(-1) / (2.0 * sigma_sq)
        if "uniform_render" in self.ablation_tags:
            render_attn = torch.full_like(logits, 1.0 / max(num_anchors, 1))
        else:
            render_attn = F.softmax(logits, dim=1)

        magnitude_for_render = torch.ones_like(magnitude) if "no_magnitude" in self.ablation_tags else magnitude
        weights = magnitude_for_render.unsqueeze(2) * render_attn
        anchor_delta_features = weights.unsqueeze(-1) * emit_feature.unsqueeze(2)
        delta_features = anchor_delta_features.sum(dim=1)
        anchor_scalar = self.output_scale * self.output_head(emit_feature).squeeze(-1)
        anchor_prediction = self.output_scale * self.output_head(anchor_delta_features).squeeze(-1)
        residual_prediction = anchor_prediction.sum(dim=1)

        return {
            "delta_features": delta_features,
            "anchor_delta_features": anchor_delta_features,
            "anchor_scalar": anchor_scalar,
            "anchor_prediction": anchor_prediction,
            "residual_prediction": residual_prediction,
            "render_weights": weights,
            "render_attn": render_attn,
            "render_sigma_km": sigma_km_for_render,
            "output_scale": self.output_scale,
        }


class AnchorResidualBranch(nn.Module):
    """AnchorResidualBranch implementation."""

    def __init__(self, grid_feature_dim, bg_hidden_dim, time_dim, config):
        super().__init__()
        self.config = config
        self.num_anchors = int(config.get("num_anchors", 4))
        self.model_dim = int(config.get("model_dim", bg_hidden_dim))
        self.repulsion_radius_km = float(config.get("repulsion_radius_km", 5.0))
        self.sigma_floor_km = float(config.get("sigma_floor_km", 0.1))
        self.gather_sigma_floor_km = float(config.get("gather_sigma_floor_km", 5.0))
        self.bg_hidden_dim = int(bg_hidden_dim)
        self.time_dim = int(time_dim)

        from .anchor_ablations import create_geo_anchor_extractor
        self.geo_anchor_extractor = create_geo_anchor_extractor(
            config,
            grid_feature_dim=grid_feature_dim,
            model_dim=self.model_dim,
            num_anchors=self.num_anchors,
            attention_temperature=float(config.get("anchor_attention_temperature", 0.7)),
            coord_token_scale=float(config.get("anchor_coord_token_scale", 1.0)),
            spatial_bias_scale=float(config.get("anchor_spatial_bias_scale", 2.0)),
            anchor_prior_sigma=float(config.get("anchor_prior_sigma", 0.35)),
        )
        self.state_encoder = None
        self.renderer = None

        self.register_buffer("grid_features", None, persistent=False)
        self.register_buffer("grid_coords_km", None, persistent=False)
        self.register_buffer("station_coords_km", None, persistent=False)

    def _ensure_runtime_modules(self, device):
        if self.state_encoder is None:
            self.state_encoder = AnchorStateEncoder(
                bg_hidden_dim=self.bg_hidden_dim,
                time_dim=self.time_dim,
                model_dim=self.model_dim,
                sigma_floor_km=self.sigma_floor_km,
                gather_sigma_floor_km=self.gather_sigma_floor_km,
                ablation_mode=self.config.get("ablations", []),
            ).to(device)
        if self.renderer is None:
            self.renderer = AnchorRenderer(
                model_dim=self.model_dim,
                ablation_mode=self.config.get("ablations", []),
                fixed_sigma_km=float(self.config.get("fixed_sigma_km", self.sigma_floor_km)),
            ).to(device)

    def set_static_context(self, grid_features, grid_coords_km, station_coords_km):
        self.grid_features = grid_features.detach()
        self.grid_coords_km = grid_coords_km.detach()
        self.station_coords_km = station_coords_km.detach()

    def _compute_repulsion_loss(self, anchor_positions_km):
        pairwise = anchor_positions_km.unsqueeze(1) - anchor_positions_km.unsqueeze(0)
        distance = torch.norm(pairwise, dim=-1)
        mask = torch.triu(torch.ones_like(distance, dtype=torch.bool), diagonal=1)
        penalty = F.relu(self.repulsion_radius_km - distance)
        selected = penalty.masked_select(mask)
        return selected.mean() if selected.numel() > 0 else penalty.new_zeros(())

    def _compute_anchor_spread_stats(self, anchor_positions_km):
        pairwise = anchor_positions_km.unsqueeze(1) - anchor_positions_km.unsqueeze(0)
        distance = torch.norm(pairwise, dim=-1)
        mask = torch.triu(torch.ones_like(distance, dtype=torch.bool), diagonal=1)
        selected = distance.masked_select(mask)
        if selected.numel() == 0:
            zero = anchor_positions_km.new_zeros(())
            return {"anchor_mean_dist_km": zero, "anchor_min_dist_km": zero}
        return {"anchor_mean_dist_km": selected.mean(), "anchor_min_dist_km": selected.min()}

    def compute_regularization_losses(self, anchor_attention, anchor_positions_km, magnitude):
        attention_norm = F.normalize(anchor_attention, p=2, dim=-1)
        gram = torch.matmul(attention_norm, attention_norm.transpose(0, 1))
        identity = torch.eye(anchor_attention.shape[0], device=anchor_attention.device, dtype=anchor_attention.dtype)
        gram_error = gram - identity
        pair_count = max(anchor_attention.shape[0] * max(anchor_attention.shape[0] - 1, 1), 1)
        ortho_loss = gram_error.pow(2).sum() / pair_count
        return {
            "ortho": ortho_loss,
            "repulse": self._compute_repulsion_loss(anchor_positions_km),
            "sparse": magnitude.mean(),
            "smooth": self._compute_smoothness_loss(magnitude),
        }

    def _compute_smoothness_loss(self, magnitude):
        if magnitude.shape[-1] <= 1:
            return magnitude.new_zeros(())
        return (magnitude[:, :, 1:] - magnitude[:, :, :-1]).abs().mean()

    def forward(self, bg_hidden, bg_prediction, observed_values, available_mask, time_features,
                bg_hidden_context=None, bg_prediction_context=None):
        if self.grid_features is None or self.grid_coords_km is None or self.station_coords_km is None:
            raise RuntimeError("Static context is not set for AnchorResidualBranch")
        self._ensure_runtime_modules(bg_hidden.device)
        if bg_hidden_context is None:
            bg_hidden_context = bg_hidden
        if bg_prediction_context is None:
            bg_prediction_context = bg_prediction

        geo_outputs = self.geo_anchor_extractor(self.grid_features, self.grid_coords_km)
        state_outputs = self.state_encoder(
            anchor_semantics=geo_outputs["anchor_semantics"],
            anchor_positions_km=geo_outputs["anchor_positions_km"],
            bg_hidden=bg_hidden_context, observed_values=observed_values,
            available_mask=available_mask, time_features=time_features,
            station_coords_km=self.station_coords_km,
        )
        batch_size = bg_hidden.shape[0]
        anchor_positions_batch = geo_outputs["anchor_positions_km"].unsqueeze(0).expand(batch_size, -1, -1)
        render_outputs = self.renderer(
            anchor_positions_km=anchor_positions_batch, station_coords_km=self.station_coords_km,
            emit_feature=state_outputs["emit_feature"], magnitude=state_outputs["magnitude"],
            sigma_km=state_outputs["sigma_km"],
        )
        final_prediction = bg_prediction + render_outputs["residual_prediction"]
        regularization = self.compute_regularization_losses(
            geo_outputs["attention"], geo_outputs["anchor_positions_km"], state_outputs["magnitude"],
        )
        anchor_spread = self._compute_anchor_spread_stats(geo_outputs["anchor_positions_km"])

        return {
            "bg_prediction": bg_prediction,
            "residual_prediction": render_outputs["residual_prediction"],
            "final_prediction": final_prediction,
            "anchor_positions_km": anchor_positions_batch,
            "anchor_prior_positions_km": geo_outputs["anchor_prior_positions_km"].unsqueeze(0).expand(batch_size, -1, -1),
            "anchor_attention": geo_outputs["attention"],
            "anchor_semantics": geo_outputs["anchor_semantics"],
            "emit_feature": state_outputs["emit_feature"],
            "magnitude": state_outputs["magnitude"],
            "sigma_km": state_outputs["sigma_km"],
            "delta_features": render_outputs["delta_features"],
            "anchor_delta_features": render_outputs["anchor_delta_features"],
            "anchor_scalar": render_outputs["anchor_scalar"],
            "anchor_prediction": render_outputs["anchor_prediction"],
            "render_weights": render_outputs["render_weights"],
            "output_scale": render_outputs["output_scale"],
            "gather_attention": state_outputs["gather_attention"],
            "gather_sigma_km": state_outputs["gather_sigma_km"],
            "regularization_losses": regularization,
            "anchor_mean_dist_km": anchor_spread["anchor_mean_dist_km"],
            "anchor_min_dist_km": anchor_spread["anchor_min_dist_km"],
        }
