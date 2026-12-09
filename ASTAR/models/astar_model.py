"""ASTAR top-level model for anchor-aware spatio-temporal imputation."""

import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ASTAR.models.backbone import STKImputer
from ASTAR.models.anchor import AnchorResidualBranch
from ASTAR.compatibility import normalize_config
from ASTAR.utils.ablations import normalize_ablations, normalize_ablation_set


class ASTAR(nn.Module):

    def __init__(self, config, device, adj):
        super().__init__()
        normalize_config(config)
        self.device = device
        self.config = config

        model_cfg = config["model"]
        self.target_dim = model_cfg["target_dim"]
        self.seq_len = model_cfg["seq_len"]
        self.emb_time_dim = model_cfg["time_emb_dim"]
        self.emb_feature_dim = model_cfg["feature_emb_dim"]
        self.emb_total_dim = self.emb_time_dim + self.emb_feature_dim
        self.recp_cfg = config.get("recp", {})
        self.use_recp_features = False
        self.freeze_recp = bool(self.recp_cfg.get("freeze", True))
        ablation_list = normalize_ablations(config.get("ablations", []))
        config["ablations"] = ablation_list

        self.embed_layer = nn.Embedding(
            num_embeddings=self.target_dim,
            embedding_dim=self.emb_feature_dim,
        )
        self.recp_proj = None

        # --- backbone config ---
        backbone_cfg = config["backbone"].copy()
        backbone_cfg["side_dim"] = self.emb_total_dim
        backbone_cfg["adj"] = adj
        backbone_cfg["device"] = device
        backbone_cfg["adj_dir"] = config.get("dataset", {}).get("adj_dir")
        backbone_cfg["ablations"] = ablation_list
        backbone_cfg["seed"] = config.get("seed", 42)
        backbone_cfg["feat_dim"] = self.emb_feature_dim
        backbone_cfg["time_dim"] = self.emb_time_dim
        backbone_cfg["graph_transform"] = config.get("graph", config.get("graph_transform"))

        # --- anchor residual pass-through ---
        self.anchor_cfg = dict(config.get("anchor", {}))
        self.anchor_cfg["ablations"] = ablation_list
        self.ablations = normalize_ablation_set(ablation_list)
        self.enable_anchor = bool(self.anchor_cfg.get("enabled", False))
        # Ablation: no_anchor disables the anchor branch entirely
        if "no_anchor" in self.ablations:
            self.enable_anchor = False
        if self.enable_anchor:
            backbone_cfg["enable_anchor_residual"] = True
            backbone_cfg["anchor_residual"] = self.anchor_cfg
        self.imputation_network = STKImputer(backbone_cfg, 1, self.target_dim)
        self.anchor_residual_branch = None
        if self.recp_cfg.get("enabled", True):
            self._init_recp_features(config)

        # --- dataset loader integration (optional) ---
        self.dataset_loader = None
        self.station_coords = None
        self.station_coords_km = None
        self.grid_embedding_2d = None
        self.grid_features_raw = None
        self.grid_coords_km = None
        self.anchor_grid_features = None
        self.anchor_grid_coords_km = None
        self.current_epoch = 0
        training_cfg = config.get("training", {})
        loss_cfg = training_cfg.get("loss", {})
        if loss_cfg is None:
            loss_cfg = {}
        if not isinstance(loss_cfg, dict):
            loss_cfg = {"type": loss_cfg}
        self.loss_type = str(
            loss_cfg.get("type", training_cfg.get("loss_type", "mse"))
        ).lower()
        self.huber_delta = float(
            loss_cfg.get("huber_delta", training_cfg.get("huber_delta", 1.0))
        )
        self.loss_mae_weight = float(
            loss_cfg.get("mae_weight", training_cfg.get("loss_mae_weight", 0.0))
        )

        dl_cfg = config.get("data_loader", {})
        if dl_cfg.get("enabled", False) or dl_cfg.get("use_dataset_loader", False):
            self._precompute_grid_size(config, device)
            self._init_dataset_loader(config)

    # ------------------------------------------------------------------
    # ReCP feature loading
    # ------------------------------------------------------------------

    def _load_recp_array(self, path, name):
        if not os.path.isfile(path):
            raise FileNotFoundError(f"{name} file not found: {path}")
        array = np.load(path)
        if array.ndim != 2:
            raise ValueError(f"{name} must be 2D, got shape={array.shape}")
        if array.shape[0] != self.target_dim:
            raise ValueError(
                f"{name} row count mismatch: expected {self.target_dim}, got {array.shape[0]}"
            )
        if not np.isfinite(array).all():
            raise ValueError(f"{name} contains NaN/Inf values: {path}")
        return array.astype(np.float32, copy=False)

    def _init_recp_features(self, config):
        embedding_dir = (
            self.recp_cfg.get("embedding_dir")
            or config.get("dataset", {}).get("embedding_dir")
        )
        if not embedding_dir:
            raise ValueError("ReCP features require dataset.embedding_dir or recp.embedding_dir")

        method = self.recp_cfg.get("mapping_method", "weighted_avg")
        k = int(self.recp_cfg.get("k", 10))
        station_file = self.recp_cfg.get(
            "station_embedding_file",
            f"station_embeddings_{method}_k{k}.npy",
        )
        spatial_file = self.recp_cfg.get("spatial_encoding_file", "spatial_encoding.npy")

        station_path = (
            station_file
            if os.path.isabs(station_file)
            else os.path.join(embedding_dir, station_file)
        )
        spatial_path = (
            spatial_file
            if os.path.isabs(spatial_file)
            else os.path.join(embedding_dir, spatial_file)
        )

        recp_emb = self._load_recp_array(station_path, "ReCP station embedding")
        spatial_enc = self._load_recp_array(spatial_path, "Spatial encoding")

        recp_tensor = torch.from_numpy(recp_emb).float()
        spatial_tensor = torch.from_numpy(spatial_enc).float()

        if self.freeze_recp:
            self.register_buffer("recp_station_emb", recp_tensor)
        else:
            self.recp_station_emb = nn.Parameter(recp_tensor)
        self.register_buffer("spatial_encoding", spatial_tensor)

        hidden_dim = int(self.recp_cfg.get("hidden_dim", 64))
        self.recp_proj = nn.Sequential(
            nn.Linear(recp_emb.shape[1] + spatial_enc.shape[1], hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, self.emb_feature_dim),
        )
        self.use_recp_features = True
        print(
            f"Loaded ReCP features: station={recp_emb.shape}, spatial={spatial_enc.shape}, "
            f"freeze={self.freeze_recp}"
        )

    # ------------------------------------------------------------------
    # Embeddings & side-info
    # ------------------------------------------------------------------

    def time_embedding(self, pos, d_model=128):
        pe = torch.zeros(pos.shape[0], pos.shape[1], d_model).to(self.device)
        position = pos.unsqueeze(2)
        div_term = 1 / torch.pow(
            10000.0, torch.arange(0, d_model, 2).to(self.device) / d_model
        )
        pe[:, :, 0::2] = torch.sin(position * div_term)
        pe[:, :, 1::2] = torch.cos(position * div_term)
        return pe

    def _build_feature_embed(self, embed_layer, batch_size, seq_len):
        feature_embed = embed_layer(torch.arange(self.target_dim, device=self.device))
        return feature_embed.unsqueeze(0).unsqueeze(0).expand(batch_size, seq_len, -1, -1)

    def get_side_info(self, observed_tp, cond_mask):
        B, K, L = cond_mask.shape
        time_embed = self.time_embedding(observed_tp, self.emb_time_dim)
        time_embed = time_embed.unsqueeze(2).expand(-1, -1, K, -1)
        if self.use_recp_features:
            combined = torch.cat([self.recp_station_emb, self.spatial_encoding], dim=-1)
            feature_embed = self.recp_proj(combined)
            feature_embed = feature_embed.unsqueeze(0).unsqueeze(0).expand(B, L, -1, -1)
        else:
            feature_embed = self._build_feature_embed(self.embed_layer, B, L)
        return time_embed, feature_embed

    def set_input_to_model(self, observed_data, cond_mask):
        return (cond_mask * observed_data).unsqueeze(1)
    # ------------------------------------------------------------------
    # Utility helpers
    # ------------------------------------------------------------------

    def _extract_time_features(self, time_embed):
        if time_embed.dim() == 4:
            return time_embed[:, :, 0, :]
        if time_embed.dim() == 3:
            return time_embed
        raise ValueError(f"Unsupported time_embed shape: {tuple(time_embed.shape)}")

    def _masked_mse(self, prediction, target, mask):
        residual = (prediction - target) * mask
        denom = mask.sum()
        return (residual ** 2).sum() / (denom if denom > 0 else 1)

    def _masked_mae(self, prediction, target, mask):
        residual = (prediction - target).abs() * mask
        denom = mask.sum()
        return residual.sum() / (denom if denom > 0 else 1)

    def _masked_huber(self, prediction, target, mask):
        delta = max(float(self.huber_delta), 1e-6)
        residual = (prediction - target).abs()
        quadratic = torch.minimum(residual, residual.new_tensor(delta))
        linear = residual - quadratic
        loss = 0.5 * quadratic.pow(2) / delta + linear
        denom = mask.sum()
        return (loss * mask).sum() / (denom if denom > 0 else 1)

    def _masked_training_loss(self, prediction, target, mask):
        """Main training and validation objective; the default is MSE."""
        loss_type = self.loss_type
        if loss_type in {"mse", "l2"}:
            base = self._masked_mse(prediction, target, mask)
        elif loss_type in {"mae", "l1"}:
            return self._masked_mae(prediction, target, mask)
        elif loss_type in {"huber", "smooth_l1", "smoothl1"}:
            base = self._masked_huber(prediction, target, mask)
        elif loss_type in {"mse_mae", "mae_mse"}:
            weight = min(max(self.loss_mae_weight, 0.0), 1.0)
            return (
                (1.0 - weight) * self._masked_mse(prediction, target, mask)
                + weight * self._masked_mae(prediction, target, mask)
            )
        elif loss_type in {"huber_mae", "mae_huber"}:
            weight = min(max(self.loss_mae_weight, 0.0), 1.0)
            return (
                (1.0 - weight) * self._masked_huber(prediction, target, mask)
                + weight * self._masked_mae(prediction, target, mask)
            )
        else:
            raise ValueError(
                "Unsupported training loss_type "
                f"'{self.loss_type}'. Use mse, mae, huber, mse_mae, or huber_mae."
            )

        weight = min(max(self.loss_mae_weight, 0.0), 1.0)
        if weight > 0.0:
            return (
                (1.0 - weight) * base
                + weight * self._masked_mae(prediction, target, mask)
            )
        return base

    def _resolve_target_mask(self, batch, observed_mask, cond_mask):
        if batch is not None and "target_mask" in batch:
            target_mask = batch["target_mask"].to(self.device).float()
            if target_mask.dim() != observed_mask.dim():
                raise ValueError(
                    f"Unexpected target_mask rank: got {tuple(target_mask.shape)}, "
                    f"expected rank {observed_mask.dim()}"
                )
            if target_mask.shape != observed_mask.shape:
                if (
                    target_mask.dim() == 3
                    and target_mask.shape[0] == observed_mask.shape[0]
                    and target_mask.shape[1] == observed_mask.shape[2]
                    and target_mask.shape[2] == observed_mask.shape[1]
                ):
                    target_mask = target_mask.permute(0, 2, 1)
                else:
                    raise ValueError(
                        f"Unexpected target_mask shape: got {tuple(target_mask.shape)}, "
                        f"expected {tuple(observed_mask.shape)}"
                    )
            return target_mask.clamp(0.0, 1.0)
        return (observed_mask * (1.0 - cond_mask)).clamp(0.0, 1.0)

    def _resolve_objective_mask(self, target_mask, cond_mask):
        """Choose the supervision mask used by the training objective.

        Validation and checkpoint selection always stay on held-out targets.  The
        ``loss_context_only`` ablation changes only the training objective to
        reconstruct already visible context values, providing a strong but
        explicit lower-bound control for masked-target supervision.
        """
        if self.training and "loss_context_only" in self.ablations:
            return cond_mask.clamp(0.0, 1.0)
        return target_mask

    def _main_loss_for_objective(self, main_loss):
        """Optionally remove primary reconstruction from the training objective."""
        if self.training and "no_reconstruction_loss" in self.ablations:
            return main_loss * 0.0
        return main_loss

    def _compute_regularization_loss(self, regularization):
        loss_weights = self.anchor_cfg.get("loss_weights", {})
        return (
            float(loss_weights.get("ortho", 0.0)) * regularization["ortho"]
            + float(loss_weights.get("repulse", 0.0)) * regularization["repulse"]
            + float(loss_weights.get("sparse", 0.0)) * regularization["sparse"]
            + float(loss_weights.get("smooth", 0.0)) * regularization["smooth"]
        )
    # ------------------------------------------------------------------
    # Anchor residual branch (lazy init)
    # ------------------------------------------------------------------

    def _get_anchor_static_context(self, batch=None):
        station_coords_km = getattr(self, "station_coords_km", None)
        grid_features = getattr(self, "anchor_grid_features", None)
        grid_coords_km = getattr(self, "anchor_grid_coords_km", None)
        if grid_features is None:
            grid_features = getattr(self, "grid_features_raw", None)
        if grid_coords_km is None:
            grid_coords_km = getattr(self, "grid_coords_km", None)

        if batch is not None:
            if station_coords_km is None and "station_coords_km" in batch:
                station_coords_km = batch["station_coords_km"].to(self.device).float()
                if station_coords_km.dim() == 3:
                    station_coords_km = station_coords_km[0]
            if grid_features is None and "grid_features" in batch:
                grid_features = batch["grid_features"].to(self.device).float()
                if grid_features.dim() == 3:
                    grid_features = grid_features[0]
            if grid_coords_km is None and "grid_coords_km" in batch:
                grid_coords_km = batch["grid_coords_km"].to(self.device).float()
                if grid_coords_km.dim() == 3:
                    grid_coords_km = grid_coords_km[0]

        return station_coords_km, grid_features, grid_coords_km

    def _ensure_anchor_branch(self, batch=None):
        if not self.enable_anchor:
            return

        station_coords_km, grid_features, grid_coords_km = (
            self._get_anchor_static_context(batch=batch)
        )
        if station_coords_km is None or grid_features is None or grid_coords_km is None:
            raise RuntimeError(
                "Anchor residual branch requires station_coords_km, "
                "grid_features, and grid_coords_km"
            )

        if self.anchor_residual_branch is None:
            self.anchor_residual_branch = AnchorResidualBranch(
                grid_feature_dim=grid_features.shape[-1],
                bg_hidden_dim=self.imputation_network.channels,
                time_dim=self.emb_time_dim,
                config=self.anchor_cfg,
            ).to(self.device)

        self.anchor_residual_branch.set_static_context(
            grid_features=grid_features,
            grid_coords_km=grid_coords_km,
            station_coords_km=station_coords_km,
        )
    # ------------------------------------------------------------------
    # Dataset loader
    # ------------------------------------------------------------------

    def _precompute_grid_size(self, config, device):
        try:
            from ASTAR.utils.guangzhou_loader import create_dataset_loader

            dl_cfg = config.get("data_loader", {})
            dataset_name = dl_cfg.get("dataset_name", "guangzhou")
            data_root = dl_cfg.get("data_root", None)
            embedding_dir = (
                dl_cfg.get("anchor_grid_dir")
                or dl_cfg.get("embedding_dir")
                or config.get("dataset", {}).get("embedding_dir")
            )
            anchor_loader_kwargs = {
                "grid_embedding_file": dl_cfg.get("anchor_grid_embedding_file"),
                "grid_coords_file": dl_cfg.get("anchor_grid_coords_file"),
                "station_coords_file": dl_cfg.get("anchor_station_coords_file"),
            }
            anchor_loader_kwargs = {k: v for k, v in anchor_loader_kwargs.items() if v}
            preserve_aspect_ratio = dl_cfg.get("preserve_aspect_ratio", True)
            target_grid_cells = dl_cfg.get("target_grid_cells", 1024)

            if preserve_aspect_ratio:
                temp_loader = create_dataset_loader(
                    dataset_name=dataset_name,
                    data_root=data_root,
                    device=str(device),
                    embedding_dir=embedding_dir,
                    loader_kwargs=anchor_loader_kwargs,
                )
                grid_h, grid_w = temp_loader.calculate_aspect_preserving_grid_size(
                    target_cells=target_grid_cells
                )
                dl_cfg["grid_h"] = grid_h
                dl_cfg["grid_w"] = grid_w
                del temp_loader

        except Exception as e:
            print(f"Warning: grid size precomputation failed: {e}")
            import traceback
            traceback.print_exc()

    def _init_dataset_loader(self, config):
        try:
            from ASTAR.utils.guangzhou_loader import create_dataset_loader

            dl_cfg = config.get("data_loader", {})
            dataset_name = dl_cfg.get("dataset_name", "guangzhou")
            data_root = dl_cfg.get("data_root", None)
            embedding_dir = (
                dl_cfg.get("anchor_grid_dir")
                or dl_cfg.get("embedding_dir")
                or config.get("dataset", {}).get("embedding_dir")
            )
            anchor_loader_kwargs = {
                "grid_embedding_file": dl_cfg.get("anchor_grid_embedding_file"),
                "grid_coords_file": dl_cfg.get("anchor_grid_coords_file"),
                "station_coords_file": dl_cfg.get("anchor_station_coords_file"),
            }
            anchor_loader_kwargs = {k: v for k, v in anchor_loader_kwargs.items() if v}
            preserve_aspect_ratio = dl_cfg.get("preserve_aspect_ratio", True)
            target_grid_cells = dl_cfg.get("target_grid_cells", 1024)
            interpolation = dl_cfg.get("grid_interpolation", "linear")
            self.dataset_loader = create_dataset_loader(
                dataset_name=dataset_name,
                data_root=data_root,
                device=str(self.device),
                embedding_dir=embedding_dir,
                loader_kwargs=anchor_loader_kwargs,
            )

            if preserve_aspect_ratio:
                grid_h, grid_w = self.dataset_loader.calculate_aspect_preserving_grid_size(
                    target_cells=target_grid_cells
                )
            else:
                grid_h = dl_cfg.get("grid_h", 32)
                grid_w = dl_cfg.get("grid_w", 32)

            self.grid_h = grid_h
            self.grid_w = grid_w
            self.station_coords_km = self.dataset_loader.get_station_coords_km(as_tensor=True)
            self.grid_features_raw = self.dataset_loader.get_grid_embedding(as_tensor=True)
            self.grid_coords_km = self.dataset_loader.get_grid_coords_km(as_tensor=True)

            self.station_coords = self.dataset_loader.get_station_coords(
                normalized=True, format='xy', as_tensor=True,
            )
            self.grid_embedding_2d = self.dataset_loader.get_grid_embedding_2d(
                grid_h=grid_h, grid_w=grid_w,
                as_tensor=True, interpolation=interpolation,
            )
            self.anchor_grid_features, self.anchor_grid_coords_km = (
                self.dataset_loader.get_regular_grid_context(
                    grid_h=grid_h, grid_w=grid_w,
                    as_tensor=True, interpolation=interpolation,
                )
            )

        except ImportError as e:
            print(f"Warning: cannot import dataset loader: {e}")
            self.dataset_loader = None
        except Exception as e:
            print(f"Warning: dataset loader init failed: {e}")
            import traceback
            traceback.print_exc()
            self.dataset_loader = None
    # ------------------------------------------------------------------
    # Data processing
    # ------------------------------------------------------------------

    def set_epoch(self, epoch):
        self.current_epoch = epoch

    def process_data(self, batch):
        observed_data = batch["observed_data"].to(self.device).float()
        observed_mask = batch["observed_mask"].to(self.device).float()
        observed_tp = batch["timepoints"].to(self.device).float()
        gt_mask = batch["gt_mask"].to(self.device).float()

        if "cond_mask" in batch:
            cond_mask = batch["cond_mask"].to(self.device).float()
        else:
            target_mask = batch["target_mask"].to(self.device).float()
            cond_mask = observed_mask - target_mask

        for_pattern_mask = None
        B = observed_data.shape[0]
        cut_length = torch.zeros(B).long().to(self.device)

        coeffs = None

        # (B, L, K) -> (B, K, L)
        observed_data = observed_data.permute(0, 2, 1)
        observed_mask = observed_mask.permute(0, 2, 1)
        gt_mask = gt_mask.permute(0, 2, 1)
        cond_mask = cond_mask.permute(0, 2, 1)

        if coeffs is not None:
            coeffs = coeffs.permute(0, 2, 1)

        return (
            observed_data, observed_mask, observed_tp, gt_mask, for_pattern_mask,
            cut_length, coeffs, cond_mask,
        )
    # ------------------------------------------------------------------
    # E2E anchor context builder
    # ------------------------------------------------------------------

    def _build_anchor_context(self, observed_data, cond_mask, time_embed):
        time_features = self._extract_time_features(time_embed)
        geo_out = self.anchor_residual_branch.geo_anchor_extractor(
            self.anchor_residual_branch.grid_features,
            self.anchor_residual_branch.grid_coords_km,
        )
        anchor_context = {
            "anchor_semantics": geo_out["anchor_semantics"],
            "anchor_positions_km": geo_out["anchor_positions_km"],
            "observed_values": observed_data * cond_mask,
            "available_mask": cond_mask,
            "time_features": time_features,
            "station_coords_km": self.anchor_residual_branch.station_coords_km,
        }
        return anchor_context, geo_out

    def _collect_e2e_diagnostics(self, last_render):
        diagnostics = {}

        gates = []
        for layer in getattr(self.imputation_network, "layers", []):
            feature_layer = getattr(getattr(layer, "forward_feature", None), "feature_layer", None)
            if feature_layer is None:
                continue
            if hasattr(feature_layer, "branch_gate_anchor_res"):
                gates.append(F.softplus(feature_layer.branch_gate_anchor_res).detach())
        if gates:
            diagnostics["branch_gate_anchor_res"] = torch.stack(gates).mean()

        if isinstance(last_render, dict) and "delta_features" in last_render:
            diagnostics["anchor_signal_norm"] = last_render["delta_features"].norm(dim=-1).mean().detach()

        return diagnostics

    # ------------------------------------------------------------------
    # E2E calc_loss
    # ------------------------------------------------------------------

    def calc_loss(self, observed_data, cond_mask, observed_mask,
                  time_embed, feature_embed, batch=None, is_train=1):
        model_input = self.set_input_to_model(observed_data, cond_mask)
        target_mask = self._resolve_target_mask(batch, observed_mask, cond_mask)

        if not self.enable_anchor:
            # Plain backbone (no anchor residual)
            imputation_output = self.imputation_network(
                model_input, time_embed, feature_embed,
            )
            if isinstance(imputation_output, dict):
                prediction = imputation_output["prediction"]
            else:
                prediction = imputation_output[0]
            return self._masked_mse(prediction, observed_data, target_mask)

        # --- E2E anchor-residual path ---
        self._ensure_anchor_branch(batch=batch)
        anchor_context, geo_out = self._build_anchor_context(
            observed_data, cond_mask, time_embed,
        )

        imputation_e2e = self.imputation_network(
            model_input, time_embed, feature_embed,
            anchor_context=anchor_context,
        )
        if isinstance(imputation_e2e, dict):
            prediction = imputation_e2e["prediction"]
            last_render = imputation_e2e.get("last_layer_render_out")
        else:
            prediction = imputation_e2e[0]
            last_render = imputation_e2e[2] if len(imputation_e2e) > 2 else None

        main_loss = self._masked_training_loss(prediction, observed_data, target_mask)
        objective_mask = self._resolve_objective_mask(target_mask, cond_mask)
        if objective_mask is target_mask:
            objective_main_loss = main_loss
        else:
            objective_main_loss = self._masked_training_loss(
                prediction, observed_data, objective_mask,
            )
        objective_main_loss = self._main_loss_for_objective(objective_main_loss)

        # Auxiliary residual loss: supervise the last-layer residual prediction.
        # Ablation: no_aux_loss disables this auxiliary supervision
        residual_aux_loss = observed_data.new_zeros(())
        last_residual_prediction = None
        if (
            "no_aux_loss" not in self.ablations
            and last_render is not None
            and "residual_prediction" in last_render
        ):
            last_residual_prediction = last_render["residual_prediction"]
            residual_target = observed_data - prediction.detach()
            aux_weight = float(self.anchor_cfg.get("aux_loss_weight", 0.1))
            residual_aux_loss = aux_weight * self._masked_training_loss(
                last_residual_prediction, residual_target, objective_mask,
            )

        repulse_loss = self.anchor_residual_branch._compute_repulsion_loss(
            geo_out["anchor_positions_km"]
        )
        regularization = {
            "ortho": geo_out.get("orthogonal_loss", observed_data.new_zeros(())),
            "repulse": repulse_loss,
            "sparse": observed_data.new_zeros(()),
            "smooth": observed_data.new_zeros(()),
        }
        reg_loss = self._compute_regularization_loss(regularization)

        total_loss = objective_main_loss + reg_loss + residual_aux_loss
        anchor_spread = self.anchor_residual_branch._compute_anchor_spread_stats(
            geo_out["anchor_positions_km"]
        )
        diagnostics = self._collect_e2e_diagnostics(last_render)
        anchor_output = {
            "final_prediction": prediction,
            "residual_prediction": (
                last_residual_prediction
                if last_residual_prediction is not None
                else observed_data.new_zeros(())
            ),
            "anchor_positions_km": geo_out["anchor_positions_km"].unsqueeze(0).expand(
                observed_data.shape[0], -1, -1
            ),
            "anchor_attention": geo_out["attention"],
            "anchor_semantics": geo_out["anchor_semantics"],
            "regularization_losses": regularization,
            "anchor_mean_dist_km": anchor_spread["anchor_mean_dist_km"],
            "anchor_min_dist_km": anchor_spread["anchor_min_dist_km"],
            "output_scale": (
                self.imputation_network.shared_renderer.output_scale
                if self.imputation_network.shared_renderer is not None
                else observed_data.new_zeros(())
            ),
            "residual_aux_loss": residual_aux_loss,
            "bg_prediction": prediction.detach(),  # E2E has no separate bg; use final for diagnostics
            "target_mask": target_mask,
            "station_coords_km": self.anchor_residual_branch.station_coords_km,
            "aux_loss": (reg_loss + residual_aux_loss),
        }
        anchor_output.update(diagnostics)
        anchor_output["loss_details"] = {
            "main": main_loss.detach(),
            "main_objective": objective_main_loss.detach(),
            "ortho": regularization["ortho"].detach(),
            "repulse": regularization["repulse"].detach(),
            "sparse": regularization["sparse"].detach(),
            "smooth": regularization["smooth"].detach(),
            "reg_total": reg_loss.detach(),
            "residual_aux": residual_aux_loss.detach(),
            "aux_total": (reg_loss + residual_aux_loss).detach(),
            "total": total_loss.detach(),
        }

        if is_train == 0:
            return {
                "loss": total_loss,
                "selection_loss": main_loss.detach(),
                "anchor_output": anchor_output,
                "influence_outputs": [],
                "loss_components": anchor_output["loss_details"],
            }
        return total_loss
    # ------------------------------------------------------------------
    # E2E predict (inference only)
    # ------------------------------------------------------------------

    def predict(self, observed_data, cond_mask, time_embed, feature_embed, batch=None):
        model_input = self.set_input_to_model(observed_data, cond_mask)

        if not self.enable_anchor:
            imputation_output = self.imputation_network(
                model_input, time_embed, feature_embed,
            )
            if isinstance(imputation_output, dict):
                prediction = imputation_output["prediction"]
            else:
                prediction = imputation_output[0]
            return prediction, {"final_prediction": prediction}

        self._ensure_anchor_branch(batch=batch)

        anchor_context, geo_out = self._build_anchor_context(
            observed_data, cond_mask, time_embed,
        )
        imputation_e2e = self.imputation_network(
            model_input, time_embed, feature_embed,
            anchor_context=anchor_context,
        )
        if isinstance(imputation_e2e, dict):
            prediction = imputation_e2e["prediction"]
        else:
            prediction = imputation_e2e[0]
        anchor_output = {
            "final_prediction": prediction,
            "residual_prediction": observed_data.new_zeros(()),
        }
        return prediction, anchor_output

    # ------------------------------------------------------------------
    # forward / evaluate
    # ------------------------------------------------------------------

    def forward(self, batch, is_train=1, return_anchor_outputs=False):
        (
            observed_data, observed_mask, observed_tp, gt_mask, for_pattern_mask,
            _, coeffs, cond_mask,
        ) = self.process_data(batch)

        time_embed, feature_embed = self.get_side_info(observed_tp, cond_mask)

        output = self.calc_loss(
            observed_data, cond_mask, observed_mask,
            time_embed, feature_embed,
            batch=batch,
            is_train=0 if return_anchor_outputs else is_train,
        )
        return output

    def evaluate(self, batch, n_samples=1):
        (
            observed_data, observed_mask, observed_tp, gt_mask, _,
            cut_length, coeffs, cond_mask,
        ) = self.process_data(batch)

        with torch.no_grad():
            target_mask = self._resolve_target_mask(batch, observed_mask, cond_mask)
            time_embed, feature_embed = self.get_side_info(observed_tp, cond_mask)

            predicted_data, _ = self.predict(
                observed_data, cond_mask, time_embed, feature_embed, batch=batch,
            )

            imputed_result = observed_data * cond_mask + predicted_data * (1 - cond_mask)
            samples = imputed_result.unsqueeze(1)

        return samples, observed_data, target_mask, observed_mask, observed_tp
