"""ASTAR module."""








import math

import torch

from .anchor import GeoAnchorExtractor


class GeoAnchor_NoSemanticLogits(GeoAnchorExtractor):
    """GeoAnchor_NoSemanticLogits implementation."""

    def _compute_logits(self, anchor_query, grid_tokens, coords_norm, anchor_prior_norm):
        spatial_distance_sq = (
            (coords_norm.unsqueeze(0) - anchor_prior_norm.unsqueeze(1)).pow(2).sum(dim=-1)
        )
        spatial_logits = -spatial_distance_sq / (2.0 * (self.anchor_prior_sigma ** 2))
        return self.spatial_bias_scale * spatial_logits


class GeoAnchor_NoSpatialLogits(GeoAnchorExtractor):
    """GeoAnchor_NoSpatialLogits implementation."""

    def _compute_logits(self, anchor_query, grid_tokens, coords_norm, anchor_prior_norm):
        return (
            torch.matmul(anchor_query, grid_tokens.transpose(0, 1))
            / math.sqrt(self.model_dim)
        )


class _GeoAnchor_FixedCoords(GeoAnchorExtractor):
    """_GeoAnchor_FixedCoords implementation."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.anchor_coord_seed.requires_grad_(False)

    def forward(self, grid_features, grid_coords_km):
        result = super().forward(grid_features, grid_coords_km)
        result["anchor_positions_km"] = result["anchor_prior_positions_km"]
        return result


class GeoAnchor_FixedUniform(_GeoAnchor_FixedCoords):
    """GeoAnchor_FixedUniform implementation."""

    def _build_initial_anchor_layout(self, num_anchors):
        if num_anchors <= 1:
            return torch.zeros(1, 2)
        side = math.ceil(math.sqrt(num_anchors))
        ticks = torch.linspace(-0.8, 0.8, steps=side)
        xs, ys = torch.meshgrid(ticks, ticks, indexing="ij")
        norm_positions = torch.stack([xs.reshape(-1), ys.reshape(-1)], dim=-1)[:num_anchors]
        return torch.atanh(norm_positions.clamp(-0.999, 0.999))


class GeoAnchor_FixedRandom(_GeoAnchor_FixedCoords):
    """GeoAnchor_FixedRandom implementation."""

    def _build_initial_anchor_layout(self, num_anchors):
        if num_anchors <= 1:
            return torch.zeros(1, 2)
        rng = torch.Generator()
        rng.manual_seed(0)
        norm_positions = torch.empty(num_anchors, 2).uniform_(-0.8, 0.8, generator=rng)
        return torch.atanh(norm_positions.clamp(-0.999, 0.999))


# ─── Registry ───────────────────────────────────────────────────────────────

GEO_ANCHOR_REGISTRY = {
    "default": GeoAnchorExtractor,
    "no_semantic_logits": GeoAnchor_NoSemanticLogits,
    "no_spatial_logits": GeoAnchor_NoSpatialLogits,
    "fixed_uniform": GeoAnchor_FixedUniform,
    "fixed_random": GeoAnchor_FixedRandom,
}


def create_geo_anchor_extractor(config: dict, **kwargs) -> GeoAnchorExtractor:
    """create_geo_anchor_extractor implementation."""
    variant = config.get("geo_anchor_variant", "default")
    cls = GEO_ANCHOR_REGISTRY.get(variant)
    if cls is None:
        available = ", ".join(sorted(GEO_ANCHOR_REGISTRY.keys()))
        raise ValueError(f"Unknown geo_anchor_variant '{variant}'. Available: {available}")
    instance = cls(**kwargs)
    if variant != "default":
        print(f"[Ablation] GeoAnchorExtractor variant: {variant} ({cls.__name__})")
    return instance
