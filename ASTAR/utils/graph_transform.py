"""Experimental adjacency matrix transforms.

The helpers here never rewrite cached dataset adjacency files or ReCP graph
files. Optional external adjacency loading replaces the in-memory matrix for a
single run only.
"""
from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _as_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    return bool(value)


def normalize_graph_transform_config(config: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Normalize a user graph-transform config.

    Supported config shapes:

    graph:
      enabled: true
      method: topk
      k: 8
      exclude_self: true
      normalize: row

    graph:
      enabled: true
      method: external
      path: data/recp_embeddings_bj/adj_geo.npy
      normalize: none
      add_self: false
    """
    if not config:
        return None

    method = str(config.get("method", config.get("type", "none"))).strip().lower()
    if method in {"adj_path", "external_path"}:
        method = "external"
    if method == "none" and ("path" in config or "adj_path" in config):
        method = "external"

    enabled = _as_bool(config.get("enabled"), default=method in {"topk", "row_topk", "external"})

    # Allow compact configs like {"k": 8}, {"top_k": 8}, or
    # {"enabled": true, "k": 8}.
    if "k" in config or "top_k" in config:
        enabled = True
        if method == "none":
            method = "topk"

    if not enabled or method in {"", "none", "identity", "off"}:
        return None
    if method not in {"topk", "row_topk", "external"}:
        raise ValueError(f"Unsupported graph transform method={method!r}; expected 'topk' or 'external'.")

    normalize = config.get("normalize", "none" if method == "external" else "row")
    if isinstance(normalize, bool):
        normalize = "row" if normalize else "none"
    normalize = str(normalize).strip().lower()
    if normalize not in {"row", "none", "false", "off"}:
        raise ValueError(f"Unsupported graph.normalize={normalize!r}; expected 'row' or 'none'.")

    if method == "external":
        path = config.get("path", config.get("adj_path"))
        if path is None:
            raise ValueError("graph external transform requires graph.path or graph.adj_path.")
        return {
            "method": "external",
            "path": str(path),
            "normalize": "none" if normalize in {"none", "false", "off"} else "row",
            "add_self": _as_bool(config.get("add_self"), default=False),
        }

    k_value = config.get("k", config.get("top_k"))
    if k_value is None:
        raise ValueError("graph top-k transform requires graph.k or graph.top_k.")
    k = int(k_value)
    if k < 1:
        raise ValueError(f"graph.k must be >= 1, got {k}.")

    return {
        "method": "topk",
        "k": k,
        "exclude_self": _as_bool(config.get("exclude_self"), default=True),
        "normalize": "none" if normalize in {"none", "false", "off"} else "row",
    }


def describe_adjacency(adj: np.ndarray) -> Dict[str, float]:
    matrix = np.asarray(adj, dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"Adjacency must be square, got shape={matrix.shape}.")

    n = matrix.shape[0]
    positive = matrix > 0
    row_degree = positive.sum(axis=1)
    row_sum = matrix.sum(axis=1)
    return {
        "nodes": float(n),
        "nnz": float(positive.sum()),
        "density": float(positive.sum() / max(n * n, 1)),
        "avg_row_degree": float(row_degree.mean()) if n else 0.0,
        "min_row_degree": float(row_degree.min()) if n else 0.0,
        "max_row_degree": float(row_degree.max()) if n else 0.0,
        "min_row_sum": float(row_sum.min()) if n else 0.0,
        "max_row_sum": float(row_sum.max()) if n else 0.0,
    }


def row_normalize(adj: np.ndarray) -> np.ndarray:
    matrix = np.asarray(adj, dtype=np.float32)
    row_sum = matrix.sum(axis=1, keepdims=True)
    safe_row_sum = row_sum.copy()
    safe_row_sum[safe_row_sum == 0] = 1.0
    return (matrix / safe_row_sum).astype(np.float32, copy=False)


def row_topk_sparsify(
    adj: np.ndarray,
    k: int,
    exclude_self: bool = True,
    normalize: bool = True,
) -> np.ndarray:
    """Keep each row's top-k positive edges, then optionally row-normalize."""
    matrix = np.asarray(adj, dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"Adjacency must be square, got shape={matrix.shape}.")

    n = matrix.shape[0]
    if n == 0:
        return matrix.copy()

    max_candidates = n - 1 if exclude_self else n
    k = min(max(1, int(k)), max(1, max_candidates))

    scores = matrix.copy()
    scores[~np.isfinite(scores)] = -np.inf
    if exclude_self:
        np.fill_diagonal(scores, -np.inf)

    order = np.argsort(scores, axis=1)[:, ::-1][:, :k]
    values = np.take_along_axis(matrix, order, axis=1)
    keep = np.isfinite(values) & (values > 0)

    sparse = np.zeros_like(matrix, dtype=np.float32)
    rows = np.arange(n)[:, None]
    sparse[rows, order] = np.where(keep, values, 0.0).astype(np.float32)
    if exclude_self:
        np.fill_diagonal(sparse, 0.0)

    if normalize:
        sparse = row_normalize(sparse)
    return sparse.astype(np.float32, copy=False)


def _resolve_external_path(path: str) -> Path:
    resolved = Path(path)
    if not resolved.is_absolute():
        resolved = PROJECT_ROOT / resolved
    return resolved


def load_external_adjacency(path: str) -> np.ndarray:
    """Load an external adjacency matrix for this run."""
    resolved = _resolve_external_path(path)
    if not resolved.exists():
        raise FileNotFoundError(f"External adjacency file not found: {resolved}")

    suffix = resolved.suffix.lower()
    if suffix == ".npy":
        matrix = np.load(resolved)
    elif suffix == ".npz":
        payload = np.load(resolved)
        if "adj" in payload:
            matrix = payload["adj"]
        elif "adj_mx" in payload:
            matrix = payload["adj_mx"]
        else:
            first_key = payload.files[0]
            matrix = payload[first_key]
    elif suffix in {".pk", ".pkl"}:
        with open(resolved, "rb") as file:
            matrix = pickle.load(file)
    else:
        raise ValueError(f"Unsupported external adjacency format: {resolved.suffix}")

    matrix = np.asarray(matrix, dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"External adjacency must be square, got shape={matrix.shape} from {resolved}")
    return matrix


def apply_graph_transform(
    adj: np.ndarray,
    config: Optional[Dict[str, Any]],
    name: str = "adj",
    verbose: bool = True,
) -> np.ndarray:
    normalized = normalize_graph_transform_config(config)
    if normalized is None:
        return np.asarray(adj, dtype=np.float32)

    before = describe_adjacency(adj)
    if normalized["method"] == "external":
        transformed = load_external_adjacency(normalized["path"])
        if transformed.shape != np.asarray(adj).shape:
            raise ValueError(
                f"External adjacency shape mismatch for {name}: "
                f"expected {np.asarray(adj).shape}, got {transformed.shape}"
            )
        if normalized["add_self"]:
            transformed = transformed.copy()
            np.fill_diagonal(transformed, 1.0)
        if normalized["normalize"] == "row":
            transformed = row_normalize(transformed)
        after = describe_adjacency(transformed)
        if verbose:
            print(
                f"[GraphTransform] {name}: external(path={normalized['path']}, "
                f"normalize={normalized['normalize']}, add_self={normalized['add_self']})"
            )
            print(
                f"[GraphTransform] {name}: density {before['density']:.4f} -> {after['density']:.4f}, "
                f"avg_row_degree {before['avg_row_degree']:.2f} -> {after['avg_row_degree']:.2f}, "
                f"row_sum [{after['min_row_sum']:.4f}, {after['max_row_sum']:.4f}]"
            )
        return transformed.astype(np.float32, copy=False)

    transformed = row_topk_sparsify(
        adj,
        k=normalized["k"],
        exclude_self=normalized["exclude_self"],
        normalize=normalized["normalize"] == "row",
    )
    after = describe_adjacency(transformed)

    if verbose:
        print(
            f"[GraphTransform] {name}: row_topk(k={normalized['k']}, "
            f"exclude_self={normalized['exclude_self']}, normalize={normalized['normalize']})"
        )
        print(
            f"[GraphTransform] {name}: density {before['density']:.4f} -> {after['density']:.4f}, "
            f"avg_row_degree {before['avg_row_degree']:.2f} -> {after['avg_row_degree']:.2f}, "
            f"row_sum [{after['min_row_sum']:.4f}, {after['max_row_sum']:.4f}]"
        )

    return transformed
