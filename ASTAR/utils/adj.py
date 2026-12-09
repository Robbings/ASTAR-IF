"""ASTAR module."""



from __future__ import annotations

import os
from typing import List, Optional

import numpy as np
import torch
import scipy.sparse as sp

from ASTAR.utils.ablations import normalize_ablations
from ASTAR.utils.graph_transform import apply_graph_transform


def asym_adj(adj):
    """asym_adj implementation."""
    adj = sp.coo_matrix(adj)
    rowsum = np.array(adj.sum(1)).flatten()
    d_inv = np.power(rowsum, -1).flatten()
    d_inv[np.isinf(d_inv)] = 0.0
    d_mat = sp.diags(d_inv)
    return np.asarray(d_mat.dot(adj).astype(np.float32).todense())


def _load_adj_npy(dir_path: str, adj_type: str = "adj_sem") -> np.ndarray:
    file_path = os.path.join(dir_path, f"{adj_type}.npy")
    adj = np.load(file_path)
    if adj.ndim != 2 or adj.shape[0] != adj.shape[1]:
        raise ValueError(f"Adjacency must be square, got shape={adj.shape} from {file_path}")
    return adj.astype(np.float32, copy=False)


def _infer_knn_k(adj: np.ndarray) -> int:
    deg = (adj > 0).sum(axis=1)
    k = int(np.median(deg))
    return max(1, k)


def _random_knn_adj(
    n: int, k: int, rng: np.random.Generator, weight_pool: Optional[np.ndarray] = None
) -> np.ndarray:
    if n <= 1:
        return np.zeros((n, n), dtype=np.float32)
    k = max(1, min(int(k), n - 1))
    A = np.zeros((n, n), dtype=np.float32)
    nodes = np.arange(n)
    for i in range(n):
        candidates = np.delete(nodes, i)
        nbrs = rng.choice(candidates, size=k, replace=False)
        if weight_pool is None or weight_pool.size == 0:
            w = rng.random(size=k, dtype=np.float32)
        else:
            w = rng.choice(weight_pool, size=k, replace=True).astype(np.float32)
        A[i, nbrs] = w
    A = np.maximum(A, A.T)
    np.fill_diagonal(A, 0.0)
    return A


def get_ablation_mode(config_list, ablation_type, is_list=False):
    """get_ablation_mode implementation."""
    ablation_config = {
        "spatial_ablation": {"no_attn", "no_gcn"},
        "graph_ablation": {"unit", "random"},
    }
    valid_tags = ablation_config.get(ablation_type, set())
    anchor = config_list if is_list else (config_list or {})
    user_tags = normalize_ablations(anchor)
    return [tag for tag in user_tags if tag in valid_tags]


def compute_support_gwn(
    adj=None,
    device=None,
    dir_path: Optional[str] = None,
    ablation_mode_list: Optional[List] = None,
    seed: int = 42,
    k_geo: Optional[int] = None,
    k_sem: Optional[int] = None,
    graph_transform: Optional[dict] = None,
):
    """compute_support_gwn implementation."""
    if dir_path is None:
        raise ValueError("dir_path is required for compute_support_gwn")

    ablation_mode = get_ablation_mode(ablation_mode_list, "graph_ablation", is_list=True)
    ablation_mode = ablation_mode[0] if ablation_mode else None

    adj_geo = _load_adj_npy(dir_path, "adj_geo")
    adj_sem = _load_adj_npy(dir_path, "adj_sem")

    n = adj_geo.shape[0]
    if adj_sem.shape[0] != n:
        raise ValueError(
            f"adj_geo and adj_sem must have same shape, got {adj_geo.shape} vs {adj_sem.shape}"
        )

    if ablation_mode == "unit":
        adj_geo = np.zeros((n, n), dtype=np.float32)
        adj_sem = np.zeros((n, n), dtype=np.float32)
    elif ablation_mode == "random":
        if k_geo is None:
            k_geo = _infer_knn_k(adj_geo)
        if k_sem is None:
            k_sem = _infer_knn_k(adj_sem)
        rng_geo = np.random.default_rng(seed)
        rng_sem = np.random.default_rng(seed + 1)
        adj_geo = _random_knn_adj(n, k_geo, rng_geo, weight_pool=None)
        adj_sem = _random_knn_adj(n, k_sem, rng_sem, weight_pool=None)

    adj_geo = apply_graph_transform(
        adj_geo,
        graph_transform,
        name=f"{dir_path}.adj_geo",
    )
    adj_sem = apply_graph_transform(
        adj_sem,
        graph_transform,
        name=f"{dir_path}.adj_sem",
    )

    adj_mx = [asym_adj(adj_geo), asym_adj(adj_sem)]
    support = [torch.tensor(m, dtype=torch.float32, device=device) for m in adj_mx]
    return support
