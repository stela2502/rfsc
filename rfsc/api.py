from __future__ import annotations

from importlib import import_module
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse


def _load_backend(module_name: str = "rfsc") -> Any:
    try:
        return import_module(module_name)
    except ImportError as exc:
        raise ImportError(
            "Could not import the Rust backend module 'rfsc'. Build and install "
            "the PyO3/maturin extension first so Python can import it."
        ) from exc


def _select_matrix(adata: Any, layer: str | None, use_raw: bool) -> Any:
    if layer is not None:
        if layer not in adata.layers:
            raise KeyError(f"Layer '{layer}' is not present in adata.layers")
        return adata.layers[layer]

    if use_raw:
        if adata.raw is None:
            raise ValueError("use_raw=True was requested but adata.raw is None")
        return adata.raw.X

    return adata.X


def _normalize_backend_result(result: Any) -> tuple[np.ndarray | None, np.ndarray]:
    distance = None
    labels = None

    if isinstance(result, dict):
        distance = result.get("distance")
        labels = result.get("labels")
    elif isinstance(result, tuple) and len(result) == 2:
        distance, labels = result
    else:
        labels = result

    if labels is None:
        raise ValueError("Rust backend returned no cluster labels")

    labels = np.asarray(labels)
    if distance is not None:
        distance = np.asarray(distance, dtype=np.float32)

    return distance, labels


def rfclust(
    adata: Any,
    cluster_name: str,
    k: int = 10,
    *,
    layer: str | None = None,
    use_raw: bool = False,
    n_trees: int = 500,
    n_forests: int = 500,
    seed: int = 1,
    backend_module: str = "rfsc",
    copy: bool = False,
):
    """
    Cluster cells in an AnnData object using a Rust rfsc backend.

    Parameters
    ----------
    adata
        AnnData-like object.
    cluster_name
        Column name to create in ``adata.obs``.
    k
        Number of clusters.
    layer
        Optional layer name to use instead of ``adata.X``.
    use_raw
        Use ``adata.raw.X`` instead of ``adata.X``.
    n_trees
        Number of trees per forest for the Rust backend.
    n_forests
        Number of forests or repetitions for the Rust backend.
    seed
        Random seed passed to the Rust backend.
    backend_module
        Import name of the Rust extension module.
    copy
        If True, operate on a copy and return it.

    Returns
    -------
    AnnData-like object
        The mutated object, or its copy if ``copy=True``.
    """
    if k < 2:
        raise ValueError("k must be at least 2")

    if copy:
        adata = adata.copy()
    elif getattr(adata, "is_view", False):
        adata = adata.copy()

    matrix = _select_matrix(adata, layer=layer, use_raw=use_raw)
    backend = _load_backend(backend_module)

    if sparse.issparse(matrix):
        if not sparse.isspmatrix_csr(matrix):
            matrix = matrix.tocsr()

        result = backend.cluster_csr(
            matrix.indptr.astype(np.int64, copy=False).tolist(),
            matrix.indices.astype(np.int64, copy=False).tolist(),
            matrix.data.astype(np.float32, copy=False).tolist(),
            int(matrix.shape[0]),
            int(matrix.shape[1]),
            int(k),
            int(n_trees),
            int(n_forests),
            int(seed),
        )
    else:
        dense = np.asarray(matrix, dtype=np.float32, order="C")
        result = backend.cluster_dense(
            dense.tolist(),
            int(k),
            int(n_trees),
            int(n_forests),
            int(seed),
        )

    distance, labels = _normalize_backend_result(result)

    if labels.shape[0] != adata.n_obs:
        raise ValueError(
            f"Rust backend returned {labels.shape[0]} labels for {adata.n_obs} cells"
        )

    adata.obs[cluster_name] = pd.Categorical(labels.astype(str))
    adata.uns[f"rfsc_dists.{cluster_name}"] = distance
    adata.uns[f"rfsc_meta.{cluster_name}"] = {
        "backend_module": backend_module,
        "k": int(k),
        "n_trees": int(n_trees),
        "n_forests": int(n_forests),
        "seed": int(seed),
        "layer": layer,
        "use_raw": bool(use_raw),
    }

    return adata
