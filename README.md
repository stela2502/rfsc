# rfsc

**Rust-powered unsupervised Random Forest clustering with a Python/AnnData interface**

---

## Overview

`rfsc` is a hybrid Rust + Python project for clustering high-dimensional, noisy data (e.g. single-cell RNA-seq) using an **unsupervised Random Forest (RF) approach** inspired by Breiman-style proximity forests.

The project consists of:

- **Rust core (`rfsc`)**
  
  - High-performance implementation of unsupervised RF-style clustering
  - Parallel execution (via Rayon)
  - Designed for sparse single-cell data
- **Python bridge (`rfsc_py`)**
  
  - Thin wrapper for easy use with `AnnData`
  - Converts matrices → Rust backend → returns clusters/distances
  - Integrates results directly into `adata.obs` and `adata.uns`

---

## Concept

The algorithm follows a classic **unsupervised RF strategy**:

1. Generate synthetic data by permuting features
2. Train a classifier (real vs synthetic)
3. Use tree leaf co-occurrence as **proximity**
4. Convert proximity → distance
5. Cluster using k-medoids / PAM-like approach

This approach is particularly useful for:

- Noisy datasets
- Non-linear structure
- Complex distributions (e.g. single-cell data)

---

## Installation

### Requirements

- Python ≥ 3.10
- Rust toolchain (`rustup`)
- `pip`

### Install (development mode)

```bash
python -m venv .venv
source .venv/bin/activate   # or .venv\Scripts\activate on Windows

pip install maturin
maturin develop
```

This builds the Rust extension and installs the Python package into your environment.

---

## Project Structure

```
rfsc/
├── Cargo.toml          # Rust crate definition
├── pyproject.toml      # Python + maturin config
├── src/
│   └── lib.rs          # Rust core (PyO3 interface)
└── rfsc_py/
    ├── __init__.py
    └── rfclust.py      # AnnData wrapper
```

---

## Python Usage

### Basic example

```python
import anndata as ad
from rfsc_py import rfclust

adata = ad.read_h5ad("your_data.h5ad")

rfclust(
    adata,
    cluster_name="rf_clusters",
    k=10
)
```

### What happens

- Input:
  
  - `adata.X` (or layer/raw if specified)
- Rust backend computes:
  
  - RF-based distance matrix
  - cluster assignments
- Output:
  
  - `adata.obs["rf_clusters"]`
    → cluster labels
  - `adata.uns["rfsc_dists.rf_clusters"]`
    → distance matrix (optional)

---

## API

### `rfclust(adata, cluster_name, k=10, layer=None, use_raw=False, **kwargs)`

**Parameters**

- `adata` : AnnData
- `cluster_name` : str
- `k` : int (number of clusters)
- `layer` : optional layer name
- `use_raw` : use `adata.raw.X`

**Behavior**

- Detects sparse vs dense matrix
- Calls:
  - `rfsc.cluster_csr(...)` or
  - `rfsc.cluster_dense(...)`

---

## Rust Backend Interface

The Python wrapper expects the Rust module (`rfsc`) to expose:

### Required functions

```rust
cluster_csr(
    indptr: Vec<usize>,
    indices: Vec<usize>,
    data: Vec<f32>,
    n_rows: usize,
    n_cols: usize,
    n_trees: usize,
    n_forests: usize,
    k: usize,
    seed: u64
) -> (distance, labels)
```

or

```rust
cluster_dense(...)
```

### Return formats (supported)

- `(distance_matrix, labels)`
- `{ "distance": ..., "labels": ... }`
- `labels` only

---

## Design Philosophy

- **Rust = compute**
  
  - fast
  - parallel
  - memory-efficient
- **Python = interface**
  
  - AnnData integration
  - visualization
  - workflows (Scanpy)

This separation keeps the core efficient and the interface flexible.

---

## Performance Notes

- Designed for **sparse matrices**
- Avoids Python overhead
- Parallel forest construction
- Future directions:
  - approximate proximity
  - graph-based output (instead of full NxN)
  - SLURM / HPC integration

---

## Status

⚠️ Early-stage prototype

- Core architecture is in place
- Rust backend still evolving
- API may change

---

## Future Work

- Efficient sparse proximity storage
- Approximate nearest-neighbor graph
- GPU experimentation
- Full Scanpy integration
- Benchmark vs:
  - Leiden / Louvain
  - UMAP + clustering

---

## License

TBD

---

## Author

Stefan Lang  
Bioinformatics / HPC / Rust enthusiast