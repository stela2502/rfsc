use rand::prelude::*;
use rayon::prelude::*;
use sprs::CsMat;

#[derive(Debug, Clone)]
pub struct ForestConfig {
    pub n_trees: usize,
    pub max_features: usize,
    pub min_leaf: usize,
    pub max_depth: usize,
    pub seed: u64,
}

impl Default for ForestConfig {
    fn default() -> Self {
        Self {
            n_trees: 100,
            max_features: 16,
            min_leaf: 5,
            max_depth: 8,
            seed: 42,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ProximityMatrix {
    pub n_samples: usize,
    pub data: Vec<f32>,
}

impl ProximityMatrix {
    pub fn zeros(n_samples: usize) -> Self {
        Self {
            n_samples,
            data: vec![0.0; n_samples * n_samples],
        }
    }

    #[inline]
    pub fn get(&self, i: usize, j: usize) -> f32 {
        self.data[i * self.n_samples + j]
    }

    #[inline]
    pub fn set(&mut self, i: usize, j: usize, value: f32) {
        self.data[i * self.n_samples + j] = value;
    }
}

pub fn build_proximity_forest(matrix: &CsMat<f32>, cfg: &ForestConfig) -> ProximityMatrix {
    let samples = matrix.cols();
    let genes = matrix.rows();

    let partials: Vec<Vec<f32>> = (0..cfg.n_trees)
        .into_par_iter()
        .map(|tree_idx| {
            let mut rng = StdRng::seed_from_u64(cfg.seed + tree_idx as u64);
            let selected = sample_features(genes, cfg.max_features.min(genes.max(1)), &mut rng);
            let projected = project_samples(matrix, &selected);
            let leaves = random_partition(&projected, cfg.max_depth, cfg.min_leaf, &mut rng);
            proximities_from_leaves(&leaves, samples)
        })
        .collect();

    let mut out = ProximityMatrix::zeros(samples);
    for part in partials {
        for (dst, src) in out.data.iter_mut().zip(part.iter()) {
            *dst += *src;
        }
    }

    let norm = cfg.n_trees.max(1) as f32;
    for v in &mut out.data {
        *v /= norm;
    }
    for i in 0..samples {
        out.set(i, i, 1.0);
    }
    out
}

fn sample_features(total: usize, take: usize, rng: &mut StdRng) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..total).collect();
    idx.shuffle(rng);
    idx.truncate(take);
    idx.sort_unstable();
    idx
}

fn project_samples(matrix: &CsMat<f32>, features: &[usize]) -> Vec<Vec<f32>> {
    let csc = matrix.to_csc();
    (0..csc.cols())
        .map(|col| {
            let view = csc.outer_view(col).unwrap();
            let mut dense = vec![0.0f32; features.len()];
            for (slot, feature) in features.iter().enumerate() {
                if let Some((_, v)) = view.iter().find(|(row, _)| row == feature) {
                    dense[slot] = *v;
                }
            }
            dense
        })
        .collect()
}

fn random_partition(
    projected: &[Vec<f32>],
    max_depth: usize,
    min_leaf: usize,
    rng: &mut StdRng,
) -> Vec<usize> {
    let n = projected.len();
    let mut leaves = vec![0usize; n];
    let mut current_leaf = 0usize;
    let all: Vec<usize> = (0..n).collect();
    split_recursive(projected, &all, 0, max_depth, min_leaf, rng, &mut leaves, &mut current_leaf);
    leaves
}

fn split_recursive(
    projected: &[Vec<f32>],
    members: &[usize],
    depth: usize,
    max_depth: usize,
    min_leaf: usize,
    rng: &mut StdRng,
    leaves: &mut [usize],
    current_leaf: &mut usize,
) {
    if depth >= max_depth || members.len() <= min_leaf * 2 || projected.is_empty() || projected[0].is_empty() {
        for &m in members {
            leaves[m] = *current_leaf;
        }
        *current_leaf += 1;
        return;
    }

    let feature = rng.gen_range(0..projected[0].len());
    let mut values: Vec<f32> = members.iter().map(|&m| projected[m][feature]).collect();
    values.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let threshold = values[values.len() / 2];

    let mut left = Vec::new();
    let mut right = Vec::new();
    for &m in members {
        if projected[m][feature] <= threshold {
            left.push(m);
        } else {
            right.push(m);
        }
    }

    if left.len() < min_leaf || right.len() < min_leaf {
        for &m in members {
            leaves[m] = *current_leaf;
        }
        *current_leaf += 1;
        return;
    }

    split_recursive(projected, &left, depth + 1, max_depth, min_leaf, rng, leaves, current_leaf);
    split_recursive(projected, &right, depth + 1, max_depth, min_leaf, rng, leaves, current_leaf);
}

fn proximities_from_leaves(leaves: &[usize], n_samples: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; n_samples * n_samples];
    for i in 0..n_samples {
        for j in i..n_samples {
            let v = if leaves[i] == leaves[j] { 1.0 } else { 0.0 };
            out[i * n_samples + j] = v;
            out[j * n_samples + i] = v;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use sprs::TriMat;

    #[test]
    fn builds_square_proximity() {
        let mut tri = TriMat::<f32>::new((4, 3));
        tri.add_triplet(0, 0, 1.0);
        tri.add_triplet(1, 1, 1.0);
        tri.add_triplet(2, 2, 1.0);
        tri.add_triplet(3, 0, 0.5);
        let mat = tri.to_csr();
        let prox = build_proximity_forest(&mat, &ForestConfig::default());
        assert_eq!(prox.n_samples, 3);
        assert_eq!(prox.data.len(), 9);
        for i in 0..3 {
            assert_eq!(prox.get(i, i), 1.0);
        }
    }
}
