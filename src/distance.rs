use crate::forest::ProximityMatrix;

#[derive(Debug, Clone)]
pub struct DistanceMatrix {
    pub n_samples: usize,
    pub data: Vec<f32>,
}

impl DistanceMatrix {
    #[inline]
    pub fn get(&self, i: usize, j: usize) -> f32 {
        self.data[i * self.n_samples + j]
    }
}

pub fn proximity_to_distance(prox: &ProximityMatrix) -> DistanceMatrix {
    let mut data = vec![0.0f32; prox.data.len()];
    for i in 0..prox.n_samples {
        for j in 0..prox.n_samples {
            let p = prox.get(i, j).clamp(0.0, 1.0);
            let mut d = (1.0 - p).sqrt();
            if i != j && d <= 0.0 {
                d = 1.0e-10;
            }
            data[i * prox.n_samples + j] = d;
        }
    }
    DistanceMatrix {
        n_samples: prox.n_samples,
        data,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::forest::ProximityMatrix;

    #[test]
    fn converts_proximity_to_distance() {
        let prox = ProximityMatrix {
            n_samples: 2,
            data: vec![1.0, 0.25, 0.25, 1.0],
        };
        let dist = proximity_to_distance(&prox);
        assert!((dist.get(0, 1) - 0.8660254).abs() < 1e-5);
    }
}
