use crate::distance::DistanceMatrix;

#[derive(Debug, Clone)]
pub struct ClusterAssignment {
    pub medoids: Vec<usize>,
    pub assignment: Vec<usize>,
}

pub fn pam_like(distance: &DistanceMatrix, k: usize, max_iter: usize) -> ClusterAssignment {
    let n = distance.n_samples;
    assert!(k > 0 && k <= n);

    let mut medoids: Vec<usize> = (0..k).collect();
    let mut assignment = assign_by_medoids(distance, &medoids);

    for _ in 0..max_iter {
        let mut changed = false;
        for mi in 0..k {
            for candidate in 0..n {
                if medoids.contains(&candidate) {
                    continue;
                }
                let mut proposal = medoids.clone();
                proposal[mi] = candidate;
                let new_assignment = assign_by_medoids(distance, &proposal);
                if total_cost(distance, &new_assignment, &proposal) < total_cost(distance, &assignment, &medoids) {
                    medoids = proposal;
                    assignment = new_assignment;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }

    ClusterAssignment { medoids, assignment }
}

pub fn assign_by_medoids(distance: &DistanceMatrix, medoids: &[usize]) -> Vec<usize> {
    (0..distance.n_samples)
        .map(|i| {
            let (best_idx, _) = medoids
                .iter()
                .enumerate()
                .map(|(cluster, &m)| (cluster, distance.get(i, m)))
                .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap())
                .unwrap();
            best_idx
        })
        .collect()
}

fn total_cost(distance: &DistanceMatrix, assignment: &[usize], medoids: &[usize]) -> f32 {
    assignment
        .iter()
        .enumerate()
        .map(|(i, &cluster)| distance.get(i, medoids[cluster]))
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::distance::DistanceMatrix;

    #[test]
    fn clusters_simple_case() {
        let dist = DistanceMatrix {
            n_samples: 4,
            data: vec![
                0.0, 0.1, 0.9, 1.0,
                0.1, 0.0, 0.8, 0.9,
                0.9, 0.8, 0.0, 0.2,
                1.0, 0.9, 0.2, 0.0,
            ],
        };
        let res = pam_like(&dist, 2, 10);
        assert_eq!(res.assignment.len(), 4);
        assert_eq!(res.assignment[0], res.assignment[1]);
        assert_eq!(res.assignment[2], res.assignment[3]);
    }
}
