use rfsc::{build_proximity_forest, pam_like, proximity_to_distance, ForestConfig};
use sprs::TriMat;

fn main() {
    let mut tri = TriMat::<f32>::new((6, 8));

    for col in 0..4 {
        tri.add_triplet(0, col, 5.0);
        tri.add_triplet(1, col, 4.0);
        tri.add_triplet(2, col, 0.5);
    }
    for col in 4..8 {
        tri.add_triplet(3, col, 5.0);
        tri.add_triplet(4, col, 4.5);
        tri.add_triplet(5, col, 0.3);
    }

    let mat = tri.to_csr();
    let prox = build_proximity_forest(&mat, &ForestConfig::default());
    let dist = proximity_to_distance(&prox);
    let clusters = pam_like(&dist, 2, 20);

    println!("Medoids: {:?}", clusters.medoids);
    println!("Assignments: {:?}", clusters.assignment);
}
