pub mod clustering;
pub mod distance;
pub mod forest;

pub use clustering::{assign_by_medoids, pam_like, ClusterAssignment};
pub use distance::{proximity_to_distance, DistanceMatrix};
pub use forest::{build_proximity_forest, ForestConfig, ProximityMatrix};


use pyo3::prelude::*;

#[pymodule]
fn rfsc(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // functions here
    Ok(())
}