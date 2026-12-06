//! A deployment whose trial controller rolls an update back once more than a quarter of the
//! requests that ended on its trial failed: the end-to-end case sheds requests on trial to cross
//! the threshold.
//!
//! The model is the engine's own family for the checkpoint the deployment serves.

fn main() {
    controllers::trial::register(controllers::trial::Thresholds {
        failure_rate: Some(0.25),
        ..controllers::trial::Thresholds::default()
    });
}
