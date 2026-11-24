//! A deployment whose trial controller lets a trial go on when a target engine is lost on it:
//! the base starts the lost engine again in its place, and the trial goes on with it.
//!
//! The model is the engine's own family for the checkpoint the deployment serves.

fn main() {
    trial::register(trial::Thresholds {
        target_lost: trial::TargetLost::Relaunch,
        ..trial::Thresholds::default()
    });
}
