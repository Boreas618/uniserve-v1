//! A deployment whose trial controller states that a target engine lost once an epoch update's
//! switch began goes on (`TargetLost::Relaunch`): the base starts the lost engine again in its
//! place, and the trial goes on with it.
//!
//! The model is the engine's own family for the checkpoint the deployment serves.

fn main() {
    controllers::trial::register(controllers::trial::Thresholds {
        target_lost: controllers::trial::TargetLost::Relaunch,
        ..controllers::trial::Thresholds::default()
    });
}
