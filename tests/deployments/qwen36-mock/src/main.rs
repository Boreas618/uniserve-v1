//! Deployment `deployment-qwen36-mock`: the real Qwen3.6 + MTP model over dummy data.

fn main() {
    qwen36_mtp::register();
    mock::register(mock::Script {
        seed: 42,
        token: 1000,
        accept: 3,
    });
}
