//! Deployment `deployment-qwen3-mock`: the real Qwen3 model over dummy data.

fn main() {
    qwen3::register();
    mock::register(mock::Script {
        seed: 42,
        token: 1000,
        accept: 3,
    });
}
