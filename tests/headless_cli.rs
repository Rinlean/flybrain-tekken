use std::process::Command;

#[test]
fn test_headless_cli_smoke() {
    let bin = env!("CARGO_BIN_EXE_flybrain-tekken");
    let output = Command::new(bin)
        .args(["--headless", "--steps", "30"])
        .output()
        .expect("failed to invoke flybrain-tekken binary");

    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("Completed 30 steps"), "stdout: {stdout}");
    assert!(stdout.contains("mean firing rate:"), "stdout: {stdout}");
}

#[test]
fn test_headless_cli_p2_mode() {
    let bin = env!("CARGO_BIN_EXE_flybrain-tekken");
    let output = Command::new(bin)
        .args(["--headless", "--side", "p2", "--steps", "30"])
        .output()
        .expect("failed to invoke flybrain-tekken binary");

    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("(P2)"), "stdout: {stdout}");
    assert!(stdout.contains("Completed 30 steps"), "stdout: {stdout}");
}
