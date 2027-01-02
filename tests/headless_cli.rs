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
    assert!(stdout.contains("peak looming:"), "stdout: {stdout}");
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

#[test]
fn test_cli_csv_loading_and_validate_impulse() {
    use std::fs;

    let dir = std::env::temp_dir().join(format!("flybrain_tekken_cli_csv_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let neurons = dir.join("neurons.csv");
    let synapses = dir.join("synapses.csv");

    fs::write(
        &neurons,
        "\
id,type,nt_type,side
1,LC4,ACH,L
2,LC6,ACH,R
10,DNp09,ACH,L
11,MDN,ACH,R
12,DNa01,ACH,L
13,DNa01,ACH,R
14,DNp01,ACH,L
15,DNp01,ACH,R
16,DNa02,ACH,L
17,DNa02,ACH,R
",
    )
    .unwrap();
    fs::write(
        &synapses,
        "pre_id,post_id,weight\n1,12,150\n1,14,150\n2,13,150\n2,15,150\n",
    )
    .unwrap();

    let bin = env!("CARGO_BIN_EXE_flybrain-tekken");

    let val_out = Command::new(bin)
        .args([
            "--neurons",
            neurons.to_str().unwrap(),
            "--synapses",
            synapses.to_str().unwrap(),
            "--synaptic-gain",
            "1.5",
            "--validate-impulse",
            "--steps",
            "20",
        ])
        .output()
        .expect("failed to run --validate-impulse");
    assert!(
        val_out.status.success(),
        "stderr: {}\nstdout: {}",
        String::from_utf8_lossy(&val_out.stderr),
        String::from_utf8_lossy(&val_out.stdout)
    );
    let val_stdout = String::from_utf8_lossy(&val_out.stdout);
    assert!(val_stdout.contains("status: PASS"), "stdout: {val_stdout}");

    let run_out = Command::new(bin)
        .args([
            "--headless",
            "--neurons",
            neurons.to_str().unwrap(),
            "--synapses",
            synapses.to_str().unwrap(),
            "--steps",
            "15",
        ])
        .output()
        .expect("failed to run headless CSV mode");
    assert!(
        run_out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&run_out.stderr)
    );
    let run_stdout = String::from_utf8_lossy(&run_out.stdout);
    assert!(
        run_stdout.contains("Completed 15 steps"),
        "stdout: {run_stdout}"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_cli_rejects_invalid_synaptic_gain_and_zero_steps() {
    let bin = env!("CARGO_BIN_EXE_flybrain-tekken");

    for bad_gain in ["-1.0", "0.0", "nan", "inf"] {
        let out = Command::new(bin)
            .args([
                "--headless",
                "--steps",
                "5",
                &format!("--synaptic-gain={bad_gain}"),
            ])
            .output()
            .expect("failed to invoke binary");
        assert!(
            !out.status.success(),
            "expected failure for --synaptic-gain={bad_gain}, got success"
        );
    }

    let zero_steps = Command::new(bin)
        .args(["--validate-impulse", "--steps", "0"])
        .output()
        .expect("failed to invoke binary");
    assert!(
        !zero_steps.status.success(),
        "expected failure for --validate-impulse --steps 0"
    );
    let stderr = String::from_utf8_lossy(&zero_steps.stderr);
    assert!(
        stderr.contains("--steps"),
        "expected clear --steps error message, got: {stderr}"
    );
}

#[test]
fn test_cli_rstdp_training_and_checkpoint_persistence() {
    let ckpt = std::env::temp_dir().join(format!(
        "flybrain_tekken_cli_ckpt_{}.json",
        std::process::id()
    ));
    let _ = std::fs::remove_file(&ckpt);

    let bin = env!("CARGO_BIN_EXE_flybrain-tekken");
    let out = Command::new(bin)
        .args([
            "--headless",
            "--steps",
            "90",
            "--train",
            "--checkpoint",
            ckpt.to_str().unwrap(),
        ])
        .output()
        .expect("failed to run --train headless");
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("R-STDP stats:"), "stdout: {stdout}");
    assert!(ckpt.exists(), "expected checkpoint file to be created");

    // Second run loads existing checkpoint cleanly
    let out2 = Command::new(bin)
        .args([
            "--headless",
            "--steps",
            "30",
            "--train",
            "--checkpoint",
            ckpt.to_str().unwrap(),
        ])
        .output()
        .expect("failed to reload checkpoint");
    assert!(
        out2.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out2.stderr)
    );

    let _ = std::fs::remove_file(&ckpt);
}

#[test]
fn test_cli_record_imitate_and_prior_training() {
    let dir = std::env::temp_dir().join(format!(
        "flybrain_tekken_cli_imitate_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let rec = dir.join("rec.json");
    let prior = dir.join("prior.json");

    let bin = env!("CARGO_BIN_EXE_flybrain-tekken");
    let out1 = Command::new(bin)
        .args([
            "--headless",
            "--steps",
            "40",
            "--record",
            rec.to_str().unwrap(),
        ])
        .output()
        .expect("failed to run --record");
    assert!(
        out1.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out1.stderr)
    );
    assert!(rec.exists(), "expected recording file");

    let out2 = Command::new(bin)
        .args([
            "--imitate",
            rec.to_str().unwrap(),
            "--imitate-epochs",
            "2",
            "--checkpoint",
            prior.to_str().unwrap(),
        ])
        .output()
        .expect("failed to run --imitate");
    assert!(
        out2.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out2.stderr)
    );
    let stdout2 = String::from_utf8_lossy(&out2.stdout);
    assert!(
        stdout2.contains("Offline imitation complete:"),
        "stdout: {stdout2}"
    );
    assert!(prior.exists(), "expected imitated prior checkpoint");

    // Live/headless R-STDP using the imitated prior checkpoint
    let out3 = Command::new(bin)
        .args([
            "--headless",
            "--steps",
            "30",
            "--train",
            "--prior",
            prior.to_str().unwrap(),
            "--homeostatic-lambda",
            "0.05",
            "--fast-lr",
            "0.2",
        ])
        .output()
        .expect("failed to run --train --prior");
    assert!(
        out3.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out3.stderr)
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_cli_eval_benchmark_and_json_report() {
    let report_path = std::env::temp_dir().join(format!(
        "flybrain_tekken_eval_report_{}.json",
        std::process::id()
    ));
    let _ = std::fs::remove_file(&report_path);

    let bin = env!("CARGO_BIN_EXE_flybrain-tekken");
    let out = Command::new(bin)
        .args([
            "--eval-benchmark",
            "--eval-rounds",
            "4",
            "--eval-frames",
            "60",
            "--eval-out",
            report_path.to_str().unwrap(),
        ])
        .output()
        .expect("failed to run --eval-benchmark");
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("StandGuardDummy"), "stdout: {stdout}");
    assert!(stdout.contains("RepeatingFlowchart"), "stdout: {stdout}");
    assert!(report_path.exists(), "expected evaluation JSON report");

    let _ = std::fs::remove_file(&report_path);
}
