// Use child processes so these tests never change the parent test environment.
use std::process::Command;

fn command() -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_blog-header"));
    cmd.env_remove("GGUF_HOME")
        .args(["--headline", "Test", "--body", "Example", "--prompt-only"]);
    cmd
}

fn assert_error(cmd: &mut Command, expected: &str) {
    let result = cmd.output().unwrap();
    assert!(!result.status.success());
    let message = String::from_utf8_lossy(&result.stderr);
    assert!(message.contains(expected), "unexpected error: {message}");
}

#[test]
fn models_dir_overrides_gguf_home() {
    let tmp = tempfile::tempdir().unwrap();
    let home = tmp.path().join("environment models");
    let flag = tmp.path().join("explicit models");
    // Block the model paths with directories so neither invocation can download.
    for dir in [&home, &flag] {
        std::fs::create_dir_all(dir.join("Qwen3-4B-Q4_K_M.gguf")).unwrap();
    }
    let mut cmd = command();
    cmd.env("GGUF_HOME", &home);
    assert_error(&mut cmd, "environment models/Qwen3-4B-Q4_K_M.gguf");
    cmd.arg("--models-dir").arg(&flag);
    assert_error(&mut cmd, "explicit models/Qwen3-4B-Q4_K_M.gguf");
    cmd.env_remove("GGUF_HOME");
    assert_error(&mut cmd, "explicit models/Qwen3-4B-Q4_K_M.gguf");
}

#[test]
fn missing_or_empty_gguf_home_explains_both_options() {
    let mut cmd = command();
    assert_error(&mut cmd, "set GGUF_HOME or pass --models-dir");
    cmd.env("GGUF_HOME", "");
    assert_error(&mut cmd, "set GGUF_HOME or pass --models-dir");
}
