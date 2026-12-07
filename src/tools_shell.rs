//! Controlled shell execution with env scrubbing, two-tier timeouts, ANSI stripping,
//! and head+tail truncation.

use std::path::Path;
use std::process::Stdio;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::Command;

const HARD_TIMEOUT_SECS: u64 = 120;
const IDLE_TIMEOUT_SECS: u64 = 20;
const MAX_OUTPUT_CHARS: usize = 6000;

pub fn strip_ansi_and_cr(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut chars = input.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\x1b' {
            if matches!(chars.peek(), Some('[')) {
                chars.next();
                for nc in chars.by_ref() {
                    if ('@'..='~').contains(&nc) {
                        break;
                    }
                }
            }
            continue;
        }
        if c == '\r' {
            if !matches!(chars.peek(), Some('\n')) {
                if let Some(pos) = out.rfind('\n') {
                    out.truncate(pos + 1);
                } else {
                    out.clear();
                }
            }
            continue;
        }
        out.push(c);
    }
    out
}

pub fn head_tail_truncate(text: &str, max_chars: usize, log_path: Option<&Path>) -> String {
    let total_chars = text.chars().count();
    if total_chars <= max_chars {
        return text.to_string();
    }
    let head_budget = (max_chars * 30) / 100;
    let tail_budget = max_chars.saturating_sub(head_budget);

    let head: String = text.chars().take(head_budget).collect();
    let tail_rev: String = text.chars().rev().take(tail_budget).collect();
    let tail: String = tail_rev.chars().rev().collect();
    let omitted = total_chars.saturating_sub(head_budget + tail_budget);
    let log_hint = log_path
        .map(|p| format!(" Full log: {}", p.display()))
        .unwrap_or_default();

    format!("{head}\n\n[TRUNCATED {omitted} chars to protect context.{log_hint}]\n\n{tail}")
}

pub async fn run_command(command: &str, workspace_root: &Path) -> String {
    let mut cmd = Command::new("sh");
    cmd.arg("-c")
        .arg(command)
        .current_dir(workspace_root)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    // Scrub sensitive env vars from child processes
    for (k, _) in std::env::vars() {
        let up = k.to_uppercase();
        if up.contains("API_KEY") || up.contains("TOKEN") || up.contains("SECRET") {
            cmd.env_remove(&k);
        }
    }

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => return format!("Failed to spawn shell: {e}"),
    };

    let stdout = child.stdout.take();
    let stderr = child.stderr.take();
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<(bool, String)>();

    if let Some(out) = stdout {
        let tx_o = tx.clone();
        tokio::spawn(async move {
            let mut lines = BufReader::new(out).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                let _ = tx_o.send((false, line));
            }
        });
    }
    if let Some(err) = stderr {
        let tx_e = tx.clone();
        tokio::spawn(async move {
            let mut lines = BufReader::new(err).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                let _ = tx_e.send((true, line));
            }
        });
    }
    drop(tx);

    let mut out_lines = Vec::new();
    let mut err_lines = Vec::new();
    let start = Instant::now();
    let mut last_output = Instant::now();
    let mut timed_out_reason: Option<&str> = None;

    loop {
        let hard_rem = Duration::from_secs(HARD_TIMEOUT_SECS).saturating_sub(start.elapsed());
        let idle_rem = Duration::from_secs(IDLE_TIMEOUT_SECS).saturating_sub(last_output.elapsed());
        if hard_rem.is_zero() {
            timed_out_reason = Some("Hard wall-clock timeout (120s)");
            break;
        }
        if idle_rem.is_zero() {
            timed_out_reason = Some("Idle-output stall timeout (20s, possible interactive prompt)");
            break;
        }

        let wait_dur = hard_rem.min(idle_rem).min(Duration::from_millis(250));
        match tokio::time::timeout(wait_dur, rx.recv()).await {
            Ok(Some((is_err, line))) => {
                last_output = Instant::now();
                if is_err {
                    err_lines.push(line);
                } else {
                    out_lines.push(line);
                }
            }
            Ok(None) => break,
            Err(_) => {
                if let Ok(Some(_)) = child.try_wait() {
                    while let Ok((is_err, line)) = rx.try_recv() {
                        if is_err {
                            err_lines.push(line);
                        } else {
                            out_lines.push(line);
                        }
                    }
                    break;
                }
            }
        }
    }

    let exit_code = if let Some(reason) = timed_out_reason {
        let _ = child.kill().await;
        let _ = child.wait().await;
        err_lines.push(format!("[ABORTED: {reason}]"));
        -1
    } else {
        child.wait().await.ok().and_then(|s| s.code()).unwrap_or(-1)
    };

    let clean_out = strip_ansi_and_cr(&out_lines.join("\n"));
    let clean_err = strip_ansi_and_cr(&err_lines.join("\n"));
    let combined = format!(
        "exit_code: {exit_code}\n--- stdout ---\n{}\n--- stderr ---\n{}",
        if clean_out.is_empty() { "(empty)" } else { &clean_out },
        if clean_err.is_empty() { "(empty)" } else { &clean_err }
    );

    if combined.chars().count() > MAX_OUTPUT_CHARS {
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis())
            .unwrap_or(0);
        let log_path = std::env::temp_dir().join(format!("alfred_exec_{ts}.log"));
        let _ = std::fs::write(&log_path, &combined);
        head_tail_truncate(&combined, MAX_OUTPUT_CHARS, Some(&log_path))
    } else {
        combined
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_ansi_and_cr_progress() {
        let raw = "\x1b[32mOK\x1b[0m\n50%\r100%\n";
        let clean = strip_ansi_and_cr(raw);
        assert_eq!(clean, "OK\n100%\n");
    }

    #[test]
    fn truncates_head_and_tail() {
        let long = format!("HEAD_START {} TAIL_END", "x".repeat(8000));
        let t = head_tail_truncate(&long, 400, None);
        assert!(t.contains("HEAD_START"));
        assert!(t.contains("TAIL_END"));
        assert!(t.contains("TRUNCATED"));
    }
}
