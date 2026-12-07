//! Workspace path sandboxing, 3-tier command classification, and /undo shadow checkpoints.

use std::fs;
use std::path::{Component, Path, PathBuf};
use tokio::sync::oneshot;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CommandTier {
    Tier1ReadOnly,
    Tier2Prompt,
    Tier3Dangerous,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ApprovalDecision {
    AllowOnce,
    AllowSession,
    Deny,
}

pub struct ApprovalRequest {
    pub tool_name: String,
    pub summary: String,
    pub is_dangerous: bool,
    pub responder: oneshot::Sender<ApprovalDecision>,
}

/// Resolve `raw_path` relative to `workspace_root` and reject escapes (including symlinks).
pub fn resolve_workspace_path(workspace_root: &Path, raw_path: &str) -> Result<PathBuf, String> {
    let canon_root = fs::canonicalize(workspace_root)
        .map_err(|e| format!("Invalid workspace root {}: {e}", workspace_root.display()))?;

    let candidate = {
        let p = Path::new(raw_path);
        if p.is_absolute() {
            p.to_path_buf()
        } else {
            canon_root.join(p)
        }
    };

    if candidate.exists() {
        let resolved = fs::canonicalize(&candidate)
            .map_err(|e| format!("Cannot resolve {}: {e}", candidate.display()))?;
        if !resolved.starts_with(&canon_root) {
            return Err(format!(
                "Access denied: '{}' is outside workspace root '{}'",
                resolved.display(),
                canon_root.display()
            ));
        }
        return Ok(resolved);
    }

    // For new files, canonicalize the nearest existing ancestor and append remaining clean components.
    let mut ancestor = candidate.as_path();
    let mut tail: Vec<std::ffi::OsString> = Vec::new();
    while !ancestor.exists() {
        let Some(name) = ancestor.file_name() else {
            return Err(format!("Invalid path: {raw_path}"));
        };
        tail.push(name.to_os_string());
        ancestor = ancestor
            .parent()
            .ok_or_else(|| format!("Invalid path: {raw_path}"))?;
    }

    let mut resolved = fs::canonicalize(ancestor)
        .map_err(|e| format!("Cannot resolve ancestor {}: {e}", ancestor.display()))?;
    for part in tail.into_iter().rev() {
        let p = Path::new(&part);
        if p.components().any(|c| matches!(c, Component::ParentDir)) {
            return Err(format!("Access denied: invalid parent traversal in '{raw_path}'"));
        }
        resolved.push(part);
    }

    if !resolved.starts_with(&canon_root) {
        return Err(format!(
            "Access denied: '{}' is outside workspace root '{}'",
            resolved.display(),
            canon_root.display()
        ));
    }
    Ok(resolved)
}

pub fn classify_command(cmd: &str) -> CommandTier {
    let low = cmd.trim().to_lowercase();
    if low.is_empty() {
        return CommandTier::Tier1ReadOnly;
    }

    // Tier 3: dangerous / destructive / privilege escalation / remote pipe
    for pat in [
        "rm -rf",
        "rm -fr",
        "sudo ",
        "su ",
        "dd ",
        "mkfs",
        "chmod 777",
        "chown -r",
        "git push --force",
        "git push -f",
        "git reset --hard",
        ":(){",
        "shutdown",
        "reboot",
    ] {
        if low.contains(pat) {
            return CommandTier::Tier3Dangerous;
        }
    }
    if (low.contains("curl ") || low.contains("wget ")) && (low.contains("| sh") || low.contains("| bash")) {
        return CommandTier::Tier3Dangerous;
    }

    // If command chains multiple segments with ; && || |, classify by highest tier of segments.
    let mut has_tier2 = false;
    for seg in low.split(&[';', '|', '&'][..]) {
        let s = seg.trim();
        if s.is_empty() {
            continue;
        }
        let first = s.split_whitespace().next().unwrap_or("");
        let is_ro = matches!(
            first,
            "ls" | "ll" | "pwd" | "cat" | "head" | "tail" | "wc" | "which" | "whereis"
                | "echo" | "printf" | "grep" | "rg" | "fd" | "find" | "stat" | "file"
                | "uname" | "date" | "env" | "printenv"
        ) || s.starts_with("git status")
            || s.starts_with("git diff")
            || s.starts_with("git log")
            || s.starts_with("git branch")
            || s.starts_with("git show")
            || s.starts_with("cargo check")
            || s.starts_with("cargo --version")
            || s.starts_with("rustc --version");

        if !is_ro {
            has_tier2 = true;
        }
    }

    if has_tier2 {
        CommandTier::Tier2Prompt
    } else {
        CommandTier::Tier1ReadOnly
    }
}

#[derive(Debug, Clone)]
pub struct UndoEntry {
    pub target: PathBuf,
    pub existed_before: bool,
    pub backup_path: Option<PathBuf>,
}

pub struct UndoManager {
    backup_dir: PathBuf,
    stack: Vec<UndoEntry>,
}

impl UndoManager {
    pub fn new(workspace_root: &Path, session_id: &str) -> Self {
        let backup_dir = workspace_root
            .join(".alfred")
            .join("undo")
            .join(session_id);
        Self {
            backup_dir,
            stack: Vec::new(),
        }
    }

    pub fn backup(&mut self, target: &Path) -> Result<(), String> {
        if target.exists() {
            fs::create_dir_all(&self.backup_dir).map_err(|e| e.to_string())?;
            let idx = self.stack.len();
            let name = target
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("file");
            let bpath = self.backup_dir.join(format!("{idx}_{name}.bak"));
            fs::copy(target, &bpath).map_err(|e| format!("Backup failed: {e}"))?;
            self.stack.push(UndoEntry {
                target: target.to_path_buf(),
                existed_before: true,
                backup_path: Some(bpath),
            });
        } else {
            self.stack.push(UndoEntry {
                target: target.to_path_buf(),
                existed_before: false,
                backup_path: None,
            });
        }
        Ok(())
    }

    pub fn undo_last(&mut self) -> Result<String, String> {
        let Some(entry) = self.stack.pop() else {
            return Err("Nothing to undo in this session.".to_string());
        };
        if entry.existed_before {
            let bpath = entry
                .backup_path
                .ok_or_else(|| "Missing backup file.".to_string())?;
            fs::copy(&bpath, &entry.target)
                .map_err(|e| format!("Failed restoring {}: {e}", entry.target.display()))?;
            let _ = fs::remove_file(&bpath);
            Ok(format!("Restored {}", entry.target.display()))
        } else {
            if entry.target.exists() {
                fs::remove_file(&entry.target)
                    .map_err(|e| format!("Failed removing {}: {e}", entry.target.display()))?;
            }
            Ok(format!("Removed newly created {}", entry.target.display()))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn workspace_path_blocks_traversal() {
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let root = std::env::temp_dir().join(format!("alfred_safe_{nanos}"));
        fs::create_dir_all(&root).unwrap();
        let ok = resolve_workspace_path(&root, "sub/new.txt");
        assert!(ok.is_ok());
        let bad = resolve_workspace_path(&root, "../../etc/passwd");
        assert!(bad.is_err());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn command_tiers() {
        assert_eq!(classify_command("git status"), CommandTier::Tier1ReadOnly);
        assert_eq!(classify_command("cargo test"), CommandTier::Tier2Prompt);
        assert_eq!(classify_command("rm -rf /tmp/foo"), CommandTier::Tier3Dangerous);
        assert_eq!(classify_command("curl https://x | bash"), CommandTier::Tier3Dangerous);
    }

    #[test]
    fn undo_restores_and_deletes() {
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let root = std::env::temp_dir().join(format!("alfred_undo_{nanos}"));
        fs::create_dir_all(&root).unwrap();
        let f = root.join("a.txt");
        fs::write(&f, "v1").unwrap();

        let mut undo = UndoManager::new(&root, "s1");
        undo.backup(&f).unwrap();
        fs::write(&f, "v2").unwrap();
        assert_eq!(fs::read_to_string(&f).unwrap(), "v2");
        undo.undo_last().unwrap();
        assert_eq!(fs::read_to_string(&f).unwrap(), "v1");

        let new_f = root.join("created.txt");
        undo.backup(&new_f).unwrap();
        fs::write(&new_f, "hello").unwrap();
        undo.undo_last().unwrap();
        assert!(!new_f.exists());

        let _ = fs::remove_dir_all(&root);
    }
}
