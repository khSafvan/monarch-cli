//! Bounded workspace file I/O, atomic search-and-replace editing, and local grep/find.

use std::fs::{self, File};
use std::io::Write;
use std::path::Path;
use std::sync::{Arc, Mutex};
use walkdir::WalkDir;

use crate::safety::{UndoManager, resolve_workspace_path};

const DEFAULT_READ_LINES: usize = 250;
const MAX_READ_BYTES: usize = 12_000;
const SKIP_DIRS: &[&str] = &[
    ".git", ".venv", "venv", "node_modules", "__pycache__", "target", "dist", "build", ".alfred",
];

fn atomic_write(target: &Path, content: &str) -> Result<(), String> {
    if let Some(parent) = target.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("Create parent failed: {e}"))?;
    }
    let pid = std::process::id();
    let fname = target
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("file");
    let tmp = target.with_file_name(format!(".{fname}.tmp.{pid}"));
    {
        let mut f = File::create(&tmp).map_err(|e| format!("Temp create failed: {e}"))?;
        f.write_all(content.as_bytes())
            .map_err(|e| format!("Temp write failed: {e}"))?;
        let _ = f.sync_all();
    }
    fs::rename(&tmp, target).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        format!("Atomic rename failed: {e}")
    })
}

pub fn read_file(
    workspace: &Path,
    raw_path: &str,
    offset: usize,
    limit: usize,
) -> Result<String, String> {
    let path = resolve_workspace_path(workspace, raw_path)?;
    if !path.is_file() {
        return Err(format!("Not a file: {}", path.display()));
    }
    let bytes = fs::read(&path).map_err(|e| format!("Read failed: {e}"))?;
    let probe = &bytes[..bytes.len().min(1024)];
    if probe.contains(&0) || std::str::from_utf8(probe).is_err() {
        return Err(format!(
            "Binary or non-UTF-8 file rejected ({} bytes): {}",
            bytes.len(),
            path.display()
        ));
    }

    let text = String::from_utf8(bytes)
        .map_err(|_| format!("Non-UTF-8 content in {}", path.display()))?;
    let lines: Vec<&str> = text.lines().collect();
    let total = lines.len();
    if total == 0 {
        return Ok("[empty file]".to_string());
    }

    let start_idx = offset.saturating_sub(1).min(total);
    let max_lines = if limit == 0 {
        DEFAULT_READ_LINES
    } else {
        limit.min(500)
    };

    let mut out = String::new();
    let mut shown = 0usize;
    for (idx, line) in lines.iter().enumerate().skip(start_idx).take(max_lines) {
        let formatted = format!("{:>4} | {}\n", idx + 1, line);
        if out.len() + formatted.len() > MAX_READ_BYTES && shown > 0 {
            break;
        }
        out.push_str(&formatted);
        shown += 1;
    }

    let end_line = start_idx + shown;
    if end_line < total {
        out.push_str(&format!(
            "[Truncated: Showing lines {}-{} of {}. Use offset={} to continue.]",
            start_idx + 1,
            end_line,
            total,
            end_line + 1
        ));
    }
    Ok(out)
}

pub fn edit_file(
    workspace: &Path,
    undo: &Arc<Mutex<UndoManager>>,
    raw_path: &str,
    old_string: &str,
    new_string: &str,
) -> Result<String, String> {
    if old_string.is_empty() {
        return Err("old_string must not be empty (use write_file for new files).".to_string());
    }
    let path = resolve_workspace_path(workspace, raw_path)?;
    let content = fs::read_to_string(&path)
        .map_err(|e| format!("Failed reading {}: {e}", path.display()))?;

    let matches: Vec<(usize, usize)> = content
        .match_indices(old_string)
        .map(|(i, s)| (i, i + s.len()))
        .collect();

    let updated = if matches.len() == 1 {
        let (s, e) = matches[0];
        format!("{}{}{}", &content[..s], new_string, &content[e..])
    } else if matches.len() > 1 {
        return Err(format!(
            "Ambiguous edit: {} identical matches found in {}. Include more surrounding context.",
            matches.len(),
            path.display()
        ));
    } else {
        // Whitespace-normalized line-matching fallback (preserving original line endings)
        let uses_crlf = content.contains("\r\n");
        let norm_file_lines: Vec<String> = content
            .lines()
            .map(|l| l.trim_end_matches([' ', '\t', '\r']).to_string())
            .collect();
        let norm_old_lines: Vec<String> = old_string
            .lines()
            .map(|l| l.trim_end_matches([' ', '\t', '\r']).to_string())
            .collect();

        if norm_old_lines.is_empty() {
            return Err("Target string not found in file.".to_string());
        }

        let mut hit_indices = Vec::new();
        if norm_file_lines.len() >= norm_old_lines.len() {
            for i in 0..=norm_file_lines.len() - norm_old_lines.len() {
                if norm_file_lines[i..i + norm_old_lines.len()] == norm_old_lines[..] {
                    hit_indices.push(i);
                }
            }
        }

        if hit_indices.is_empty() {
            return Err(format!(
                "Target string not found in {}. Double-check exact text and indentation.",
                path.display()
            ));
        }
        if hit_indices.len() > 1 {
            return Err(format!(
                "Ambiguous edit: {} normalized matches found in {}. Include more surrounding context.",
                hit_indices.len(),
                path.display()
            ));
        }

        let start_line = hit_indices[0];
        let orig_lines: Vec<&str> = content.lines().collect();
        let new_lines: Vec<&str> = new_string.lines().collect();
        let mut combined: Vec<&str> = Vec::new();
        combined.extend_from_slice(&orig_lines[..start_line]);
        combined.extend_from_slice(&new_lines);
        combined.extend_from_slice(&orig_lines[start_line + norm_old_lines.len()..]);

        let sep = if uses_crlf { "\r\n" } else { "\n" };
        let mut joined = combined.join(sep);
        if content.ends_with('\n') && !joined.ends_with('\n') {
            joined.push_str(sep);
        }
        joined
    };

    if let Ok(mut u) = undo.lock() {
        u.backup(&path)?;
    }
    atomic_write(&path, &updated)?;
    Ok(format!("Edited {}", path.display()))
}

pub fn write_file(
    workspace: &Path,
    undo: &Arc<Mutex<UndoManager>>,
    raw_path: &str,
    content: &str,
) -> Result<String, String> {
    let path = resolve_workspace_path(workspace, raw_path)?;
    if let Ok(mut u) = undo.lock() {
        u.backup(&path)?;
    }
    atomic_write(&path, content)?;
    Ok(format!(
        "Wrote {} ({} bytes)",
        path.display(),
        content.len()
    ))
}

pub fn list_dir(workspace: &Path, raw_path: Option<&str>) -> Result<String, String> {
    let path = resolve_workspace_path(workspace, raw_path.unwrap_or("."))?;
    if !path.is_dir() {
        return Err(format!("Not a directory: {}", path.display()));
    }
    let mut items = Vec::new();
    let entries = fs::read_dir(&path).map_err(|e| format!("read_dir failed: {e}"))?;
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        let is_dir = entry.file_type().map(|t| t.is_dir()).unwrap_or(false);
        let size = entry.metadata().map(|m| m.len()).unwrap_or(0);
        if is_dir {
            items.push(format!("{name}/"));
        } else {
            items.push(format!("{name} ({size} B)"));
        }
    }
    items.sort();
    if items.len() > 200 {
        items.truncate(200);
        items.push("[truncated at 200 entries]".to_string());
    }
    Ok(if items.is_empty() {
        "[empty directory]".to_string()
    } else {
        items.join("\n")
    })
}

pub fn find_files(
    workspace: &Path,
    pattern: &str,
    raw_path: Option<&str>,
) -> Result<String, String> {
    let root = resolve_workspace_path(workspace, raw_path.unwrap_or("."))?;
    let needle = pattern.trim().trim_start_matches("*").to_lowercase();
    let mut hits = Vec::new();
    for entry in WalkDir::new(&root)
        .into_iter()
        .filter_entry(|e| {
            if e.file_type().is_dir() {
                let name = e.file_name().to_str().unwrap_or("");
                !SKIP_DIRS.contains(&name)
            } else {
                true
            }
        })
        .filter_map(|e| e.ok())
    {
        if entry.file_type().is_file() {
            let p = entry.path();
            let rel = p.strip_prefix(&root).unwrap_or(p).to_string_lossy();
            if needle.is_empty() || rel.to_lowercase().contains(&needle) {
                hits.push(rel.into_owned());
                if hits.len() >= 100 {
                    break;
                }
            }
        }
    }
    Ok(if hits.is_empty() {
        "[no matching files]".to_string()
    } else {
        hits.join("\n")
    })
}

pub fn grep_search(
    workspace: &Path,
    pattern: &str,
    raw_path: Option<&str>,
) -> Result<String, String> {
    if pattern.trim().is_empty() {
        return Err("pattern must not be empty".to_string());
    }
    let root = resolve_workspace_path(workspace, raw_path.unwrap_or("."))?;
    let needle = pattern.to_lowercase();
    let mut out = Vec::new();

    for entry in WalkDir::new(&root)
        .into_iter()
        .filter_entry(|e| {
            if e.file_type().is_dir() {
                let name = e.file_name().to_str().unwrap_or("");
                !SKIP_DIRS.contains(&name)
            } else {
                true
            }
        })
        .filter_map(|e| e.ok())
    {
        if !entry.file_type().is_file() {
            continue;
        }
        let p = entry.path();
        if entry.metadata().map(|m| m.len()).unwrap_or(0) > 1_000_000 {
            continue;
        }
        let Ok(text) = fs::read_to_string(p) else {
            continue;
        };
        let rel = p.strip_prefix(&root).unwrap_or(p).to_string_lossy();
        for (i, line) in text.lines().enumerate() {
            if line.to_lowercase().contains(&needle) {
                let preview: String = line.chars().take(180).collect();
                out.push(format!("{rel}:{}: {preview}", i + 1));
                if out.len() >= 80 {
                    out.push("[truncated at 80 matches]".to_string());
                    return Ok(out.join("\n"));
                }
            }
        }
    }
    Ok(if out.is_empty() {
        "[no matches]".to_string()
    } else {
        out.join("\n")
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn read_file_line_numbers_and_binary_reject() {
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let root = std::env::temp_dir().join(format!("alfred_fs_{nanos}"));
        fs::create_dir_all(&root).unwrap();
        let txt = root.join("hello.txt");
        fs::write(&txt, "one\ntwo\nthree\nfour\n").unwrap();
        let res = read_file(&root, "hello.txt", 2, 2).unwrap();
        assert!(res.contains("2 | two"));
        assert!(res.contains("3 | three"));
        assert!(res.contains("Use offset=4"));

        let bin = root.join("bin.dat");
        fs::write(&bin, [0u8, 1, 2, 3]).unwrap();
        assert!(read_file(&root, "bin.dat", 1, 10).is_err());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn edit_file_unique_and_ambiguous() {
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let root = std::env::temp_dir().join(format!("alfred_edit_{nanos}"));
        fs::create_dir_all(&root).unwrap();
        let f = root.join("code.rs");
        fs::write(&f, "fn a() {\n    let x = 1;\n}\n").unwrap();
        let undo = Arc::new(Mutex::new(UndoManager::new(&root, "t1")));

        let ok = edit_file(&root, &undo, "code.rs", "let x = 1;", "let x = 42;").unwrap();
        assert!(ok.contains("Edited"));
        assert!(fs::read_to_string(&f).unwrap().contains("let x = 42;"));

        let f2 = root.join("dup.txt");
        fs::write(&f2, "dup\ndup\n").unwrap();
        let err = edit_file(&root, &undo, "dup.txt", "dup", "x").unwrap_err();
        assert!(err.contains("Ambiguous"));
        let _ = fs::remove_dir_all(&root);
    }
}
