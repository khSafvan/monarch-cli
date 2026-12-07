//! Butler: safe, collision-free folder tidying by file category.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone)]
pub struct TidyMove {
    pub from: PathBuf,
    pub to: PathBuf,
    pub category: &'static str,
}

fn is_project_root(dir: &Path) -> bool {
    [".git", "Cargo.toml", "package.json", "pyproject.toml", "go.mod"]
        .iter()
        .any(|marker| dir.join(marker).exists())
}

fn classify_file(path: &Path, project_root: bool) -> Option<&'static str> {
    let name = path.file_name()?.to_str()?;
    if name.starts_with('.') {
        return None;
    }
    let low_name = name.to_ascii_lowercase();
    if matches!(
        low_name.as_str(),
        "readme.md" | "license" | "license.md" | "agents.md" | "claude.md" | "makefile"
    ) {
        return None;
    }
    let ext = path.extension()?.to_str()?.to_ascii_lowercase();
    match ext.as_str() {
        "png" | "jpg" | "jpeg" | "webp" | "gif" | "svg" | "ico" | "bmp" => Some("Images"),
        "pdf" | "doc" | "docx" | "txt" | "md" | "csv" | "xlsx" | "pptx" | "odt" => {
            if project_root && ext == "md" {
                None
            } else {
                Some("Documents")
            }
        }
        "zip" | "tar" | "gz" | "tgz" | "xz" | "7z" | "rar" | "zst" => Some("Archives"),
        "mp3" | "wav" | "flac" | "ogg" | "m4a" | "aac" => Some("Audio"),
        "mp4" | "mkv" | "mov" | "webm" | "avi" => Some("Video"),
        "deb" | "rpm" | "appimage" | "dmg" | "exe" | "msi" | "iso" => Some("Installers"),
        "gguf" | "safetensors" | "onnx" => Some("Models"),
        "sh" | "py" | "js" | "ts" if !project_root => Some("Scripts"),
        _ => None,
    }
}

fn unique_dest(dest_dir: &Path, file_name: &str) -> PathBuf {
    let candidate = dest_dir.join(file_name);
    if !candidate.exists() {
        return candidate;
    }
    let p = Path::new(file_name);
    let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or(file_name);
    let ext = p.extension().and_then(|s| s.to_str());
    for i in 1..1000 {
        let next_name = match ext {
            Some(e) => format!("{stem} ({i}).{e}"),
            None => format!("{stem} ({i})"),
        };
        let next = dest_dir.join(next_name);
        if !next.exists() {
            return next;
        }
    }
    candidate
}

pub fn plan_tidy(target_dir: &Path) -> Result<Vec<TidyMove>, String> {
    if !target_dir.exists() {
        return Err(format!("Folder does not exist: {}", target_dir.display()));
    }
    if !target_dir.is_dir() {
        return Err(format!("Not a directory: {}", target_dir.display()));
    }
    let project_root = is_project_root(target_dir);
    let entries = fs::read_dir(target_dir).map_err(|e| e.to_string())?;
    let mut moves = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        if let Some(cat) = classify_file(&path, project_root)
            && let Some(fname) = path.file_name().and_then(|s| s.to_str())
        {
            let dest_dir = target_dir.join(cat);
            let to = unique_dest(&dest_dir, fname);
            moves.push(TidyMove {
                from: path,
                to,
                category: cat,
            });
        }
    }
    moves.sort_by(|a, b| a.category.cmp(b.category).then(a.from.cmp(&b.from)));
    Ok(moves)
}

pub fn apply_tidy(moves: &[TidyMove]) -> Result<BTreeMap<&'static str, usize>, String> {
    let mut counts: BTreeMap<&'static str, usize> = BTreeMap::new();
    for mv in moves {
        if let Some(parent) = mv.to.parent() {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        fs::rename(&mv.from, &mv.to).map_err(|e| {
            format!(
                "Failed moving {} -> {}: {e}",
                mv.from.display(),
                mv.to.display()
            )
        })?;
        *counts.entry(mv.category).or_insert(0) += 1;
    }
    Ok(counts)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn plans_and_tidies_loose_files_with_collision_safety() {
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let dir = std::env::temp_dir().join(format!("monarch_butler_test_{nanos}"));
        fs::create_dir_all(dir.join("Images")).unwrap();
        fs::write(dir.join("Images/pic.png"), "old").unwrap();
        fs::write(dir.join("pic.png"), "new").unwrap();
        fs::write(dir.join("notes.pdf"), "pdf").unwrap();
        fs::write(dir.join(".hidden"), "keep").unwrap();

        let moves = plan_tidy(&dir).unwrap();
        assert_eq!(moves.len(), 2);
        let counts = apply_tidy(&moves).unwrap();
        assert_eq!(counts.get("Images"), Some(&1));
        assert_eq!(counts.get("Documents"), Some(&1));
        assert!(dir.join("Images/pic (1).png").exists());
        assert!(dir.join("Documents/notes.pdf").exists());
        assert!(dir.join(".hidden").exists());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn skips_markdown_and_scripts_in_project_root() {
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let dir = std::env::temp_dir().join(format!("monarch_butler_proj_{nanos}"));
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("Cargo.toml"), "[package]").unwrap();
        fs::write(dir.join("notes.md"), "# doc").unwrap();
        fs::write(dir.join("build.sh"), "#!/bin/sh").unwrap();
        fs::write(dir.join("archive.zip"), "zip").unwrap();

        let moves = plan_tidy(&dir).unwrap();
        assert_eq!(moves.len(), 1);
        assert_eq!(moves[0].category, "Archives");

        let _ = fs::remove_dir_all(&dir);
    }
}
