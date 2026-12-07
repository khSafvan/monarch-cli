//! Zero-VRAM local RAG & knowledge management using SQLite FTS5.
//! Schema-compatible with ~/.local/share/aisura/knowledge.db.

use rusqlite::{Connection, params};
use sha2::{Digest, Sha256};
use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use walkdir::WalkDir;

use crate::backend::data_dir;

const TEXT_EXTENSIONS: &[&str] = &[
    "txt", "md", "markdown", "rst", "org", "py", "js", "ts", "tsx", "jsx", "rs", "go", "c",
    "cpp", "h", "hpp", "java", "kt", "sh", "bash", "zsh", "fish", "json", "yaml", "yml",
    "toml", "ini", "cfg", "conf", "env", "html", "css", "sql", "csv", "log",
];

const SKIP_DIRS: &[&str] = &[
    ".git",
    ".venv",
    "venv",
    "node_modules",
    "__pycache__",
    "target",
    "dist",
    "build",
    ".cache",
    ".pytest_cache",
];

#[derive(Debug, Clone)]
pub struct KnowledgeHit {
    pub source: String,
    pub chunk_index: usize,
    pub content: String,
    pub score: f64,
}

pub fn default_db_path() -> PathBuf {
    if let Ok(p) = std::env::var("AISURA_KB_PATH") {
        return PathBuf::from(p);
    }
    data_dir().join("knowledge.db")
}

fn extract_text(path: &Path) -> Result<String, String> {
    let is_pdf = path
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.eq_ignore_ascii_case("pdf"))
        .unwrap_or(false);
    if is_pdf {
        let out = Command::new("pdftotext")
            .arg(path)
            .arg("-")
            .output()
            .map_err(|e| format!("Cannot index PDF {}: {e}", path.display()))?;
        if !out.status.success() {
            return Err(format!("pdftotext failed on {}", path.display()));
        }
        return Ok(String::from_utf8_lossy(&out.stdout).into_owned());
    }
    let bytes = fs::read(path).map_err(|e| e.to_string())?;
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

pub fn chunk_text(text: &str, chunk_size: usize, overlap: usize) -> Vec<String> {
    let text = text.trim();
    if text.is_empty() {
        return Vec::new();
    }
    if text.len() <= chunk_size {
        return vec![text.to_string()];
    }

    let mut chunks = Vec::new();
    let mut start = 0usize;
    let n = text.len();

    while start < n {
        let mut end = (start + chunk_size).min(n);
        while end > start && !text.is_char_boundary(end) {
            end -= 1;
        }
        if end < n {
            let mut search_from = start + chunk_size / 2;
            while search_from < end && !text.is_char_boundary(search_from) {
                search_from += 1;
            }
            let slice = &text[search_from..end];
            let mut split_at: Option<usize> = None;
            for marker in ["\n# ", "\n## ", "\n### ", "\ndef ", "\nclass ", "\nfn ", "\npub fn "] {
                if let Some(pos) = slice.rfind(marker) {
                    let cand = search_from + pos + 1;
                    split_at = Some(split_at.map_or(cand, |prev| prev.max(cand)));
                }
            }
            if split_at.is_none()
                && let Some(pos) = slice.rfind('\n')
            {
                split_at = Some(search_from + pos + 1);
            }
            if let Some(pos) = split_at {
                end = pos;
            }
        }

        let chunk = text[start..end].trim();
        if !chunk.is_empty() {
            chunks.push(chunk.to_string());
        }
        if end >= n {
            break;
        }
        let mut next_start = end.saturating_sub(overlap).max(start + 1);
        while next_start < n && !text.is_char_boundary(next_start) {
            next_start += 1;
        }
        start = next_start;
    }
    chunks
}

pub struct KnowledgeBase {
    conn: Connection,
}

impl KnowledgeBase {
    pub fn open(db_path: PathBuf) -> Result<Self, String> {
        if let Some(parent) = db_path.parent() {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        let conn = Connection::open(&db_path).map_err(|e| e.to_string())?;
        conn.execute_batch(
            "PRAGMA journal_mode=WAL;
             CREATE TABLE IF NOT EXISTS documents (
                 id INTEGER PRIMARY KEY AUTOINCREMENT,
                 source TEXT UNIQUE NOT NULL,
                 sha256 TEXT NOT NULL,
                 chunk_count INTEGER NOT NULL,
                 updated_at DATETIME DEFAULT CURRENT_TIMESTAMP
             );
             CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                 source UNINDEXED,
                 chunk_index UNINDEXED,
                 content,
                 tokenize='porter unicode61'
             );",
        )
        .map_err(|e| e.to_string())?;

        Ok(Self { conn })
    }

    pub fn add_path(&mut self, target: &Path) -> Result<(usize, usize), String> {
        let root = fs::canonicalize(target).map_err(|e| format!("{}: {e}", target.display()))?;
        let mut files = Vec::new();
        if root.is_file() {
            files.push(root);
        } else {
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
                    let ext = entry
                        .path()
                        .extension()
                        .and_then(|s| s.to_str())
                        .unwrap_or("")
                        .to_lowercase();
                    if TEXT_EXTENSIONS.contains(&ext.as_str()) || ext == "pdf" {
                        files.push(entry.into_path());
                    }
                }
            }
        }

        let mut indexed_files = 0usize;
        let mut total_chunks = 0usize;

        for fpath in files {
            let Ok(raw) = extract_text(&fpath) else {
                continue;
            };
            let chunks = chunk_text(&raw, 900, 150);
            if chunks.is_empty() {
                continue;
            }
            let mut hasher = Sha256::new();
            hasher.update(raw.as_bytes());
            let digest = format!("{:x}", hasher.finalize());
            let source = fpath.to_string_lossy().into_owned();

            let existing: Option<String> = self
                .conn
                .query_row(
                    "SELECT sha256 FROM documents WHERE source = ?1",
                    params![source],
                    |r| r.get(0),
                )
                .ok();
            if existing.as_deref() == Some(digest.as_str()) {
                continue;
            }

            let tx = self.conn.transaction().map_err(|e| e.to_string())?;
            tx.execute("DELETE FROM chunks_fts WHERE source = ?1", params![source])
                .map_err(|e| e.to_string())?;
            tx.execute("DELETE FROM documents WHERE source = ?1", params![source])
                .map_err(|e| e.to_string())?;
            for (i, c) in chunks.iter().enumerate() {
                tx.execute(
                    "INSERT INTO chunks_fts (source, chunk_index, content) VALUES (?1, ?2, ?3)",
                    params![source, i as i64, c],
                )
                .map_err(|e| e.to_string())?;
            }
            tx.execute(
                "INSERT INTO documents (source, sha256, chunk_count) VALUES (?1, ?2, ?3)",
                params![source, digest, chunks.len() as i64],
            )
            .map_err(|e| e.to_string())?;
            tx.commit().map_err(|e| e.to_string())?;

            indexed_files += 1;
            total_chunks += chunks.len();
        }

        Ok((indexed_files, total_chunks))
    }

    fn run_fts(&self, fts_query: &str, limit: usize) -> Vec<KnowledgeHit> {
        let Ok(mut stmt) = self.conn.prepare(
            "SELECT source, chunk_index, content, bm25(chunks_fts) AS rank
             FROM chunks_fts
             WHERE chunks_fts MATCH ?1
             ORDER BY rank
             LIMIT ?2",
        ) else {
            return Vec::new();
        };
        let rows = stmt
            .query_map(params![fts_query, limit as i64], |r| {
                let rank: f64 = r.get(3)?;
                Ok(KnowledgeHit {
                    source: r.get(0)?,
                    chunk_index: r.get::<_, i64>(1)? as usize,
                    content: r.get(2)?,
                    score: ((-rank) * 1000.0).round() / 1000.0,
                })
            })
            .ok();

        let Some(iter) = rows else {
            return Vec::new();
        };
        iter.filter_map(|r| r.ok()).collect()
    }

    pub fn search(&self, query: &str, top_k: usize) -> Vec<KnowledgeHit> {
        let tokens: Vec<String> = query
            .split_whitespace()
            .map(|w| {
                w.chars()
                    .filter(|c| c.is_alphanumeric() || *c == '_' || *c == '-')
                    .collect::<String>()
            })
            .filter(|t| t.len() >= 2)
            .take(12)
            .collect();
        if tokens.is_empty() {
            return Vec::new();
        }

        let limit = top_k.clamp(1, 10);
        if tokens.len() == 1 {
            return self.run_fts(&format!("\"{}\"", tokens[0]), limit);
        }

        let and_q = tokens
            .iter()
            .map(|t| format!("\"{t}\""))
            .collect::<Vec<_>>()
            .join(" AND ");
        let mut hits = self.run_fts(&and_q, limit);
        if hits.len() >= limit {
            return hits;
        }

        let mut seen: HashSet<(String, usize)> = hits
            .iter()
            .map(|h| (h.source.clone(), h.chunk_index))
            .collect();
        let or_q = tokens
            .iter()
            .map(|t| format!("\"{t}\""))
            .collect::<Vec<_>>()
            .join(" OR ");
        for h in self.run_fts(&or_q, limit * 2) {
            if seen.insert((h.source.clone(), h.chunk_index)) {
                hits.push(h);
                if hits.len() >= limit {
                    break;
                }
            }
        }
        hits
    }

    pub fn list_sources(&self) -> Vec<(String, usize, String)> {
        let Ok(mut stmt) = self.conn.prepare(
            "SELECT source, chunk_count, updated_at FROM documents ORDER BY updated_at DESC",
        ) else {
            return Vec::new();
        };
        let Ok(rows) = stmt.query_map([], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, i64>(1)? as usize,
                r.get::<_, String>(2)?,
            ))
        }) else {
            return Vec::new();
        };
        rows.filter_map(|r| r.ok()).collect()
    }

    pub fn stats(&self) -> (usize, usize) {
        self.conn
            .query_row(
                "SELECT COUNT(*), COALESCE(SUM(chunk_count), 0) FROM documents",
                [],
                |r| Ok((r.get::<_, i64>(0)? as usize, r.get::<_, i64>(1)? as usize)),
            )
            .unwrap_or((0, 0))
    }

    pub fn forget(&mut self, pattern: &str) -> usize {
        if pattern == "--all" {
            let count = self.stats().0;
            let _ = self.conn.execute("DELETE FROM chunks_fts", []);
            let _ = self.conn.execute("DELETE FROM documents", []);
            return count;
        }

        let like = format!("%{pattern}%");
        let sources: Vec<String> = {
            let Ok(mut stmt) = self
                .conn
                .prepare("SELECT source FROM documents WHERE source LIKE ?1")
            else {
                return 0;
            };
            let Ok(rows) = stmt.query_map(params![like], |r| r.get(0)) else {
                return 0;
            };
            rows.filter_map(|r| r.ok()).collect()
        };

        for src in &sources {
            let _ = self
                .conn
                .execute("DELETE FROM chunks_fts WHERE source = ?1", params![src]);
            let _ = self
                .conn
                .execute("DELETE FROM documents WHERE source = ?1", params![src]);
        }
        sources.len()
    }

    pub fn sync(&mut self) -> (usize, usize) {
        let mut pruned = 0usize;
        let mut updated = 0usize;
        for (source, _cnt, _ts) in self.list_sources() {
            let p = PathBuf::from(&source);
            if !p.is_file() {
                let _ = self
                    .conn
                    .execute("DELETE FROM chunks_fts WHERE source = ?1", params![source]);
                let _ = self
                    .conn
                    .execute("DELETE FROM documents WHERE source = ?1", params![source]);
                pruned += 1;
            } else if let Ok((added, _)) = self.add_path(&p) {
                updated += added;
            }
        }
        (pruned, updated)
    }

    pub fn format_context(&self, query: &str, top_k: usize, max_chars: usize) -> String {
        let hits = self.search(query, top_k);
        if hits.is_empty() {
            return String::new();
        }
        let mut parts = Vec::new();
        let mut used = 0usize;
        for h in hits {
            let name = Path::new(&h.source)
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or(&h.source);
            let block = format!("[{name}#{}]\n{}", h.chunk_index, h.content);
            if used + block.len() > max_chars && !parts.is_empty() {
                break;
            }
            used += block.len();
            parts.push(block);
        }
        parts.join("\n\n---\n\n")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn rag_and_first_and_sync() {
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let dir = std::env::temp_dir().join(format!("aisura_rs_rag_{nanos}"));
        fs::create_dir_all(&dir).unwrap();
        let doc1 = dir.join("notes.md");
        let doc2 = dir.join("other.md");
        fs::write(&doc1, "# Alpha\nVulkan inference.\n\n# Beta\nSQLite FTS5.").unwrap();
        fs::write(&doc2, "SQLite database only.").unwrap();

        let mut kb = KnowledgeBase::open(dir.join("kb.db")).unwrap();
        let (files, _) = kb.add_path(&dir).unwrap();
        assert_eq!(files, 2);
        let hits = kb.search("Vulkan SQLite", 2);
        assert!(!hits.is_empty());
        assert!(hits[0].source.ends_with("notes.md"));

        fs::remove_file(&doc2).unwrap();
        let (pruned, _) = kb.sync();
        assert_eq!(pruned, 1);
        let _ = fs::remove_dir_all(&dir);
    }
}
