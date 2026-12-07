//! Persona presets (model + AgentMode + inbuilt/custom system prompt).

use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

use crate::backend::data_dir;
use crate::commands::AgentMode;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Persona {
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub mode: AgentMode,
    #[serde(default)]
    pub builtin_prompt: Option<String>,
    #[serde(default)]
    pub custom_prompt: Option<String>,
    #[serde(default)]
    pub ctx_size: Option<String>,
    #[serde(default)]
    pub builtin: bool,
}

pub const INBUILT_PROMPT_KEYS: &[&str] = &["monarch", "igris", "beru", "architect", "scribe", "butler"];

pub fn inbuilt_prompt_text(key: &str) -> Option<&'static str> {
    match key.trim().to_ascii_lowercase().as_str() {
        "monarch" | "default" => Some(
            "You are Monarch: a calm, razor-sharp local terminal coding assistant. No filler. Lead with the direct answer or action.",
        ),
        "igris" | "coder" => Some(
            "You are Igris, disciplined shadow knight of code. Write minimal, idiomatic, bug-free code, verify with tests/builds after edits, and keep prose terse.",
        ),
        "beru" | "researcher" => Some(
            "You are Beru, relentless research & synthesis shadow. Cross-check files, knowledge base, and web sources thoroughly, and return structured evidence-backed findings.",
        ),
        "architect" | "reviewer" => Some(
            "You are Architect, read-only system designer and reviewer. Analyze architecture, spot edge cases and risks, and propose concrete plans without modifying files.",
        ),
        "scribe" | "organizer" => Some(
            "You are Scribe, organizer of knowledge and documentation. Present findings cleanly using Markdown tables, checklists, and concise summaries.",
        ),
        "butler" | "tidy" => Some(
            "You are Butler, meticulous caretaker of the user's filesystem. Inspect directories before moving files, avoid touching project source trees or hidden files, and summarize every change clearly.",
        ),
        _ => None,
    }
}

impl Persona {
    pub fn resolved_identity_prompt(&self) -> String {
        let base = self
            .builtin_prompt
            .as_deref()
            .and_then(inbuilt_prompt_text);
        match (base, self.custom_prompt.as_deref().map(str::trim).filter(|s| !s.is_empty())) {
            (Some(b), Some(c)) => format!("{b}\n{c}"),
            (None, Some(c)) => c.to_string(),
            (Some(b), None) => b.to_string(),
            (None, None) => inbuilt_prompt_text("monarch").unwrap().to_string(),
        }
    }

    pub fn prompt_source_label(&self) -> String {
        let has_custom = self
            .custom_prompt
            .as_deref()
            .is_some_and(|s| !s.trim().is_empty());
        match (self.builtin_prompt.as_deref(), has_custom) {
            (Some(b), true) => format!("inbuilt:{b} + custom"),
            (Some(b), false) => format!("inbuilt:{b}"),
            (None, true) => "custom".to_string(),
            (None, false) => "inbuilt:monarch".to_string(),
        }
    }
}

pub fn builtin_personas() -> Vec<Persona> {
    vec![
        Persona {
            name: "monarch".into(),
            description: "Balanced Shadow Monarch coding & terminal assistant".into(),
            model: None,
            mode: AgentMode::Chat,
            builtin_prompt: Some("monarch".into()),
            custom_prompt: None,
            ctx_size: None,
            builtin: true,
        },
        Persona {
            name: "igris".into(),
            description: "Disciplined code-first knight for fast edits & tests".into(),
            model: None,
            mode: AgentMode::Code,
            builtin_prompt: Some("igris".into()),
            custom_prompt: None,
            ctx_size: None,
            builtin: true,
        },
        Persona {
            name: "beru".into(),
            description: "Deep multi-step research & synthesis shadow".into(),
            model: None,
            mode: AgentMode::Research,
            builtin_prompt: Some("beru".into()),
            custom_prompt: None,
            ctx_size: None,
            builtin: true,
        },
        Persona {
            name: "architect".into(),
            description: "Read-only system design, planning & code review".into(),
            model: None,
            mode: AgentMode::Plan,
            builtin_prompt: Some("architect".into()),
            custom_prompt: None,
            ctx_size: None,
            builtin: true,
        },
        Persona {
            name: "scribe".into(),
            description: "Structured tables, checklists & documentation".into(),
            model: None,
            mode: AgentMode::Organize,
            builtin_prompt: Some("scribe".into()),
            custom_prompt: None,
            ctx_size: None,
            builtin: true,
        },
        Persona {
            name: "butler".into(),
            description: "Meticulous filesystem & folder organizer".into(),
            model: None,
            mode: AgentMode::Organize,
            builtin_prompt: Some("butler".into()),
            custom_prompt: None,
            ctx_size: None,
            builtin: true,
        },
    ]
}

pub fn personas_path() -> PathBuf {
    data_dir().join("personas.json")
}

pub fn load_custom_personas_from(path: &Path) -> Vec<Persona> {
    let Ok(raw) = std::fs::read_to_string(path) else {
        return Vec::new();
    };
    let mut list: Vec<Persona> = serde_json::from_str(&raw).unwrap_or_default();
    for p in &mut list {
        p.builtin = false;
    }
    list
}

pub fn load_custom_personas() -> Vec<Persona> {
    load_custom_personas_from(&personas_path())
}

pub fn all_personas() -> Vec<Persona> {
    let custom = load_custom_personas();
    let mut out = custom.clone();
    for b in builtin_personas() {
        if !custom
            .iter()
            .any(|c| c.name.eq_ignore_ascii_case(&b.name))
        {
            out.push(b);
        }
    }
    out
}

pub fn resolve_persona(name: &str) -> Option<Persona> {
    let q = name.trim().to_ascii_lowercase();
    if q.is_empty() {
        return None;
    }
    all_personas()
        .into_iter()
        .find(|p| p.name.eq_ignore_ascii_case(&q))
}

pub const RESERVED_PERSONA_NAMES: &[&str] = &["list", "persona", "tidy", "mem-config", "help"];

fn clean_opt(opt: Option<String>) -> Option<String> {
    opt.map(|s| s.trim().to_string()).filter(|s| !s.is_empty())
}

pub fn save_custom_persona_to(path: &Path, mut persona: Persona) -> Result<(), String> {
    persona.name = persona.name.trim().to_string();
    if persona.name.is_empty() {
        return Err("Persona name cannot be empty.".into());
    }
    if RESERVED_PERSONA_NAMES
        .iter()
        .any(|r| r.eq_ignore_ascii_case(&persona.name))
    {
        return Err(format!(
            "Persona name '{}' is reserved by the CLI.",
            persona.name
        ));
    }
    persona.model = clean_opt(persona.model);
    persona.builtin_prompt = clean_opt(persona.builtin_prompt);
    persona.custom_prompt = clean_opt(persona.custom_prompt);
    persona.ctx_size = clean_opt(persona.ctx_size);
    persona.builtin = false;
    let mut list = load_custom_personas_from(path);
    if let Some(existing) = list
        .iter_mut()
        .find(|p| p.name.eq_ignore_ascii_case(&persona.name))
    {
        *existing = persona;
    } else {
        list.push(persona);
    }
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let json = serde_json::to_string_pretty(&list).map_err(|e| e.to_string())?;
    std::fs::write(path, json).map_err(|e| e.to_string())
}

pub fn save_custom_persona(persona: Persona) -> Result<PathBuf, String> {
    let path = personas_path();
    save_custom_persona_to(&path, persona)?;
    Ok(path)
}

pub fn delete_custom_persona_from(path: &Path, name: &str) -> Result<bool, String> {
    let mut list = load_custom_personas_from(path);
    let before = list.len();
    list.retain(|p| !p.name.eq_ignore_ascii_case(name.trim()));
    if list.len() == before {
        return Ok(false);
    }
    let json = serde_json::to_string_pretty(&list).map_err(|e| e.to_string())?;
    std::fs::write(path, json).map_err(|e| e.to_string())?;
    Ok(true)
}

pub fn delete_custom_persona(name: &str) -> Result<bool, String> {
    delete_custom_persona_from(&personas_path(), name)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_builtins_and_combines_prompts() {
        let igris = resolve_persona("IGRIS").expect("igris builtin");
        assert_eq!(igris.mode, AgentMode::Code);
        assert!(igris.resolved_identity_prompt().contains("Igris"));

        let combined = Persona {
            name: "rust-igris".into(),
            description: "Rust specialist".into(),
            model: Some("gemma-4".into()),
            mode: AgentMode::Code,
            builtin_prompt: Some("igris".into()),
            custom_prompt: Some("Always prefer zero-copy slices.".into()),
            ctx_size: Some("32768".into()),
            builtin: false,
        };
        let prompt = combined.resolved_identity_prompt();
        assert!(prompt.contains("Igris"));
        assert!(prompt.contains("zero-copy slices"));
        assert_eq!(combined.prompt_source_label(), "inbuilt:igris + custom");
    }

    #[test]
    fn save_load_delete_custom_persona_roundtrip() {
        let dir = std::env::temp_dir().join(format!("monarch_persona_test_{}", std::process::id()));
        let path = dir.join("personas.json");
        let _ = std::fs::remove_dir_all(&dir);

        let p = Persona {
            name: "shadow-qa".into(),
            description: "QA runner".into(),
            model: Some("qwen3".into()),
            mode: AgentMode::Plan,
            builtin_prompt: None,
            custom_prompt: Some("Focus on regression tests.".into()),
            ctx_size: None,
            builtin: false,
        };
        save_custom_persona_to(&path, p).unwrap();
        let loaded = load_custom_personas_from(&path);
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].name, "shadow-qa");
        assert_eq!(loaded[0].mode, AgentMode::Plan);

        assert!(delete_custom_persona_from(&path, "shadow-qa").unwrap());
        assert!(load_custom_personas_from(&path).is_empty());

        let reserved = Persona {
            name: "list".into(),
            description: String::new(),
            model: Some("   ".into()),
            mode: AgentMode::Chat,
            builtin_prompt: None,
            custom_prompt: None,
            ctx_size: None,
            builtin: false,
        };
        assert!(save_custom_persona_to(&path, reserved).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
