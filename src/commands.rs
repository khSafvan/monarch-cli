//! Slash command registry, fuzzy/prefix resolution, and model metadata helpers.

use std::fs;
use std::path::PathBuf;

#[derive(Debug, Clone, Copy)]
pub struct CommandSpec {
    pub name: &'static str,
    pub usage: &'static str,
    pub category: &'static str,
    pub summary: &'static str,
    pub aliases: &'static [&'static str],
    pub takes_arg: bool,
    pub details: &'static str,
}

pub const COMMAND_CATEGORIES: &[&str] = &["Model & Session", "Knowledge Base (RAG)", "Web"];

pub const COMMANDS: &[CommandSpec] = &[
    CommandSpec {
        name: "/help",
        usage: "/help [command]",
        category: "Model & Session",
        summary: "Show command reference or details for a command",
        aliases: &["/?", "/h"],
        takes_arg: false,
        details: "Examples:\n  /help          Show all commands and shortcuts\n  /help model    Show detailed usage for /model",
    },
    CommandSpec {
        name: "/model",
        usage: "/model [name|index]",
        category: "Model & Session",
        summary: "Open interactive model picker or switch & reload model",
        aliases: &["/m"],
        takes_arg: false,
        details: "Examples:\n  /model         Open interactive picker\n  /model gemma   Switch or filter picker\n  /model 2       Switch directly to model #2",
    },
    CommandSpec {
        name: "/scan",
        usage: "/scan [path]",
        category: "Model & Session",
        summary: "Scan PC (or folder) for all .gguf LLMs and add to /model",
        aliases: &[],
        takes_arg: false,
        details: "Examples:\n  /scan          Scan home, /mnt, /media, /opt for .gguf models\n  /scan ~/Downloads  Scan a specific folder",
    },
    CommandSpec {
        name: "/mode",
        usage: "/mode [name]",
        category: "Model & Session",
        summary: "Switch mode (chat, research, plan, code, organize, auto) or Shift+Tab",
        aliases: &[],
        takes_arg: false,
        details: "Modes: chat, research, plan, code, organize, auto\nShortcuts: Shift+Tab to cycle, or /plan, /research, /code, /organize, /auto",
    },
    CommandSpec {
        name: "/plan",
        usage: "/plan [prompt]",
        category: "Model & Session",
        summary: "Switch to plan mode (or run a single prompt in plan mode)",
        aliases: &[],
        takes_arg: false,
        details: "",
    },
    CommandSpec {
        name: "/research",
        usage: "/research [prompt]",
        category: "Model & Session",
        summary: "Switch to deep research mode (multi-query search, 16 steps)",
        aliases: &[],
        takes_arg: false,
        details: "",
    },
    CommandSpec {
        name: "/code",
        usage: "/code [prompt]",
        category: "Model & Session",
        summary: "Switch to code mode (concise, code-first, 12 steps)",
        aliases: &[],
        takes_arg: false,
        details: "",
    },
    CommandSpec {
        name: "/organize",
        usage: "/organize [prompt]",
        category: "Model & Session",
        summary: "Switch to organize mode (tables, checklists, summaries)",
        aliases: &[],
        takes_arg: false,
        details: "",
    },
    CommandSpec {
        name: "/auto",
        usage: "/auto [prompt]",
        category: "Model & Session",
        summary: "Switch to unattended auto mode (24-step autonomous loop)",
        aliases: &[],
        takes_arg: false,
        details: "",
    },
    CommandSpec {
        name: "/status",
        usage: "/status",
        category: "Model & Session",
        summary: "Show active model, backend, RAG, and KB status",
        aliases: &["/st"],
        takes_arg: false,
        details: "",
    },
    CommandSpec {
        name: "/reconnect",
        usage: "/reconnect",
        category: "Model & Session",
        summary: "Reconnect or auto-start local LLM server",
        aliases: &[],
        takes_arg: false,
        details: "",
    },
    CommandSpec {
        name: "/clear",
        usage: "/clear",
        category: "Model & Session",
        summary: "Clear conversation history (keeps system prompt & KB)",
        aliases: &[],
        takes_arg: false,
        details: "",
    },
    CommandSpec {
        name: "/compact",
        usage: "/compact",
        category: "Model & Session",
        summary: "Summarize older turns to free context window",
        aliases: &[],
        takes_arg: false,
        details: "",
    },
    CommandSpec {
        name: "/save",
        usage: "/save [name]",
        category: "Model & Session",
        summary: "Save current conversation session",
        aliases: &[],
        takes_arg: false,
        details: "",
    },
    CommandSpec {
        name: "/sessions",
        usage: "/sessions [name]",
        category: "Model & Session",
        summary: "List saved sessions or load one by name/index",
        aliases: &[],
        takes_arg: false,
        details: "",
    },
    CommandSpec {
        name: "/session-title",
        usage: "/session-title [title]",
        category: "Model & Session",
        summary: "Generate or set session title from the full conversation",
        aliases: &[],
        takes_arg: false,
        details: "With no argument, asks the active LLM to title the session based on the whole conversation.\nWith an argument, sets the session title directly.",
    },
    CommandSpec {
        name: "/session-delete",
        usage: "/session-delete [name|#]",
        category: "Model & Session",
        summary: "Delete current or saved session by name/index",
        aliases: &["/delete-session"],
        takes_arg: false,
        details: "With no argument, deletes the current session and resets history.\nWith a name or index, deletes that saved session from disk.",
    },
    CommandSpec {
        name: "/persona",
        usage: "/persona [name]",
        category: "Model & Session",
        summary: "Switch active persona preset (model + mode + prompt)",
        aliases: &[],
        takes_arg: false,
        details: "Opens an interactive persona picker, or switches directly with /persona <name>.",
    },
    CommandSpec {
        name: "/env",
        usage: "/env [KEY=VAL|unset KEY]",
        category: "Model & Session",
        summary: "Set, update, or remove environment variables",
        aliases: &[],
        takes_arg: false,
        details: "Opens an interactive env var editor, or set/unset directly with /env KEY=VAL or /env unset KEY.",
    },
    CommandSpec {
        name: "/tidy",
        usage: "/tidy [apply] [path]",
        category: "Model & Session",
        summary: "Butler: preview or tidy loose files in a folder",
        aliases: &["/butler"],
        takes_arg: false,
        details: "Preview with /tidy [path] (defaults to current folder), then run /tidy apply [path] to move files into category folders.",
    },
    CommandSpec {
        name: "/mem-config",
        usage: "/mem-config",
        category: "Model & Session",
        summary: "Generate per-model VRAM/RAM memory configs for all detected GGUFs",
        aliases: &[],
        takes_arg: false,
        details: "Probes free VRAM/RAM and writes mem_configs.json for every detected .gguf model.",
    },
    CommandSpec {
        name: "/copy",
        usage: "/copy",
        category: "Model & Session",
        summary: "Copy the last assistant response to clipboard",
        aliases: &["/cp"],
        takes_arg: false,
        details: "",
    },
    CommandSpec {
        name: "/undo",
        usage: "/undo",
        category: "Model & Session",
        summary: "Roll back the last file edit or write from shadow checkpoint",
        aliases: &[],
        takes_arg: false,
        details: "",
    },
    CommandSpec {
        name: "/ctx",
        usage: "/ctx [size|auto]",
        category: "Model & Session",
        summary: "Show or reconfigure context window size (restarts managed server)",
        aliases: &[],
        takes_arg: false,
        details: "Examples:\n  /ctx auto   Compute safe context from VRAM & GGUF size\n  /ctx 32768  Set context to 32768 tokens",
    },
    CommandSpec {
        name: "/exit",
        usage: "/exit",
        category: "Model & Session",
        summary: "Quit and unload managed model from VRAM (Ctrl+D)",
        aliases: &["/quit", "/q"],
        takes_arg: false,
        details: "",
    },
    CommandSpec {
        name: "/add",
        usage: "/add <path>",
        category: "Knowledge Base (RAG)",
        summary: "Index a file or directory into local knowledge base",
        aliases: &[],
        takes_arg: true,
        details: "Examples:\n  /add ~/notes/project.md\n  /add ./docs",
    },
    CommandSpec {
        name: "/kb",
        usage: "/kb [sync]",
        category: "Knowledge Base (RAG)",
        summary: "List indexed documents, or '/kb sync' to prune & refresh",
        aliases: &[],
        takes_arg: false,
        details: "",
    },
    CommandSpec {
        name: "/search",
        usage: "/search <query>",
        category: "Knowledge Base (RAG)",
        summary: "Search local knowledge base directly",
        aliases: &[],
        takes_arg: true,
        details: "",
    },
    CommandSpec {
        name: "/forget",
        usage: "/forget <name|--all>",
        category: "Knowledge Base (RAG)",
        summary: "Remove matching document(s) or clear KB",
        aliases: &[],
        takes_arg: true,
        details: "",
    },
    CommandSpec {
        name: "/rag",
        usage: "/rag [on|off]",
        category: "Knowledge Base (RAG)",
        summary: "Toggle automatic RAG context injection",
        aliases: &[],
        takes_arg: false,
        details: "",
    },
    CommandSpec {
        name: "/web",
        usage: "/web <query>",
        category: "Web",
        summary: "Run a direct internet search",
        aliases: &[],
        takes_arg: true,
        details: "",
    },
];

pub fn fuzzy_subseq(needle: &str, haystack: &str) -> bool {
    let mut chars = haystack.chars();
    for ch in needle.chars() {
        if !chars.any(|c| c == ch) {
            return false;
        }
    }
    true
}

pub fn resolve_slash_command(raw_cmd: &str) -> (Option<&'static CommandSpec>, Vec<&'static CommandSpec>) {
    let cmd = raw_cmd.to_lowercase();
    for spec in COMMANDS {
        if cmd == spec.name || spec.aliases.contains(&cmd.as_str()) {
            return (Some(spec), vec![spec]);
        }
    }
    let stem = cmd.trim_start_matches('/');
    if stem.is_empty() {
        return (None, COMMANDS.iter().collect());
    }

    let prefix: Vec<&'static CommandSpec> = COMMANDS
        .iter()
        .filter(|s| s.name.trim_start_matches('/').starts_with(stem))
        .collect();
    if prefix.len() == 1 {
        return (Some(prefix[0]), prefix);
    }
    if !prefix.is_empty() {
        return (None, prefix);
    }

    let fuzzy: Vec<&'static CommandSpec> = COMMANDS
        .iter()
        .filter(|s| fuzzy_subseq(stem, s.name.trim_start_matches('/')))
        .collect();
    if fuzzy.len() == 1 {
        return (Some(fuzzy[0]), fuzzy);
    }
    (None, fuzzy)
}

pub fn filter_slash_commands(raw_prefix: &str) -> Vec<&'static CommandSpec> {
    let stem = raw_prefix.trim_start_matches('/').to_lowercase();
    if stem.is_empty() {
        return COMMANDS.iter().collect();
    }
    let mut out: Vec<&'static CommandSpec> = COMMANDS
        .iter()
        .filter(|s| s.name.trim_start_matches('/').starts_with(&stem))
        .collect();
    for s in COMMANDS {
        if !out.iter().any(|x| x.name == s.name)
            && s.aliases
                .iter()
                .any(|a| a.trim_start_matches('/').starts_with(&stem))
        {
            out.push(s);
        }
    }
    for s in COMMANDS {
        if !out.iter().any(|x| x.name == s.name)
            && fuzzy_subseq(&stem, s.name.trim_start_matches('/'))
        {
            out.push(s);
        }
    }
    out
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AgentMode {
    #[default]
    Chat,
    Research,
    Plan,
    Code,
    Organize,
    Auto,
}

impl AgentMode {
    pub const ALL: &'static [AgentMode] = &[
        AgentMode::Chat,
        AgentMode::Research,
        AgentMode::Plan,
        AgentMode::Code,
        AgentMode::Organize,
        AgentMode::Auto,
    ];

    pub fn from_name(s: &str) -> Option<Self> {
        match s.trim().to_lowercase().as_str() {
            "chat" | "default" | "assistant" => Some(Self::Chat),
            "research" | "deep" => Some(Self::Research),
            "plan" | "planning" => Some(Self::Plan),
            "code" | "dev" | "coding" => Some(Self::Code),
            "organize" | "org" => Some(Self::Organize),
            "auto" | "unattended" | "autonomous" => Some(Self::Auto),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Chat => "chat",
            Self::Research => "research",
            Self::Plan => "plan",
            Self::Code => "code",
            Self::Organize => "organize",
            Self::Auto => "auto",
        }
    }

    pub fn badge(self) -> &'static str {
        match self {
            Self::Chat => "chat",
            Self::Research => "research",
            Self::Plan => "plan",
            Self::Code => "code",
            Self::Organize => "organize",
            Self::Auto => "auto",
        }
    }

    pub fn next(self) -> Self {
        let idx = Self::ALL.iter().position(|&m| m == self).unwrap_or(0);
        Self::ALL[(idx + 1) % Self::ALL.len()]
    }

    pub fn max_steps(self) -> usize {
        match self {
            Self::Chat => 8,
            Self::Research => 16,
            Self::Plan => 8,
            Self::Code => 12,
            Self::Organize => 10,
            Self::Auto => 24,
        }
    }

    pub fn rag_top_k(self) -> usize {
        match self {
            Self::Research => 6,
            Self::Organize | Self::Auto => 5,
            Self::Code => 4,
            Self::Chat | Self::Plan => 3,
        }
    }

    pub fn allowed_tools(self) -> Option<&'static [&'static str]> {
        match self {
            Self::Chat => Some(&[
                "web_search",
                "fetch_webpage",
                "search_knowledge",
                "read_file",
                "list_dir",
            ]),
            Self::Research => Some(&[
                "web_search",
                "fetch_webpage",
                "search_knowledge",
                "read_file",
            ]),
            Self::Plan => Some(&[
                "read_file",
                "list_dir",
                "find_files",
                "grep_search",
                "search_knowledge",
            ]),
            Self::Code => Some(&[
                "read_file",
                "edit_file",
                "write_file",
                "list_dir",
                "find_files",
                "grep_search",
                "run_command",
                "search_knowledge",
                "web_search",
                "fetch_webpage",
            ]),
            Self::Organize => Some(&[
                "read_file",
                "list_dir",
                "find_files",
                "write_file",
                "search_knowledge",
            ]),
            Self::Auto => None, // All tools
        }
    }

    pub fn directive(self) -> &'static str {
        match self {
            Self::Chat => "MODE chat: balanced assistant. Answer directly. Use search/KB/files only when needed. Concise by default.",
            Self::Research => "MODE research: 1) Split question into 2-4 sub-queries and search each. 2) Fetch 2-4 best pages with focus. 3) Cross-check claims across >=2 sources.\nOUTPUT: Answer | Evidence (claim + [url]) | Gaps.",
            Self::Plan => "MODE plan (read-only): change nothing. Inspect only what is needed.\nOUTPUT: Goal | Assumptions | Phases (actions + files + verify check) | Trade-offs | Risks. End by asking for go-ahead.",
            Self::Code => "MODE code: code first, prose minimal. Locate with grep_search/list_dir, read needed line ranges, edit via unique match, run tests/checks, and report concisely.",
            Self::Organize => "MODE organize: structure input into tables, checklists, outlines, or summaries. Preserve every fact, number, name, and date. Write to a file only if asked.",
            Self::Auto => "MODE auto (unattended): never ask questions. Make reasonable assumptions and list them at the end. Chain tools until the goal is met or steps run out.\nFINISH WITH: Done | Changes | Assumptions | Unfinished.",
        }
    }
}

#[derive(Debug, Clone)]
pub struct ModelChoice {
    pub label: String,
    pub target: String,
    pub source: &'static str,
    pub size_str: String,
    pub quant: String,
    pub is_active: bool,
    pub is_recommended: bool,
}

pub fn format_size_gb(path: &PathBuf) -> String {
    fs::metadata(path)
        .map(|m| format!("{:.2} GB", m.len() as f64 / 1e9))
        .unwrap_or_default()
}

pub fn parse_quant(name: &str) -> String {
    let upper = name.to_uppercase();
    for tag in [
        "Q4_K_M", "Q4_K_S", "Q5_K_M", "Q5_K_S", "Q6_K", "Q8_0", "Q4_0", "Q4_1", "BF16", "FP16",
    ] {
        if upper.contains(tag) {
            return tag.to_string();
        }
    }
    String::new()
}

pub fn pretty_model_name(raw: &str) -> String {
    let stem = raw
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or(raw)
        .strip_suffix(".gguf")
        .unwrap_or(raw);
    let quant = parse_quant(stem);
    let cleaned = if quant.is_empty() {
        stem.to_string()
    } else {
        let up = stem.to_ascii_uppercase();
        if let Some(idx) = up.find(&quant) {
            format!("{}{}", &stem[..idx], &stem[idx + quant.len()..])
        } else {
            stem.to_string()
        }
    };
    let mut parts: Vec<String> = Vec::new();
    for tok in cleaned.split(['-', '_']) {
        let tok = tok.trim_matches('.');
        let low = tok.to_ascii_lowercase();
        if tok.is_empty()
            || matches!(
                low.as_str(),
                "huihui"
                    | "bartowski"
                    | "unsloth"
                    | "abliterated"
                    | "instruct"
                    | "it"
                    | "qat"
                    | "hf"
                    | "gguf"
                    | "meta"
            )
            || low.starts_with("q4")
            || low.starts_with("q5")
            || low.starts_with("q6")
            || low.starts_with("q8")
            || low.starts_with("q3")
            || low.starts_with("iq4")
        {
            continue;
        }
        parts.push(tok.to_string());
    }
    let base = if parts.is_empty() {
        stem.to_string()
    } else {
        parts.join(" ")
    };
    if quant.is_empty() {
        base
    } else {
        format!("{base} ({quant})")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slash_command_resolution() {
        assert_eq!(resolve_slash_command("/?").0.unwrap().name, "/help");
        assert_eq!(resolve_slash_command("/m").0.unwrap().name, "/model");
        assert_eq!(resolve_slash_command("/rec").0.unwrap().name, "/reconnect");
        let (mod_spec, mod_matches) = resolve_slash_command("/mod");
        assert!(mod_spec.is_none());
        assert!(mod_matches.iter().any(|s| s.name == "/model"));
        assert!(mod_matches.iter().any(|s| s.name == "/mode"));
        let (spec, matches) = resolve_slash_command("/el");
        assert!(spec.is_none());
        assert!(matches.iter().any(|s| s.name == "/help"));
        assert!(matches.iter().any(|s| s.name == "/model"));
    }

    #[test]
    fn quant_parsing() {
        assert_eq!(parse_quant("gemma-4-12B-it-QAT-Q4_0.gguf"), "Q4_0");
        assert_eq!(parse_quant("Qwen3.5-9B-Q8_0.gguf"), "Q8_0");
    }

    #[test]
    fn agent_modes_and_cycling() {
        assert_eq!(AgentMode::from_name("unattended"), Some(AgentMode::Auto));
        assert_eq!(AgentMode::from_name("research").unwrap().max_steps(), 16);
        assert_eq!(AgentMode::from_name("research").unwrap().rag_top_k(), 6);
        assert_eq!(AgentMode::Chat.next(), AgentMode::Research);
        assert_eq!(AgentMode::Auto.next(), AgentMode::Chat);
    }

    #[test]
    fn formats_clean_model_names() {
        assert_eq!(
            pretty_model_name("Huihui-Qwen3.5-9B-abliterated.Q4_K_S.gguf"),
            "Qwen3.5 9B (Q4_K_S)"
        );
        assert_eq!(
            pretty_model_name("gemma-4-12B-it-QAT-Q4_0.gguf"),
            "gemma 4 12B (Q4_0)"
        );
    }
}
