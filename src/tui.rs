//! Ratatui TUI for Aisura with native terminal background, pinned bottom input,
//! live model/context bar, slash popup, Ctrl+K command palette, and Ctrl+O model picker.

use chrono::Local;
use crossterm::event::{self, Event, KeyCode, KeyEvent, KeyModifiers};
use crossterm::terminal::{disable_raw_mode, enable_raw_mode};
use ratatui::backend::CrosstermBackend;
use ratatui::layout::{Constraint, Direction, Layout};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{
    Block, BorderType, Borders, List, ListItem, Paragraph, Widget, Wrap,
};
use ratatui::{Terminal, TerminalOptions, Viewport};
use serde::{Deserialize, Serialize};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tachyonfx::EffectManager;
use tokio::sync::{mpsc, watch};

use crate::agent::{
    ChatMessage, TurnContext, TurnEvent, UrlCache, build_system_prompt_with_persona,
    discover_backend, prune_old_tool_outputs, run_turn, web_search,
};
use crate::backend::{
    KNOWN_ENV_KEYS, ManagedLlamaServer, PreferredRuntime, calculate_safe_context, data_dir,
    detect_free_ram_gb, detect_free_vram_gb, detect_rebar, detect_vram_gb, find_helper_gguf,
    find_local_ggufs, load_config, load_env_overrides, pick_default_gguf, rank_ggufs,
    run_helper_completion, save_config, save_env_overrides, save_mode, scan_pc_ggufs,
};
use crate::commands::{
    AgentMode, COMMAND_CATEGORIES, COMMANDS, CommandSpec, ModelChoice, filter_slash_commands,
    format_size_gb, fuzzy_subseq, parse_quant, pretty_model_name, resolve_slash_command,
};
use crate::markdown::render_markdown;
use crate::personas::{Persona, all_personas, resolve_persona};
use crate::rag::KnowledgeBase;
use crate::safety::{ApprovalDecision, ApprovalRequest, UndoManager};

#[derive(Debug, Clone)]
enum LogEntry {
    Plain(String),
    Dim(String),
    Info(String),
    Warn(String),
    Err(String),
    User(String),
    Markdown(String),
    AssistantHeader,
    Neofetch {
        model: String,
        backend: String,
        context: String,
        hardware: String,
        cwd: String,
    },
}

enum BgEvent {
    Connected {
        base_url: String,
        models: Vec<String>,
        managed: bool,
        gguf_name: Option<String>,
    },
    ConnectErr(String),
    TurnToken(String),
    TurnTool {
        name: String,
        label: String,
    },
    TurnUsage {
        prompt_tokens: usize,
        completion_tokens: usize,
    },
    TurnDone {
        answer: String,
        cancelled: bool,
        messages: Vec<ChatMessage>,
    },
    TurnErr(String),
    CompactDone {
        messages: Vec<ChatMessage>,
        summary_count: usize,
    },
    CompactErr(String),
    SessionTitleDone(String),
    SessionTitleErr(String),
    WebDone(String),
    ScanDone(Vec<PathBuf>),
}

#[derive(Serialize, Deserialize)]
struct SavedSession {
    id: String,
    #[serde(default)]
    title: String,
    #[serde(default)]
    cwd: String,
    updated_at: String,
    model: Option<String>,
    messages: Vec<ChatMessage>,
}

#[derive(Clone)]
struct SessionSummary {
    path: PathBuf,
    id: String,
    title: String,
    cwd_name: String,
    model: String,
    updated_short: String,
    msg_count: usize,
    is_current: bool,
}

fn generate_session_title(messages: &[ChatMessage], fallback: &str) -> String {
    let raw_user = messages
        .iter()
        .find(|m| m.role == "user" && !m.content.trim().is_empty())
        .map(|m| m.content.as_str())
        .unwrap_or("");
    let cleaned = raw_user
        .split("<local_knowledge>")
        .next()
        .unwrap_or(raw_user)
        .lines()
        .filter(|l| !l.trim_start().starts_with("MODE ") && !l.trim_start().starts_with("[Mode:"))
        .collect::<Vec<_>>()
        .join(" ");
    let collapsed: String = cleaned.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.is_empty() {
        return fallback.to_string();
    }
    let mut chars = collapsed.chars();
    let first = chars.next().map(|c| c.to_uppercase().collect::<String>()).unwrap_or_default();
    let titled = format!("{first}{}", chars.as_str());
    if titled.chars().count() <= 46 {
        return titled;
    }
    let clipped: String = titled.chars().take(46).collect();
    if let Some(space_idx) = clipped.rfind(' ')
        && space_idx >= 20
    {
        return format!("{}…", &clipped[..space_idx]);
    }
    format!("{clipped}…")
}

enum Overlay {
    None,
    ModelPicker {
        choices: Vec<ModelChoice>,
        filter: String,
        cursor: usize,
    },
    CommandPalette {
        filter: String,
        cursor: usize,
    },
    SessionPicker {
        sessions: Vec<SessionSummary>,
        filter: String,
        cursor: usize,
    },
    PersonaPicker {
        personas: Vec<Persona>,
        filter: String,
        cursor: usize,
    },
    EnvEditor {
        entries: Vec<(String, String, bool)>,
        cursor: usize,
        editing: Option<(String, String)>,
    },
    Approval {
        tool_name: String,
        summary: String,
        is_dangerous: bool,
        responder: Option<tokio::sync::oneshot::Sender<ApprovalDecision>>,
    },
}

pub struct AppConfig {
    pub base_url: Option<String>,
    pub model: Option<String>,
    pub ctx_size: usize,
    pub runtime: PreferredRuntime,
    pub autostart: bool,
    pub resume_latest: bool,
    pub resume_picker: bool,
    pub persona: Option<Persona>,
}

struct AppState {
    http: reqwest::Client,
    requested_base_url: Option<String>,
    requested_model: Option<String>,
    ctx_size: usize,
    runtime: PreferredRuntime,
    autostart: bool,
    server: Arc<tokio::sync::Mutex<ManagedLlamaServer>>,
    is_managed: bool,
    base_url: Option<String>,
    server_models: Vec<String>,
    local_ggufs: Vec<PathBuf>,
    model: Option<String>,
    model_display: Option<String>,
    kb: Arc<Mutex<KnowledgeBase>>,
    workspace: PathBuf,
    undo: Arc<Mutex<UndoManager>>,
    url_cache: Arc<Mutex<UrlCache>>,
    approval_tx: mpsc::UnboundedSender<ApprovalRequest>,
    rag_enabled: bool,
    mode: AgentMode,
    persona: Option<Persona>,
    messages: Vec<ChatMessage>,
    session_id: String,
    session_title: String,
    last_prompt_tokens: usize,
    last_completion_tokens: usize,
    busy: bool,
    status_note: String,
    cancel_tx: watch::Sender<bool>,
    pending_prints: Vec<LogEntry>,
    in_code_block: bool,
    stream_buf: String,
    input: String,
    cursor_pos: usize,
    history: Vec<String>,
    history_idx: Option<usize>,
    popup_cursor: usize,
    overlay: Overlay,
    should_quit: bool,
    tick: usize,
    effects: EffectManager<()>,
    last_frame: Instant,
    bg_tx: mpsc::UnboundedSender<BgEvent>,
}

fn sessions_dir() -> PathBuf {
    if let Ok(p) = std::env::var("AISURA_SESSIONS_DIR") {
        return PathBuf::from(p);
    }
    data_dir().join("sessions")
}

fn format_tokens(t: usize) -> String {
    if t >= 1000 {
        format!("{:.1}k", t as f64 / 1000.0)
    } else {
        t.to_string()
    }
}

fn estimate_context_tokens(messages: &[ChatMessage]) -> usize {
    let chars: usize = messages
        .iter()
        .map(|m| {
            m.content.len()
                + m.tool_calls
                    .as_ref()
                    .and_then(|t| serde_json::to_string(t).ok())
                    .map(|s| s.len())
                    .unwrap_or(0)
                + 16
        })
        .sum();
    chars / 4
}

impl AppState {
    fn current_context_tokens(&self) -> usize {
        if self.last_prompt_tokens > 0 {
            self.last_prompt_tokens + self.last_completion_tokens
        } else {
            estimate_context_tokens(&self.messages)
        }
    }

    fn push_log(&mut self, entry: LogEntry) {
        self.pending_prints.push(entry);
    }

    fn start_connect(&mut self, switch_model: Option<String>) {
        if let Some(m) = switch_model.clone() {
            self.requested_model = Some(m.clone());
            self.status_note = format!(
                "loading {}...",
                Path::new(&m)
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or(&m)
            );
        } else {
            self.status_note = "connecting...".to_string();
        }

        let http = self.http.clone();
        let req_base = self.requested_base_url.clone();
        let req_model = self.requested_model.clone();
        let autostart = self.autostart;
        let ctx_size = self.ctx_size;
        let runtime = self.runtime;
        let server_arc = self.server.clone();
        let tx = self.bg_tx.clone();

        tokio::spawn(async move {
            if switch_model.is_none()
                && let Ok((url, models)) = discover_backend(&http, req_base.as_deref()).await
            {
                let _ = tx.send(BgEvent::Connected {
                    base_url: url,
                    models,
                    managed: false,
                    gguf_name: None,
                });
                return;
            }

            if !autostart || req_base.is_some() {
                let _ = tx.send(BgEvent::ConnectErr(
                    "No local LLM server found and auto-start is disabled.".to_string(),
                ));
                return;
            }

            let models_dir = crate::backend::default_models_dir();
            let ggufs = find_local_ggufs(&models_dir);
            let Some(gguf) = pick_default_gguf(&ggufs, req_model.as_deref(), ctx_size) else {
                let _ = tx.send(BgEvent::ConnectErr(format!(
                    "No .gguf models found in {}. Run /scan to search your PC or set MONARCH_MODELS_DIR.",
                    models_dir.display()
                )));
                return;
            };

            let gguf_name = gguf
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("model.gguf")
                .to_string();

            let mut srv = server_arc.lock().await;
            match srv.start_with_runtime(&gguf, runtime, 90).await {
                Ok(url) => match discover_backend(&http, Some(&url)).await {
                    Ok((base, models)) => {
                        let _ = tx.send(BgEvent::Connected {
                            base_url: base,
                            models,
                            managed: true,
                            gguf_name: Some(gguf_name),
                        });
                    }
                    Err(e) => {
                        let _ = tx.send(BgEvent::ConnectErr(e));
                    }
                },
                Err(e) => {
                    let _ = tx.send(BgEvent::ConnectErr(e));
                }
            }
        });
    }

    fn build_model_choices(&mut self) -> Vec<ModelChoice> {
        self.local_ggufs = find_local_ggufs(&crate::backend::default_models_dir());
        let ranked = rank_ggufs(&self.local_ggufs, detect_vram_gb(), self.ctx_size);
        let best = ranked.first().cloned();
        let active_name = self
            .model_display
            .as_deref()
            .or(self.model.as_deref())
            .unwrap_or("");

        let mut choices = Vec::new();
        let mut seen = Vec::new();
        for gguf in ranked {
            let name = gguf
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_string();
            let is_active = !active_name.is_empty()
                && (name == active_name || active_name.contains(&name));
            choices.push(ModelChoice {
                label: name.clone(),
                target: gguf.to_string_lossy().into_owned(),
                source: "local",
                size_str: format_size_gb(&gguf),
                quant: parse_quant(&name),
                is_active,
                is_recommended: best.as_ref() == Some(&gguf),
            });
            seen.push(name);
        }

        if !self.is_managed {
            for m in &self.server_models {
                let fname = Path::new(m).file_name().and_then(|s| s.to_str()).unwrap_or(m);
                if seen.iter().any(|s| s == m || s == fname) {
                    continue;
                }
                choices.push(ModelChoice {
                    label: m.clone(),
                    target: m.clone(),
                    source: "server",
                    size_str: String::new(),
                    quant: parse_quant(m),
                    is_active: self.model.as_deref() == Some(m.as_str()),
                    is_recommended: false,
                });
            }
        }
        choices
    }

    fn apply_model_choice(&mut self, choice: ModelChoice) {
        if choice.is_active {
            self.push_log(LogEntry::Dim(format!("* Already using {}.", choice.label)));
            return;
        }
        if choice.source == "server" && !self.is_managed && self.base_url.is_some() {
            self.model = Some(choice.target.clone());
            self.model_display = Some(choice.label.clone());
            self.requested_model = Some(choice.target);
            self.push_log(LogEntry::Info(format!(
                "* Switched model to {}",
                choice.label
            )));
            return;
        }
        if !self.is_managed && self.base_url.is_some() {
            self.push_log(LogEntry::Warn(format!(
                "! Connected to external server ({}). Load '{}' there or restart without it.",
                self.base_url.as_deref().unwrap_or(""),
                choice.label
            )));
            return;
        }
        self.start_connect(Some(choice.target));
    }

    fn apply_persona(&mut self, p: Persona) {
        self.mode = p.mode;
        let model_override = p.model.clone();
        let name = p.name.clone();
        self.persona = Some(p);
        if let Some(sys) = self.messages.first_mut() {
            sys.content = build_system_prompt_with_persona(
                self.mode,
                &self.workspace,
                self.persona.as_ref(),
            );
        }
        self.push_log(LogEntry::Info(format!(
            "✓ Summoned persona '{name}' (mode: {})",
            self.mode.badge()
        )));
        if let Some(target_model) = model_override {
            let choices = self.build_model_choices();
            let q = target_model.to_lowercase();
            if let Some(c) = choices.into_iter().find(|c| {
                c.label.to_lowercase().contains(&q) || c.target.to_lowercase().contains(&q)
            }) {
                self.apply_model_choice(c);
            } else {
                self.push_log(LogEntry::Warn(format!(
                    "! Persona model '{target_model}' not found locally; keeping current model."
                )));
            }
        }
    }

    fn save_session(&mut self, name: &str, quiet: bool) {
        if self.messages.len() <= 1 {
            if !quiet {
                self.push_log(LogEntry::Dim("* Nothing to save yet.".to_string()));
            }
            return;
        }
        let safe: String = name
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() || "_.-".contains(c) { c } else { '_' })
            .collect();
        let safe = safe.trim_matches('.').trim_matches('_');
        let id = if safe.is_empty() {
            self.session_id.clone()
        } else {
            safe.to_string()
        };
        let title = if !quiet && !name.is_empty() && name != self.session_id {
            name.to_string()
        } else if !self.session_title.is_empty() {
            self.session_title.clone()
        } else {
            generate_session_title(&self.messages, &id)
        };
        self.session_title = title.clone();
        let dir = sessions_dir();
        let _ = std::fs::create_dir_all(&dir);
        let payload = SavedSession {
            id: id.clone(),
            title: title.clone(),
            cwd: self.workspace.to_string_lossy().into_owned(),
            updated_at: Local::now().format("%Y-%m-%dT%H:%M:%S").to_string(),
            model: self.model_display.clone().or_else(|| self.model.clone()),
            messages: self.messages.clone(),
        };
        if let Ok(json) = serde_json::to_string_pretty(&payload) {
            let _ = std::fs::write(dir.join(format!("{id}.json")), json);
            if !quiet {
                self.push_log(LogEntry::Info(format!("✓ Saved session \"{title}\" ({id}).")));
            }
        }
    }

    fn list_session_files(&self) -> Vec<PathBuf> {
        let dir = sessions_dir();
        let Ok(rd) = std::fs::read_dir(dir) else {
            return Vec::new();
        };
        let mut files: Vec<PathBuf> = rd
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("json"))
            .collect();
        files.sort_by(|a, b| {
            let am = std::fs::metadata(a).and_then(|m| m.modified()).ok();
            let bm = std::fs::metadata(b).and_then(|m| m.modified()).ok();
            bm.cmp(&am)
        });
        files
    }

    fn build_session_summaries(&self) -> Vec<SessionSummary> {
        self.list_session_files()
            .into_iter()
            .filter_map(|path| {
                let raw = std::fs::read_to_string(&path).ok()?;
                let data = serde_json::from_str::<SavedSession>(&raw).ok()?;
                let title = if !data.title.trim().is_empty() {
                    data.title.clone()
                } else {
                    generate_session_title(&data.messages, &data.id)
                };
                let cwd_name = Path::new(&data.cwd)
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("")
                    .to_string();
                let model = data
                    .model
                    .as_deref()
                    .map(|m| m.strip_suffix(".gguf").unwrap_or(m))
                    .unwrap_or("")
                    .to_string();
                let updated_short = if data.updated_at.len() >= 16 {
                    data.updated_at[5..16].replace('T', " ")
                } else {
                    data.updated_at.clone()
                };
                let msg_count = data.messages.len().saturating_sub(1);
                let is_current = data.id == self.session_id;
                Some(SessionSummary {
                    path,
                    id: data.id,
                    title,
                    cwd_name,
                    model,
                    updated_short,
                    msg_count,
                    is_current,
                })
            })
            .collect()
    }

    fn load_session_file(&mut self, path: &Path) {
        if self.busy {
            self.push_log(LogEntry::Warn("! Wait for or cancel the active turn before switching sessions.".into()));
            return;
        }
        let Ok(raw) = std::fs::read_to_string(path) else {
            self.push_log(LogEntry::Warn("! Failed to read session file.".to_string()));
            return;
        };
        let Ok(data) = serde_json::from_str::<SavedSession>(&raw) else {
            self.push_log(LogEntry::Warn("! Invalid session JSON.".to_string()));
            return;
        };
        if data.messages.is_empty() {
            return;
        }
        if self.messages.len() > 1 && self.session_id != data.id {
            let cur_id = self.session_id.clone();
            self.save_session(&cur_id, true);
        }
        let title = if !data.title.trim().is_empty() {
            data.title.clone()
        } else {
            generate_session_title(&data.messages, &data.id)
        };
        let count = data.messages.len().saturating_sub(1);
        self.session_id = data.id.clone();
        self.session_title = title.clone();
        self.last_prompt_tokens = 0;
        self.last_completion_tokens = 0;
        self.push_log(LogEntry::Plain(String::new()));
        self.push_log(LogEntry::Info(format!(
            "✦ Resumed \"{title}\" ({count} messages)"
        )));
        for m in data.messages.iter().skip(1) {
            if m.role == "user" && !m.content.is_empty() {
                self.push_log(LogEntry::User(m.content.clone()));
            } else if m.role == "assistant" && !m.content.is_empty() {
                self.push_log(LogEntry::AssistantHeader);
                self.push_log(LogEntry::Markdown(m.content.clone()));
            }
        }
        self.messages = data.messages;
        if self.persona.is_some()
            && let Some(sys) = self.messages.first_mut()
        {
            sys.content = build_system_prompt_with_persona(
                self.mode,
                &self.workspace,
                self.persona.as_ref(),
            );
        }
    }

    fn print_help(&mut self, topic: &str) {
        if !topic.is_empty() {
            let q = if topic.starts_with('/') {
                topic.to_string()
            } else {
                format!("/{topic}")
            };
            let (spec, matches) = resolve_slash_command(&q);
            if let Some(s) = spec {
                let aliases = if s.aliases.is_empty() {
                    String::new()
                } else {
                    format!("  (aliases: {})", s.aliases.join(", "))
                };
                self.push_log(LogEntry::Info(format!("{}{aliases}", s.usage)));
                self.push_log(LogEntry::Plain(format!("  {}", s.summary)));
                if !s.details.is_empty() {
                    for line in s.details.lines() {
                        self.push_log(LogEntry::Dim(line.to_string()));
                    }
                }
                return;
            }
            if !matches.is_empty() {
                let names: Vec<&str> = matches.iter().map(|m| m.name).collect();
                self.push_log(LogEntry::Warn(format!(
                    "! Ambiguous help topic '{topic}'. Matches: {}",
                    names.join(", ")
                )));
                return;
            }
            self.push_log(LogEntry::Warn(format!(
                "! Unknown command '{topic}'. Showing all commands."
            )));
        }

        for cat in COMMAND_CATEGORIES {
            self.push_log(LogEntry::Info(format!("\n{cat}")));
            for s in COMMANDS {
                if s.category != *cat {
                    continue;
                }
                let alias = if s.aliases.is_empty() {
                    String::new()
                } else {
                    format!(" ({})", s.aliases.join(", "))
                };
                self.push_log(LogEntry::Plain(format!(
                    "  {:<22} {}{}",
                    s.usage, s.summary, alias
                )));
            }
        }
        self.push_log(LogEntry::Dim(
            "Shortcuts: Tab complete · ↑/↓ history · PageUp/Dn scroll · Ctrl+K palette · Ctrl+O models · Ctrl+C cancel/quit"
                .to_string(),
        ));
    }

    fn handle_slash(&mut self, text: &str) {
        let mut parts = text.splitn(2, char::is_whitespace);
        let raw_cmd = parts.next().unwrap_or("");
        let arg = parts.next().unwrap_or("").trim();

        if raw_cmd == "/" {
            self.print_help("");
            return;
        }

        let (spec, matches) = resolve_slash_command(raw_cmd);
        let Some(spec) = spec else {
            if !matches.is_empty() {
                let opts: Vec<&str> = matches.iter().map(|m| m.name).collect();
                self.push_log(LogEntry::Warn(format!(
                    "! Ambiguous command '{raw_cmd}'. Did you mean: {}?",
                    opts.join(", ")
                )));
            } else {
                self.push_log(LogEntry::Warn(format!(
                    "! Unknown command '{raw_cmd}'. Type /help (or /?)."
                )));
            }
            return;
        };

        let cmd = spec.name;
        if raw_cmd.to_lowercase() != cmd && !spec.aliases.contains(&raw_cmd.to_lowercase().as_str()) {
            self.push_log(LogEntry::Dim(format!("* -> {cmd}")));
        }

        match cmd {
            "/exit" => self.should_quit = true,
            "/help" => self.print_help(arg),
            "/clear" => {
                if self.busy {
                    self.push_log(LogEntry::Warn("! Cancel the active turn before clearing.".into()));
                    return;
                }
                self.messages = vec![ChatMessage::system(build_system_prompt_with_persona(
                    self.mode,
                    &self.workspace,
                    self.persona.as_ref(),
                ))];
                self.last_prompt_tokens = 0;
                self.last_completion_tokens = 0;
                self.session_id = Local::now().format("%Y%m%d-%H%M%S").to_string();
                self.session_title.clear();
                self.push_log(LogEntry::Dim("* Conversation cleared.".to_string()));
            }
            "/undo" => {
                let res = self.undo.lock().map(|mut u| u.undo_last()).map_err(|_| ());
                match res {
                    Ok(Ok(msg)) => self.push_log(LogEntry::Info(format!("✓ {msg}"))),
                    Ok(Err(e)) => self.push_log(LogEntry::Warn(format!("! {e}"))),
                    Err(_) => self.push_log(LogEntry::Err("! Undo lock error.".into())),
                }
            }
            "/ctx" => {
                if arg.is_empty() {
                    let used = self.current_context_tokens();
                    self.push_log(LogEntry::Info(format!(
                        "Context: {}/{} tokens (use '/ctx auto' or '/ctx <size>' to change)",
                        format_tokens(used),
                        format_tokens(self.ctx_size)
                    )));
                    return;
                }
                let next_ctx = if arg.eq_ignore_ascii_case("auto") {
                    let gguf = self
                        .model_display
                        .as_deref()
                        .and_then(|n| self.local_ggufs.iter().find(|p| p.to_string_lossy().contains(n)))
                        .map(|p| p.as_path());
                    calculate_safe_context(gguf, detect_vram_gb())
                } else if let Ok(v) = arg.parse::<usize>() {
                    v.clamp(2048, 131072)
                } else {
                    self.push_log(LogEntry::Warn("! Usage: /ctx [size|auto]".into()));
                    return;
                };
                self.ctx_size = next_ctx;
                let server_arc = self.server.clone();
                tokio::spawn(async move {
                    let mut srv = server_arc.lock().await;
                    srv.ctx_size = next_ctx;
                });
                if self.is_managed {
                    self.push_log(LogEntry::Info(format!(
                        "* Reconfiguring managed llama-server to ctx={next_ctx}..."
                    )));
                    let cur = self.model_display.clone();
                    self.start_connect(cur);
                } else {
                    self.push_log(LogEntry::Info(format!("* Context limit set to {next_ctx}.")));
                }
            }
            "/reconnect" => self.start_connect(None),
            "/scan" => {
                if self.busy {
                    self.push_log(LogEntry::Warn("! Busy with another task...".into()));
                    return;
                }
                let root = if arg.is_empty() {
                    None
                } else {
                    Some(expand_tilde(arg))
                };
                self.busy = true;
                self.status_note = "scanning disk for .gguf...".to_string();
                let tx = self.bg_tx.clone();
                tokio::task::spawn_blocking(move || {
                    let found = scan_pc_ggufs(root.as_deref());
                    let _ = tx.send(BgEvent::ScanDone(found));
                });
            }
            "/mode" => {
                if arg.is_empty() {
                    let list = AgentMode::ALL
                        .iter()
                        .map(|m| {
                            if *m == self.mode {
                                format!("{} (active)", m.badge())
                            } else {
                                m.badge().to_string()
                            }
                        })
                        .collect::<Vec<_>>()
                        .join("  ·  ");
                    self.push_log(LogEntry::Info(format!("Modes: {list}")));
                    self.push_log(LogEntry::Dim("Use Shift+Tab to cycle or /mode <name>.".into()));
                    return;
                }
                if let Some(m) = AgentMode::from_name(arg) {
                    self.mode = m;
                    save_mode(m.name());
                    if let Some(sys) = self.messages.first_mut() {
                        sys.content = build_system_prompt_with_persona(
                            m,
                            &self.workspace,
                            self.persona.as_ref(),
                        );
                    }
                    self.push_log(LogEntry::Info(format!(
                        "* Mode set to {} (max_steps={}, rag_top_k={})",
                        m.badge(),
                        m.max_steps(),
                        m.rag_top_k()
                    )));
                } else {
                    self.push_log(LogEntry::Warn(format!(
                        "! Unknown mode '{arg}'. Valid: chat, research, plan, code, organize, auto."
                    )));
                }
            }
            "/plan" | "/research" | "/code" | "/organize" | "/auto" => {
                let Some(m) = AgentMode::from_name(cmd.trim_start_matches('/')) else {
                    return;
                };
                if arg.is_empty() {
                    self.mode = m;
                    save_mode(m.name());
                    if let Some(sys) = self.messages.first_mut() {
                        sys.content = build_system_prompt_with_persona(
                            m,
                            &self.workspace,
                            self.persona.as_ref(),
                        );
                    }
                    self.push_log(LogEntry::Info(format!(
                        "* Mode set to {} (max_steps={}, rag_top_k={})",
                        m.badge(),
                        m.max_steps(),
                        m.rag_top_k()
                    )));
                } else {
                    self.submit_chat_prompt(arg.to_string(), Some(m));
                }
            }
            "/status" => {
                let (docs, chunks) = self.kb.lock().map(|k| k.stats()).unwrap_or((0, 0));
                let used = self.current_context_tokens();
                let rag = if self.rag_enabled { "on" } else { "off" };
                let srv = if self.is_managed {
                    "llama-server (managed)"
                } else {
                    self.base_url.as_deref().unwrap_or("offline")
                };
                self.push_log(LogEntry::Dim(format!(
                    "Model: {} | Context: {}/{} | Backend: {srv}",
                    self.model_display
                        .as_deref()
                        .or(self.model.as_deref())
                        .unwrap_or("none"),
                    format_tokens(used),
                    format_tokens(self.ctx_size)
                )));
                self.push_log(LogEntry::Dim(format!(
                    "RAG: {rag} | KB: {docs} docs, {chunks} chunks"
                )));
            }
            "/model" => {
                let choices = self.build_model_choices();
                if choices.is_empty() && arg.is_empty() {
                    self.push_log(LogEntry::Warn("! No local GGUFs or server models found.".into()));
                    return;
                }
                if arg.is_empty() {
                    let cur = choices.iter().position(|c| c.is_active).unwrap_or(0);
                    self.overlay = Overlay::ModelPicker {
                        choices,
                        filter: String::new(),
                        cursor: cur,
                    };
                    return;
                }
                if let Ok(idx) = arg.parse::<usize>() {
                    if idx >= 1 && idx <= choices.len() {
                        self.apply_model_choice(choices[idx - 1].clone());
                    } else {
                        self.push_log(LogEntry::Warn(format!(
                            "! Invalid model index {idx} (1..{}).",
                            choices.len()
                        )));
                    }
                    return;
                }
                let q = arg.to_lowercase();
                let mut m: Vec<ModelChoice> = choices
                    .iter()
                    .filter(|c| c.label.to_lowercase().contains(&q) || c.target.to_lowercase().contains(&q))
                    .cloned()
                    .collect();
                if m.is_empty() {
                    m = choices
                        .iter()
                        .filter(|c| fuzzy_subseq(&q, &c.label.to_lowercase()))
                        .cloned()
                        .collect();
                }
                if m.len() == 1 {
                    self.apply_model_choice(m.remove(0));
                } else if m.len() > 1 {
                    self.overlay = Overlay::ModelPicker {
                        choices,
                        filter: arg.to_string(),
                        cursor: 0,
                    };
                } else if Path::new(arg).is_file() {
                    self.start_connect(Some(arg.to_string()));
                } else {
                    self.push_log(LogEntry::Warn(format!("! No model matching '{arg}'.")));
                    self.overlay = Overlay::ModelPicker {
                        choices,
                        filter: String::new(),
                        cursor: 0,
                    };
                }
            }
            "/add" => {
                if arg.is_empty() {
                    self.push_log(LogEntry::Warn("! Usage: /add <file_or_dir>".into()));
                    return;
                }
                let expanded = expand_tilde(arg);
                let res = self.kb.lock().map(|mut k| k.add_path(&expanded)).map_err(|_| ());
                match res {
                    Ok(Ok((files, chunks))) => self.push_log(LogEntry::Info(format!(
                        "* Indexed {files} file(s), {chunks} chunk(s)."
                    ))),
                    Ok(Err(e)) => self.push_log(LogEntry::Err(format!("! Failed: {e}"))),
                    Err(_) => self.push_log(LogEntry::Err("! KB lock error.".into())),
                }
            }
            "/kb" => {
                if arg.eq_ignore_ascii_case("sync") {
                    let synced = self.kb.lock().ok().map(|mut k| k.sync());
                    if let Some((pruned, updated)) = synced {
                        self.push_log(LogEntry::Info(format!(
                            "* KB synced: {pruned} pruned, {updated} updated."
                        )));
                    }
                    return;
                }
                let sources = self.kb.lock().map(|k| k.list_sources()).unwrap_or_default();
                if sources.is_empty() {
                    self.push_log(LogEntry::Dim(
                        "* Knowledge base is empty. Use /add <path> to index files.".into(),
                    ));
                    return;
                }
                for (src, cnt, ts) in sources {
                    self.push_log(LogEntry::Plain(format!("  {src}  ({cnt} chunks, {ts})")));
                }
            }
            "/search" => {
                if arg.is_empty() {
                    self.push_log(LogEntry::Warn("! Usage: /search <query>".into()));
                    return;
                }
                let hits = self.kb.lock().map(|k| k.search(arg, 4)).unwrap_or_default();
                if hits.is_empty() {
                    self.push_log(LogEntry::Dim("* No matching knowledge found.".into()));
                    return;
                }
                for h in hits {
                    let name = Path::new(&h.source).file_name().and_then(|s| s.to_str()).unwrap_or(&h.source);
                    let preview: String = h.content.replace('\n', " ").chars().take(160).collect();
                    self.push_log(LogEntry::Plain(format!(
                        "  {name}#{} ({}): {preview}...",
                        h.chunk_index, h.score
                    )));
                }
            }
            "/forget" => {
                if arg.is_empty() {
                    self.push_log(LogEntry::Warn("! Usage: /forget <name|--all>".into()));
                    return;
                }
                let removed = self.kb.lock().map(|mut k| k.forget(arg)).unwrap_or(0);
                self.push_log(LogEntry::Dim(format!(
                    "* Removed {removed} document(s) from KB."
                )));
            }
            "/rag" => {
                match arg.to_lowercase().as_str() {
                    "on" | "true" | "1" => self.rag_enabled = true,
                    "off" | "false" | "0" => self.rag_enabled = false,
                    _ => self.rag_enabled = !self.rag_enabled,
                }
                save_config(None, Some(self.rag_enabled));
                self.push_log(LogEntry::Dim(format!(
                    "* Automatic RAG injection is now {}.",
                    if self.rag_enabled { "on" } else { "off" }
                )));
            }
            "/save" => {
                let name = if arg.is_empty() {
                    self.session_id.clone()
                } else {
                    arg.to_string()
                };
                self.save_session(&name, false);
            }
            "/session-title" => {
                if !arg.is_empty() {
                    let clean: String = arg
                        .split_whitespace()
                        .collect::<Vec<_>>()
                        .join(" ")
                        .chars()
                        .take(46)
                        .collect();
                    self.session_title = clean.clone();
                    let sid = self.session_id.clone();
                    self.save_session(&sid, true);
                    self.push_log(LogEntry::Info(format!(
                        "✓ Session title set: \"{clean}\""
                    )));
                } else {
                    self.trigger_session_title();
                }
            }
            "/session-delete" => {
                if arg.is_empty() {
                    if self.busy {
                        self.push_log(LogEntry::Warn(
                            "! Cancel the active turn before deleting the current session.".into(),
                        ));
                        return;
                    }
                    let cur_path = sessions_dir().join(format!("{}.json", self.session_id));
                    if cur_path.exists() {
                        let _ = std::fs::remove_file(&cur_path);
                    }
                    self.messages = vec![ChatMessage::system(build_system_prompt_with_persona(
                        self.mode,
                        &self.workspace,
                        self.persona.as_ref(),
                    ))];
                    self.last_prompt_tokens = 0;
                    self.last_completion_tokens = 0;
                    self.session_id = Local::now().format("%Y%m%d-%H%M%S").to_string();
                    self.session_title.clear();
                    self.push_log(LogEntry::Info("✓ Deleted current session.".into()));
                    return;
                }
                let sessions = self.build_session_summaries();
                if sessions.is_empty() {
                    self.push_log(LogEntry::Dim("* No saved sessions yet.".into()));
                    return;
                }
                if let Ok(idx) = arg.parse::<usize>() {
                    if idx >= 1 && idx <= sessions.len() {
                        let target = &sessions[idx - 1];
                        let _ = std::fs::remove_file(&target.path);
                        if target.is_current {
                            self.session_title.clear();
                        }
                        self.push_log(LogEntry::Info(format!(
                            "✓ Deleted session \"{}\".",
                            target.title
                        )));
                    } else {
                        self.push_log(LogEntry::Warn(format!(
                            "! Invalid session index {idx} (1..{}).",
                            sessions.len()
                        )));
                    }
                    return;
                }
                let q = arg.to_lowercase();
                let matches: Vec<&SessionSummary> = sessions
                    .iter()
                    .filter(|s| {
                        s.title.to_lowercase().contains(&q) || s.id.to_lowercase().contains(&q)
                    })
                    .collect();
                if matches.len() == 1 {
                    let target = matches[0];
                    let _ = std::fs::remove_file(&target.path);
                    if target.is_current {
                        self.session_title.clear();
                    }
                    self.push_log(LogEntry::Info(format!(
                        "✓ Deleted session \"{}\".",
                        target.title
                    )));
                } else if matches.len() > 1 {
                    self.overlay = Overlay::SessionPicker {
                        sessions,
                        filter: arg.to_string(),
                        cursor: 0,
                    };
                } else {
                    self.push_log(LogEntry::Warn(format!("! No session matching '{arg}'.")));
                }
            }
            "/sessions" => {
                let sessions = self.build_session_summaries();
                if sessions.is_empty() {
                    self.push_log(LogEntry::Dim("* No saved sessions yet.".into()));
                    return;
                }
                if arg.is_empty() {
                    let cur = sessions.iter().position(|s| s.is_current).unwrap_or(0);
                    self.overlay = Overlay::SessionPicker {
                        sessions,
                        filter: String::new(),
                        cursor: cur,
                    };
                    return;
                }
                if let Ok(idx) = arg.parse::<usize>() {
                    if idx >= 1 && idx <= sessions.len() {
                        self.load_session_file(&sessions[idx - 1].path);
                    } else {
                        self.push_log(LogEntry::Warn(format!(
                            "! Invalid session index {idx} (1..{}).",
                            sessions.len()
                        )));
                    }
                    return;
                }
                let q = arg.to_lowercase();
                let matches: Vec<&SessionSummary> = sessions
                    .iter()
                    .filter(|s| {
                        s.title.to_lowercase().contains(&q)
                            || s.id.to_lowercase().contains(&q)
                            || s.cwd_name.to_lowercase().contains(&q)
                    })
                    .collect();
                if matches.len() == 1 {
                    let p = matches[0].path.clone();
                    self.load_session_file(&p);
                } else if matches.len() > 1 {
                    self.overlay = Overlay::SessionPicker {
                        sessions,
                        filter: arg.to_string(),
                        cursor: 0,
                    };
                } else {
                    self.push_log(LogEntry::Warn(format!("! No session matching '{arg}'.")));
                }
            }
            "/persona" => {
                if arg.is_empty() {
                    let personas = all_personas();
                    let cur = self
                        .persona
                        .as_ref()
                        .and_then(|ap| {
                            personas
                                .iter()
                                .position(|p| p.name.eq_ignore_ascii_case(&ap.name))
                        })
                        .unwrap_or(0);
                    self.overlay = Overlay::PersonaPicker {
                        personas,
                        filter: String::new(),
                        cursor: cur,
                    };
                } else if let Some(p) = resolve_persona(arg) {
                    self.apply_persona(p);
                } else {
                    self.push_log(LogEntry::Warn(format!(
                        "! Unknown persona '{arg}'. Use /persona to list presets."
                    )));
                }
            }
            "/tidy" => {
                let (apply, raw_path) = if let Some(rest) = arg.strip_prefix("apply") {
                    (true, rest.trim())
                } else {
                    (false, arg)
                };
                let target = if raw_path.is_empty() {
                    self.workspace.clone()
                } else if let Some(rest) = raw_path.strip_prefix("~/") {
                    dirs::home_dir()
                        .unwrap_or_else(|| self.workspace.clone())
                        .join(rest)
                } else {
                    let p = PathBuf::from(raw_path);
                    if p.is_absolute() { p } else { self.workspace.join(p) }
                };
                match crate::butler::plan_tidy(&target) {
                    Ok(moves) if moves.is_empty() => {
                        self.push_log(LogEntry::Dim(format!(
                            "* Folder is already tidy: {}",
                            target.display()
                        )));
                    }
                    Ok(moves) if apply => match crate::butler::apply_tidy(&moves) {
                        Ok(counts) => {
                            let summary = counts
                                .into_iter()
                                .map(|(c, n)| format!("{c} ({n})"))
                                .collect::<Vec<_>>()
                                .join(", ");
                            self.push_log(LogEntry::Info(format!(
                                "✓ Butler tidied {} file(s) in {}: {summary}",
                                moves.len(),
                                target.display()
                            )));
                        }
                        Err(e) => self.push_log(LogEntry::Err(format!("! {e}"))),
                    },
                    Ok(moves) => {
                        self.push_log(LogEntry::Info(format!(
                            "Butler plan for {} ({} file(s)):",
                            target.display(),
                            moves.len()
                        )));
                        for mv in moves.iter().take(12) {
                            let from_n = mv.from.file_name().and_then(|s| s.to_str()).unwrap_or("");
                            let to_n = mv.to.file_name().and_then(|s| s.to_str()).unwrap_or("");
                            self.push_log(LogEntry::Dim(format!(
                                "  {from_n} -> {}/{to_n}",
                                mv.category
                            )));
                        }
                        if moves.len() > 12 {
                            self.push_log(LogEntry::Dim(format!(
                                "  ...and {} more",
                                moves.len() - 12
                            )));
                        }
                        let hint = if raw_path.is_empty() {
                            "/tidy apply".to_string()
                        } else {
                            format!("/tidy apply {raw_path}")
                        };
                        self.push_log(LogEntry::Dim(format!("Run '{hint}' to apply.")));
                    }
                    Err(e) => self.push_log(LogEntry::Err(format!("! {e}"))),
                }
            }
            "/mem-config" => match crate::backend::generate_and_save_mem_configs() {
                Ok((path, cfgs)) => {
                    self.push_log(LogEntry::Info(format!(
                        "✓ Generated {} memory config(s) -> {}",
                        cfgs.len(),
                        path.display()
                    )));
                    for c in cfgs {
                        self.push_log(LogEntry::Dim(format!(
                            "  {} · {:.2}G · {} · ctx={} · ngl={} · kv={}",
                            c.model, c.size_gb, c.tier, c.ctx_size, c.gpu_layers, c.kv_cache_type
                        )));
                    }
                }
                Err(e) => self.push_log(LogEntry::Err(format!("! {e}"))),
            },
            "/env" => {
                if arg.is_empty() {
                    self.overlay = Overlay::EnvEditor {
                        entries: build_env_entries(),
                        cursor: 0,
                        editing: None,
                    };
                } else if let Some(rest) = arg.strip_prefix("unset ") {
                    let key = rest.trim();
                    if key.is_empty() {
                        self.push_log(LogEntry::Warn("! Usage: /env unset <KEY>".into()));
                    } else {
                        match remove_env_override(key) {
                            Ok(()) => self.push_log(LogEntry::Info(format!("✓ Removed env var {key}"))),
                            Err(e) => self.push_log(LogEntry::Err(format!("! {e}"))),
                        }
                    }
                } else if let Some((k, v)) = arg.split_once('=') {
                    let key = k.trim();
                    let val = v.trim();
                    if key.is_empty() {
                        self.push_log(LogEntry::Warn("! Env key cannot be empty.".into()));
                    } else {
                        match set_env_override(key, val) {
                            Ok(()) => self.push_log(LogEntry::Info(format!("✓ Set {key}={val}"))),
                            Err(e) => self.push_log(LogEntry::Err(format!("! {e}"))),
                        }
                    }
                } else {
                    self.push_log(LogEntry::Warn(
                        "! Usage: /env | /env KEY=VALUE | /env unset KEY".into(),
                    ));
                }
            }
            "/copy" => {
                let last = self
                    .messages
                    .iter()
                    .rev()
                    .find(|m| m.role == "assistant" && !m.content.is_empty())
                    .map(|m| m.content.clone());
                let Some(txt) = last else {
                    self.push_log(LogEntry::Warn("! No assistant response to copy.".into()));
                    return;
                };
                let copied = [("wl-copy", &[][..]), ("xclip", &["-selection", "clipboard"]), ("xsel", &["--clipboard", "--input"])]
                    .iter()
                    .any(|(bin, args)| {
                        Command::new(bin)
                            .args(*args)
                            .stdin(Stdio::piped())
                            .spawn()
                            .and_then(|mut child| {
                                if let Some(mut stdin) = child.stdin.take() {
                                    let _ = stdin.write_all(txt.as_bytes());
                                }
                                child.wait()
                            })
                            .map(|st| st.success())
                            .unwrap_or(false)
                    });
                if copied {
                    self.push_log(LogEntry::Info(format!(
                        "* Copied last response to clipboard ({} chars).",
                        txt.len()
                    )));
                } else {
                    self.push_log(LogEntry::Warn(
                        "! No clipboard tool found (install wl-copy or xclip).".into(),
                    ));
                }
            }
            "/compact" => {
                self.trigger_compaction();
            }
            "/web" => {
                if arg.is_empty() {
                    self.push_log(LogEntry::Warn("! Usage: /web <query>".into()));
                    return;
                }
                let q = arg.to_string();
                self.push_log(LogEntry::Dim(format!("  → [search] {q}")));
                let http = self.http.clone();
                let tx = self.bg_tx.clone();
                tokio::spawn(async move {
                    let res = web_search(&http, &q, 5).await;
                    let _ = tx.send(BgEvent::WebDone(res));
                });
            }
            _ => {}
        }
    }

    fn submit_prompt(&mut self) {
        let raw = self.input.trim().to_string();
        self.input.clear();
        self.cursor_pos = 0;
        self.history_idx = None;
        self.popup_cursor = 0;

        if raw.is_empty() {
            return;
        }
        if self.history.last().map(String::as_str) != Some(raw.as_str()) {
            self.history.push(raw.clone());
        }
        if raw.starts_with('/') {
            self.handle_slash(&raw);
            return;
        }
        self.submit_chat_prompt(raw, None);
    }

    fn trigger_compaction(&mut self) {
        if self.busy {
            self.push_log(LogEntry::Warn("! Still working on the previous request...".into()));
            return;
        }
        if self.messages.len() <= 5 {
            self.push_log(LogEntry::Dim("* Conversation is already compact.".into()));
            return;
        }
        let (Some(base), Some(model)) = (self.base_url.clone(), self.model.clone()) else {
            self.push_log(LogEntry::Warn("! Connect a model before compacting.".into()));
            return;
        };
        self.busy = true;
        self.status_note = "compacting...".to_string();
        let older = self.messages[1..self.messages.len() - 4].to_vec();
        let recent = self.messages[self.messages.len() - 4..].to_vec();
        let sys_msg = self.messages[0].clone();
        let http = self.http.clone();
        let tx = self.bg_tx.clone();
        let count = older.len();
        tokio::spawn(async move {
            let transcript: String = older
                .iter()
                .filter(|m| !m.content.is_empty())
                .map(|m| format!("{}: {}", m.role, m.content.chars().take(600).collect::<String>()))
                .collect::<Vec<_>>()
                .join("\n");
            let endpoint = format!("{}/chat/completions", base.trim_end_matches('/'));
            let payload = serde_json::json!({
                "model": model,
                "messages": [
                    {"role": "system", "content": "Compress this conversation for continuation. Keep verbatim: Goal | Done | Facts | Files | Open. Drop chatter."},
                    {"role": "user", "content": transcript}
                ]
            });
            let api_key = std::env::var("LOCAL_LLM_API_KEY").unwrap_or_else(|_| "local".into());
            match http.post(&endpoint).bearer_auth(api_key).json(&payload).send().await {
                Ok(r) if r.status().is_success() => {
                    if let Ok(v) = r.json::<serde_json::Value>().await {
                        let sum = v["choices"][0]["message"]["content"].as_str().unwrap_or("").to_string();
                        let mut next = vec![
                            sys_msg,
                            ChatMessage::system(format!("Summary of earlier conversation:\n{sum}")),
                        ];
                        next.extend(recent);
                        let _ = tx.send(BgEvent::CompactDone { messages: next, summary_count: count });
                        return;
                    }
                    let _ = tx.send(BgEvent::CompactErr("Invalid compact response".into()));
                }
                Ok(r) => {
                    let _ = tx.send(BgEvent::CompactErr(format!("HTTP {}", r.status())));
                }
                Err(e) => {
                    let _ = tx.send(BgEvent::CompactErr(e.to_string()));
                }
            }
        });
    }

    fn trigger_session_title(&mut self) {
        if self.busy {
            self.push_log(LogEntry::Warn("! Still working on the previous request...".into()));
            return;
        }
        if self.messages.len() <= 1 {
            self.push_log(LogEntry::Dim("* Nothing to title yet.".into()));
            return;
        }
        let helper = find_helper_gguf();
        let main_conn = self.base_url.clone().zip(self.model.clone());
        if helper.is_none() && main_conn.is_none() {
            self.push_log(LogEntry::Warn(
                "! Connect a model or install the helper GGUF before generating a session title.".into(),
            ));
            return;
        }
        self.busy = true;
        self.status_note = "titling session...".to_string();
        let convo = self.messages[1..].to_vec();
        let http = self.http.clone();
        let tx = self.bg_tx.clone();
        tokio::spawn(async move {
            let mut transcript = String::new();
            for m in convo.iter().filter(|m| !m.content.is_empty()) {
                let snippet: String = m.content.chars().take(400).collect();
                let line = format!("{}: {}\n", m.role, snippet);
                if transcript.len() + line.len() > 6000 {
                    break;
                }
                transcript.push_str(&line);
            }
            let sys_prompt = "Summarize the whole conversation into a concise, descriptive session title (3 to 7 words, max 46 characters). Return ONLY the title text with no quotes, prefix, or markdown.";
            let clean_title = |raw: &str| -> String {
                let first_line = raw.lines().find(|l| !l.trim().is_empty()).unwrap_or("");
                let cleaned = first_line
                    .trim()
                    .trim_matches(|c| c == '"' || c == '\'' || c == '`')
                    .split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" ");
                cleaned.chars().take(46).collect()
            };

            if let Some(helper_path) = helper {
                if let Ok(raw) = run_helper_completion(&helper_path, sys_prompt, &transcript, 32).await {
                    let title = clean_title(&raw);
                    if !title.is_empty() {
                        let _ = tx.send(BgEvent::SessionTitleDone(title));
                        return;
                    }
                }
            }

            let Some((base, model)) = main_conn else {
                let _ = tx.send(BgEvent::SessionTitleErr("Helper model failed and no main model connected".into()));
                return;
            };
            let endpoint = format!("{}/chat/completions", base.trim_end_matches('/'));
            let payload = serde_json::json!({
                "model": model,
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": transcript}
                ],
                "max_tokens": 32,
                "temperature": 0.2
            });
            let api_key = std::env::var("LOCAL_LLM_API_KEY").unwrap_or_else(|_| "local".into());
            match http.post(&endpoint).bearer_auth(api_key).json(&payload).send().await {
                Ok(r) if r.status().is_success() => {
                    if let Ok(v) = r.json::<serde_json::Value>().await {
                        let raw = v["choices"][0]["message"]["content"].as_str().unwrap_or("");
                        let title = clean_title(raw);
                        if !title.is_empty() {
                            let _ = tx.send(BgEvent::SessionTitleDone(title));
                            return;
                        }
                    }
                    let _ = tx.send(BgEvent::SessionTitleErr("Empty title returned".into()));
                }
                Ok(r) => {
                    let _ = tx.send(BgEvent::SessionTitleErr(format!("HTTP {}", r.status())));
                }
                Err(e) => {
                    let _ = tx.send(BgEvent::SessionTitleErr(e.to_string()));
                }
            }
        });
    }

    fn submit_chat_prompt(&mut self, raw: String, mode_override: Option<AgentMode>) {
        if self.busy {
            self.push_log(LogEntry::Warn("! Still working on the previous request...".into()));
            return;
        }
        let (Some(base_url), Some(model)) = (self.base_url.clone(), self.model.clone()) else {
            self.push_log(LogEntry::Err("! No local model connected. Run /reconnect or /model.".into()));
            return;
        };

        let active_mode = mode_override.unwrap_or(self.mode);
        self.push_log(LogEntry::Plain(String::new()));
        self.push_log(LogEntry::User(raw.clone()));

        // Stage 1 deterministic pruning if context > 70%
        if self.ctx_size > 0 && self.current_context_tokens() * 100 / self.ctx_size >= 70 {
            let pruned = prune_old_tool_outputs(&mut self.messages, 6);
            if pruned > 0 {
                self.push_log(LogEntry::Dim(format!(
                    "  * [compact] pruned {pruned} old tool observations"
                )));
            }
        }

        // Update system prompt for active mode (delta at end for KV-cache prefix reuse)
        if let Some(sys) = self.messages.first_mut() {
            sys.content = build_system_prompt_with_persona(
                active_mode,
                &self.workspace,
                self.persona.as_ref(),
            );
        }

        let mut llm_prompt = raw.clone();
        if self.rag_enabled {
            let top_k = active_mode.rag_top_k();
            let ctx = self
                .kb
                .lock()
                .ok()
                .filter(|k| k.stats().1 > 0)
                .map(|k| k.format_context(&raw, top_k, 2400))
                .unwrap_or_default();
            if !ctx.is_empty() {
                self.push_log(LogEntry::Dim("  * [rag] local knowledge injected".into()));
                llm_prompt = format!("{llm_prompt}\n\n<local_knowledge>\n{ctx}\n</local_knowledge>");
            }
        }

        let user_idx = self.messages.len();
        self.messages.push(ChatMessage::user(llm_prompt));

        self.busy = true;
        self.status_note = "thinking...".to_string();
        self.stream_buf.clear();
        let _ = self.cancel_tx.send(false);

        let mut msgs = self.messages.clone();
        let http = self.http.clone();
        let workspace = self.workspace.clone();
        let kb = self.kb.clone();
        let undo = self.undo.clone();
        let cache = self.url_cache.clone();
        let approval_tx = Some(self.approval_tx.clone());
        let cancel_rx = self.cancel_tx.subscribe();
        let tx = self.bg_tx.clone();
        let api_key = std::env::var("LOCAL_LLM_API_KEY").unwrap_or_else(|_| "local".into());

        tokio::spawn(async move {
            let mut tctx = TurnContext {
                http: &http,
                base_url: &base_url,
                api_key: &api_key,
                model: &model,
                mode: active_mode,
                workspace: &workspace,
                kb: &kb,
                undo: &undo,
                url_cache: &cache,
                approval_tx,
                session_allow_mutations: false,
                cancel_rx,
            };
            let res = run_turn(&mut tctx, &mut msgs, |ev| {
                match ev {
                    TurnEvent::Token(t) => {
                        let _ = tx.send(BgEvent::TurnToken(t));
                    }
                    TurnEvent::ToolCall { name, label } => {
                        let _ = tx.send(BgEvent::TurnTool { name, label });
                    }
                    TurnEvent::Usage { prompt_tokens, completion_tokens } => {
                        let _ = tx.send(BgEvent::TurnUsage { prompt_tokens, completion_tokens });
                    }
                }
            })
            .await;

            match res {
                Ok((answer, cancelled)) => {
                    if let Some(m) = msgs.get_mut(user_idx) {
                        m.content = raw;
                    }
                    let _ = tx.send(BgEvent::TurnDone {
                        answer,
                        cancelled,
                        messages: msgs,
                    });
                }
                Err(e) => {
                    let _ = tx.send(BgEvent::TurnErr(e));
                }
            }
        });
    }
}

fn expand_tilde(p: &str) -> PathBuf {
    if let Some(rest) = p.strip_prefix("~/")
        && let Some(home) = dirs::home_dir()
    {
        return home.join(rest);
    }
    PathBuf::from(p)
}

pub async fn run_tui(cfg: AppConfig) -> Result<i32, String> {
    let kb_path = crate::rag::default_db_path();
    let kb = Arc::new(Mutex::new(KnowledgeBase::open(kb_path)?));
    let workspace = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let session_id = Local::now().format("%Y%m%d-%H%M%S").to_string();
    let undo = Arc::new(Mutex::new(UndoManager::new(&workspace, &session_id)));
    let url_cache = Arc::new(Mutex::new(UrlCache::default()));
    let http = reqwest::Client::new();
    let server = Arc::new(tokio::sync::Mutex::new(ManagedLlamaServer::new(1234, cfg.ctx_size, 99)));
    let (bg_tx, mut bg_rx) = mpsc::unbounded_channel::<BgEvent>();
    let (approval_tx, mut approval_rx) = mpsc::unbounded_channel::<ApprovalRequest>();
    let (cancel_tx, _) = watch::channel(false);
    let saved_cfg = load_config();
    let init_mode = cfg
        .persona
        .as_ref()
        .map(|p| p.mode)
        .or_else(|| saved_cfg.mode.as_deref().and_then(AgentMode::from_name))
        .unwrap_or(AgentMode::Chat);
    let init_persona = cfg.persona.clone();

    let effects: EffectManager<()> = EffectManager::default();

    let mut state = AppState {
        http,
        requested_base_url: cfg.base_url,
        requested_model: cfg.model,
        ctx_size: cfg.ctx_size,
        runtime: cfg.runtime,
        autostart: cfg.autostart,
        server: server.clone(),
        is_managed: false,
        base_url: None,
        server_models: Vec::new(),
        local_ggufs: find_local_ggufs(&crate::backend::default_models_dir()),
        model: None,
        model_display: None,
        kb,
        workspace: workspace.clone(),
        undo,
        url_cache,
        approval_tx,
        rag_enabled: saved_cfg.rag_enabled.unwrap_or(true),
        mode: init_mode,
        persona: init_persona.clone(),
        messages: vec![ChatMessage::system(build_system_prompt_with_persona(
            init_mode,
            &workspace,
            init_persona.as_ref(),
        ))],
        session_id,
        session_title: String::new(),
        last_prompt_tokens: 0,
        last_completion_tokens: 0,
        busy: false,
        status_note: "connecting...".to_string(),
        cancel_tx,
        pending_prints: Vec::new(),
        in_code_block: false,
        stream_buf: String::new(),
        input: String::new(),
        cursor_pos: 0,
        history: Vec::new(),
        history_idx: None,
        popup_cursor: 0,
        overlay: Overlay::None,
        should_quit: false,
        tick: 0,
        effects,
        last_frame: Instant::now(),
        bg_tx,
    };

    if cfg.resume_picker {
        let sessions = state.build_session_summaries();
        if !sessions.is_empty() {
            state.overlay = Overlay::SessionPicker {
                sessions,
                filter: String::new(),
                cursor: 0,
            };
        }
    } else if cfg.resume_latest {
        let files = state.list_session_files();
        let ws = state.workspace.to_string_lossy();
        let cwd_match = files.iter().find(|p| {
            std::fs::read_to_string(p)
                .ok()
                .and_then(|raw| serde_json::from_str::<SavedSession>(&raw).ok())
                .is_some_and(|s| !s.cwd.is_empty() && s.cwd == ws.as_ref())
        });
        if let Some(latest) = cwd_match.or_else(|| files.first()) {
            state.load_session_file(latest);
        }
    }

    // Show startup neofetch card immediately on launch
    let initial_model = state
        .requested_model
        .as_deref()
        .map(pretty_model_name)
        .or_else(|| {
            pick_default_gguf(&state.local_ggufs, None, state.ctx_size)
                .and_then(|p| p.file_name().and_then(|s| s.to_str()).map(pretty_model_name))
        })
        .unwrap_or_else(|| "auto-detecting...".into());
    let rebar_tag = match detect_rebar() {
        Some((true, _)) => " · ReBAR on",
        Some((false, _)) => " · ReBAR off",
        None => "",
    };
    let hw = match (detect_free_vram_gb(), detect_vram_gb(), detect_free_ram_gb()) {
        (Some(free_v), Some(tot_v), Some(free_r)) => {
            format!("{free_v:.1}/{tot_v:.1} GiB VRAM · {free_r:.1} GiB RAM{rebar_tag}")
        }
        (Some(free_v), Some(tot_v), None) => format!("{free_v:.1}/{tot_v:.1} GiB VRAM{rebar_tag}"),
        (_, _, Some(free_r)) => format!("CPU · {free_r:.1} GiB RAM free"),
        _ => "CPU / RAM".into(),
    };
    let cwd_name = std::env::current_dir()
        .ok()
        .and_then(|p| p.file_name().map(|s| s.to_string_lossy().into_owned()))
        .unwrap_or_else(|| ".".into());
    let cwd = match &state.persona {
        Some(p) => format!("{cwd_name}  (persona: {})", p.name),
        None => cwd_name,
    };
    let backend_lbl = if let Some(u) = &state.requested_base_url {
        format!("external ({u})")
    } else {
        match state.runtime {
            PreferredRuntime::Vllm => "vllm -> llama-server".into(),
            PreferredRuntime::LlamaServer => "llama-server".into(),
            PreferredRuntime::Auto => "auto (vllm / llama-server)".into(),
        }
    };
    state.push_log(LogEntry::Neofetch {
        model: initial_model,
        backend: backend_lbl,
        context: format!("{} tokens (auto)", state.ctx_size),
        hardware: hw,
        cwd,
    });

    if !crate::backend::config_path().exists() {
        state.push_log(LogEntry::Info("✦ Monarch — First Run".into()));
        if state.local_ggufs.is_empty() {
            state.push_log(LogEntry::Dim(
                "  • Run /scan to find .gguf models, or start vLLM / Ollama / LM Studio.".into(),
            ));
        } else {
            state.push_log(LogEntry::Dim(format!(
                "  • {} local .gguf model(s) ready.",
                state.local_ggufs.len()
            )));
        }
        state.push_log(LogEntry::Dim(
            "  • Ctrl+K cmds · Ctrl+O models · Ctrl+R sessions · Shift+Tab modes · /persona".into(),
        ));
        state.push_log(LogEntry::Dim(
            "  • /kb add <path> indexes local docs for RAG.".into(),
        ));
        save_config(None, Some(true));
    }

    state.start_connect(None);

    enable_raw_mode().map_err(|e| e.to_string())?;
    let mut current_h = 4u16;
    let term_h = crossterm::terminal::size().map(|(_, h)| h).unwrap_or(24);
    let _ = crossterm::execute!(
        io::stdout(),
        crossterm::cursor::MoveTo(0, term_h.saturating_sub(current_h))
    );
    let mut terminal = Terminal::with_options(
        CrosstermBackend::new(io::stdout()),
        TerminalOptions {
            viewport: Viewport::Inline(current_h),
        },
    )
    .map_err(|e| e.to_string())?;

    let res = event_loop(
        &mut terminal,
        &mut state,
        &mut bg_rx,
        &mut approval_rx,
        &mut current_h,
    )
    .await;

    disable_raw_mode().ok();
    terminal.show_cursor().ok();
    println!();
    server.lock().await.stop();
    res
}

fn entries_to_lines(entries: Vec<LogEntry>, in_code: &mut bool) -> Vec<Line<'static>> {
    let mut lines: Vec<Line<'static>> = Vec::new();
    for entry in entries {
        match entry {
            LogEntry::Plain(s) => push_md_line(&mut lines, &s, in_code),
            LogEntry::Markdown(md) => {
                *in_code = false;
                lines.extend(render_markdown(&md));
            }
            LogEntry::Dim(s) => lines.push(Line::from(Span::styled(s, Style::default().fg(Color::DarkGray)))),
            LogEntry::Info(s) => lines.push(Line::from(Span::styled(s, Style::default().fg(Color::LightCyan)))),
            LogEntry::Warn(s) => lines.push(Line::from(Span::styled(s, Style::default().fg(Color::Yellow)))),
            LogEntry::Err(s) => lines.push(Line::from(Span::styled(s, Style::default().fg(Color::LightRed)))),
            LogEntry::User(s) => {
                *in_code = false;
                lines.push(Line::from(vec![
                    Span::styled("┃ ", Style::default().fg(Color::LightCyan).add_modifier(Modifier::BOLD)),
                    Span::styled(s, Style::default().add_modifier(Modifier::BOLD)),
                ]));
            }
            LogEntry::AssistantHeader => {
                *in_code = false;
                lines.push(Line::from(vec![
                    Span::styled("✦ ", Style::default().fg(Color::LightCyan).add_modifier(Modifier::BOLD)),
                    Span::styled("Monarch", Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD)),
                ]));
            }
            LogEntry::Neofetch {
                model,
                backend,
                context,
                hardware,
                cwd,
            } => {
                *in_code = false;
                let logo = [
                    "                     ",
                    "     _   ,_,   _     ",
                    "    / `'=) (='` \\    ",
                    "   /.-.-.\\ /.-.-.\\   ",
                    "   `      \"      `   ",
                    "                     ",
                    "                     ",
                ];
                let info = [
                    vec![
                        Span::styled("✦ Monarch ", Style::default().fg(Color::LightCyan).add_modifier(Modifier::BOLD)),
                        Span::styled(format!("v{}", env!("CARGO_PKG_VERSION")), Style::default().fg(Color::DarkGray)),
                    ],
                    vec![Span::styled("──────────────────────────────────", Style::default().fg(Color::DarkGray))],
                    vec![
                        Span::styled("Model     ", Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD)),
                        Span::styled(model, Style::default().fg(Color::LightGreen)),
                    ],
                    vec![
                        Span::styled("Backend   ", Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD)),
                        Span::styled(backend, Style::default().fg(Color::Magenta)),
                    ],
                    vec![
                        Span::styled("Context   ", Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD)),
                        Span::styled(context, Style::default().fg(Color::LightCyan)),
                    ],
                    vec![
                        Span::styled("Hardware  ", Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD)),
                        Span::raw(hardware),
                    ],
                    vec![
                        Span::styled("CWD       ", Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD)),
                        Span::styled(cwd, Style::default().fg(Color::DarkGray)),
                    ],
                ];
                lines.push(Line::from(""));
                for (l, r) in logo.into_iter().zip(info.into_iter()) {
                    let mut spans = vec![Span::styled(l, Style::default().fg(Color::LightCyan))];
                    spans.extend(r);
                    lines.push(Line::from(spans));
                }
                lines.push(Line::from(""));
            }
        }
    }
    lines
}

fn desired_inline_height(state: &AppState, term_h: u16) -> u16 {
    let max_h = term_h.saturating_sub(2).max(4);
    let input_lines = state.input.split('\n').count().clamp(1, 5) as u16;
    let dock_h = 3 + input_lines;
    let h = match &state.overlay {
        Overlay::ModelPicker { .. }
        | Overlay::CommandPalette { .. }
        | Overlay::SessionPicker { .. }
        | Overlay::PersonaPicker { .. }
        | Overlay::EnvEditor { .. } => 16,
        Overlay::Approval { .. } => 9,
        Overlay::None => {
            if state.input.starts_with('/') && !state.input.contains(' ') {
                let n = filter_slash_commands(&state.input).len().min(8) as u16;
                if n > 0 { dock_h + n + 2 } else { dock_h }
            } else if !state.stream_buf.is_empty() {
                let sl = state.stream_buf.lines().count().clamp(1, 10) as u16;
                dock_h + sl + 1
            } else {
                dock_h
            }
        }
    };
    h.min(max_h)
}

async fn event_loop(
    terminal: &mut Terminal<CrosstermBackend<io::Stdout>>,
    state: &mut AppState,
    bg_rx: &mut mpsc::UnboundedReceiver<BgEvent>,
    approval_rx: &mut mpsc::UnboundedReceiver<ApprovalRequest>,
    current_h: &mut u16,
) -> Result<i32, String> {
    while !state.should_quit {
        state.tick = state.tick.wrapping_add(1);
        while let Ok(ev) = bg_rx.try_recv() {
            handle_bg_event(state, ev);
        }
        if matches!(state.overlay, Overlay::None)
            && let Ok(req) = approval_rx.try_recv()
        {
            state.overlay = Overlay::Approval {
                tool_name: req.tool_name,
                summary: req.summary,
                is_dangerous: req.is_dangerous,
                responder: Some(req.responder),
            };
        }

        if !state.pending_prints.is_empty() {
            let drained = std::mem::take(&mut state.pending_prints);
            let lines = entries_to_lines(drained, &mut state.in_code_block);
            if !lines.is_empty() {
                let width = terminal.size().map(|s| s.width).unwrap_or(80).max(1) as usize;
                let h = lines
                    .iter()
                    .map(|l| l.width().max(1).div_ceil(width) as u16)
                    .sum::<u16>()
                    .max(1);
                let _ = terminal.insert_before(h, |buf| {
                    Paragraph::new(lines)
                        .wrap(Wrap { trim: false })
                        .render(buf.area, buf);
                });
            }
        }

        let term_h = terminal.size().map(|s| s.height).unwrap_or(24);
        let want_h = desired_inline_height(state, term_h);
        if want_h != *current_h {
            let _ = terminal.clear();
            let _ = crossterm::execute!(
                io::stdout(),
                crossterm::cursor::MoveTo(0, term_h.saturating_sub(want_h))
            );
            *terminal = Terminal::with_options(
                CrosstermBackend::new(io::stdout()),
                TerminalOptions {
                    viewport: Viewport::Inline(want_h),
                },
            )
            .map_err(|e| e.to_string())?;
            *current_h = want_h;
        }

        let elapsed = state.last_frame.elapsed();
        state.last_frame = Instant::now();
        terminal
            .draw(|f| {
                let area = f.area();
                draw_ui(f, state);
                state.effects.process_effects(elapsed.into(), f.buffer_mut(), area);
            })
            .map_err(|e| e.to_string())?;

        if event::poll(Duration::from_millis(30)).map_err(|e| e.to_string())?
            && let Event::Key(key) = event::read().map_err(|e| e.to_string())?
        {
            handle_key(state, key);
        }
    }
    Ok(0)
}

fn handle_bg_event(state: &mut AppState, ev: BgEvent) {
    match ev {
        BgEvent::Connected {
            base_url,
            models,
            managed,
            gguf_name,
            ..
        } => {
            state.base_url = Some(base_url.clone());
            state.server_models = models.clone();
            state.is_managed = managed;
            state.status_note.clear();
            let chosen = if managed {
                models.into_iter().next()
            } else {
                state.requested_model.clone().or_else(|| models.into_iter().next())
            };
            let Some(m) = chosen else {
                state.model = None;
                state.model_display = None;
                state.push_log(LogEntry::Warn(format!("! Server at {base_url} has no model loaded.")));
                return;
            };
            let disp = gguf_name.clone().unwrap_or_else(|| m.clone());
            let clean_disp = pretty_model_name(&disp);
            if managed && let Some(g) = gguf_name {
                save_config(Some(&g), None);
            }
            state.model = Some(m);
            state.model_display = Some(disp);
            let b_label = if managed { "llama-server · Vulkan" } else { &base_url };
            state.push_log(LogEntry::Info(format!("✓ Ready · {clean_disp} ({b_label})")));
        }
        BgEvent::ConnectErr(e) => {
            state.status_note.clear();
            state.model = None;
            state.push_log(LogEntry::Warn(format!("! {e}")));
        }
        BgEvent::TurnToken(t) => {
            if state.busy && state.status_note != "cancelling..." {
                state.status_note = "streaming...".to_string();
            }
            state.stream_buf.push_str(&t);
        }
        BgEvent::TurnTool { name, label } => {
            state.stream_buf.clear();
            let (icon, tag, note) = match name.as_str() {
                "web_search" => ("~", "search", "searching web..."),
                "fetch_webpage" => ("+", "fetch", "reading page..."),
                "search_knowledge" => ("?", "kb", "searching KB..."),
                "read_file" => (">", "read", "reading file..."),
                "edit_file" => ("*", "edit", "editing file..."),
                "write_file" => ("*", "write", "writing file..."),
                "list_dir" | "find_files" | "grep_search" => ("/", "scan", "searching files..."),
                "run_command" => ("$", "shell", "running command..."),
                other => ("#", other, "running tool..."),
            };
            if state.busy && state.status_note != "cancelling..." {
                state.status_note = note.to_string();
            }
            state.push_log(LogEntry::Dim(format!("  {icon} [{tag}] {label}")));
        }
        BgEvent::TurnUsage { prompt_tokens, completion_tokens } => {
            state.last_prompt_tokens = prompt_tokens;
            state.last_completion_tokens = completion_tokens;
        }
        BgEvent::TurnDone {
            answer,
            cancelled,
            messages,
        } => {
            state.busy = false;
            state.status_note.clear();
            state.stream_buf.clear();
            state.messages = messages;
            state.push_log(LogEntry::Plain(String::new()));
            if cancelled {
                state.push_log(LogEntry::Warn("* Cancelled.".into()));
            } else {
                state.push_log(LogEntry::AssistantHeader);
            }
            if !answer.is_empty() && answer != "[cancelled]" {
                state.push_log(LogEntry::Markdown(answer));
            }
            let sid = state.session_id.clone();
            state.save_session(&sid, true);
            if !cancelled
                && state.ctx_size > 0
                && state.messages.len() > 6
                && state.current_context_tokens() * 100 / state.ctx_size >= 78
            {
                state.push_log(LogEntry::Dim(
                    "  * [compact] context >= 78%, auto-compacting older turns...".into(),
                ));
                state.trigger_compaction();
            }
        }
        BgEvent::TurnErr(e) => {
            state.busy = false;
            state.status_note.clear();
            state.stream_buf.clear();
            state.push_log(LogEntry::Err(format!("! Error: {e}")));
        }
        BgEvent::CompactDone { messages, summary_count } => {
            state.busy = false;
            state.status_note.clear();
            state.messages = messages;
            state.last_prompt_tokens = 0;
            state.last_completion_tokens = 0;
            state.push_log(LogEntry::Info(format!(
                "* Compacted {summary_count} older messages into summary."
            )));
        }
        BgEvent::CompactErr(e) => {
            state.busy = false;
            state.status_note.clear();
            state.push_log(LogEntry::Err(format!("! Compact failed: {e}")));
        }
        BgEvent::WebDone(raw) => {
            if let Ok(items) = serde_json::from_str::<serde_json::Value>(&raw) {
                if let Some(err) = items.get("error").and_then(|v| v.as_str()) {
                    state.push_log(LogEntry::Err(format!("! {err}")));
                } else if let Some(arr) = items.as_array() {
                    for (i, item) in arr.iter().enumerate() {
                        let title = item.get("title").and_then(|v| v.as_str()).unwrap_or("");
                        let url = item.get("url").and_then(|v| v.as_str()).unwrap_or("");
                        let snip = item.get("snippet").and_then(|v| v.as_str()).unwrap_or("");
                        state.push_log(LogEntry::Plain(format!("{}. {title}", i + 1)));
                        state.push_log(LogEntry::Info(format!("   {url}")));
                        if !snip.is_empty() {
                            state.push_log(LogEntry::Dim(format!("   {snip}")));
                        }
                    }
                }
            } else {
                state.push_log(LogEntry::Plain(raw));
            }
        }
        BgEvent::ScanDone(found) => {
            state.busy = false;
            state.status_note.clear();
            state.local_ggufs = found.clone();
            if found.is_empty() {
                state.push_log(LogEntry::Warn("! No .gguf models found.".into()));
                return;
            }
            state.push_log(LogEntry::Info(format!(
                "✓ Found {} .gguf model(s) on disk (added to /model):",
                found.len()
            )));
            for (i, p) in found.iter().enumerate() {
                let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
                let dir = p.parent().and_then(|d| d.to_str()).unwrap_or("");
                let sz = format_size_gb(p);
                let q = parse_quant(name);
                let meta = [q.as_str(), sz.as_str(), dir]
                    .into_iter()
                    .filter(|s| !s.is_empty())
                    .collect::<Vec<_>>()
                    .join(" · ");
                state.push_log(LogEntry::Plain(format!("  {}. {name}  ({meta})", i + 1)));
            }
            state.push_log(LogEntry::Dim(
                "Use /model (Ctrl+O) or /model <name|#> to load any of them.".into(),
            ));
        }
        BgEvent::SessionTitleDone(title) => {
            state.busy = false;
            state.status_note.clear();
            state.session_title = title.clone();
            let sid = state.session_id.clone();
            state.save_session(&sid, true);
            state.push_log(LogEntry::Info(format!(
                "✓ Session title updated: \"{title}\""
            )));
        }
        BgEvent::SessionTitleErr(e) => {
            state.busy = false;
            state.status_note.clear();
            state.push_log(LogEntry::Err(format!("! Session title failed: {e}")));
        }
    }
}

fn build_env_entries() -> Vec<(String, String, bool)> {
    let saved = load_env_overrides();
    let mut keys: Vec<String> = KNOWN_ENV_KEYS.iter().map(|s| (*s).to_string()).collect();
    for k in saved.keys() {
        if !keys.iter().any(|existing| existing == k) {
            keys.push(k.clone());
        }
    }
    keys.into_iter()
        .map(|k| {
            let is_saved = saved.contains_key(&k);
            let val = saved
                .get(&k)
                .cloned()
                .or_else(|| std::env::var(&k).ok())
                .unwrap_or_default();
            (k, val, is_saved)
        })
        .collect()
}

fn set_env_override(key: &str, val: &str) -> Result<(), String> {
    let mut map = load_env_overrides();
    map.insert(key.to_string(), val.to_string());
    save_env_overrides(&map)?;
    unsafe { std::env::set_var(key, val) };
    Ok(())
}

fn remove_env_override(key: &str) -> Result<(), String> {
    let mut map = load_env_overrides();
    map.remove(key);
    save_env_overrides(&map)?;
    unsafe { std::env::remove_var(key) };
    Ok(())
}

fn move_list_cursor(cursor: &mut usize, len: usize, code: KeyCode) -> bool {
    if len == 0 {
        *cursor = 0;
        return matches!(
            code,
            KeyCode::Up | KeyCode::Down | KeyCode::PageUp | KeyCode::PageDown | KeyCode::Home | KeyCode::End
        );
    }
    match code {
        KeyCode::Up => {
            *cursor = if *cursor == 0 { len - 1 } else { *cursor - 1 };
            true
        }
        KeyCode::Down => {
            *cursor = (*cursor + 1) % len;
            true
        }
        KeyCode::PageUp => {
            *cursor = cursor.saturating_sub(8);
            true
        }
        KeyCode::PageDown => {
            *cursor = (*cursor + 8).min(len - 1);
            true
        }
        KeyCode::Home => {
            *cursor = 0;
            true
        }
        KeyCode::End => {
            *cursor = len - 1;
            true
        }
        _ => false,
    }
}

fn word_left(s: &str, pos: usize) -> usize {
    let prefix = s[..pos].trim_end_matches(char::is_whitespace);
    prefix
        .char_indices()
        .rfind(|&(_, c)| c.is_whitespace())
        .map(|(i, c)| i + c.len_utf8())
        .unwrap_or(0)
}

fn word_right(s: &str, pos: usize) -> usize {
    let rest = &s[pos..];
    let ws = rest
        .find(|c: char| !c.is_whitespace())
        .unwrap_or(rest.len());
    let after_ws = &rest[ws..];
    let word = after_ws
        .find(char::is_whitespace)
        .unwrap_or(after_ws.len());
    pos + ws + word
}

fn handle_key(state: &mut AppState, key: KeyEvent) {
    if key.modifiers.contains(KeyModifiers::CONTROL) && key.code == KeyCode::Char('d') {
        state.should_quit = true;
        return;
    }
    if key.code == KeyCode::BackTab && matches!(state.overlay, Overlay::None) {
        state.mode = state.mode.next();
        save_mode(state.mode.name());
        return;
    }

    match &mut state.overlay {
        Overlay::ModelPicker {
            choices,
            filter,
            cursor,
        } => {
            let filtered = filter_model_choices(choices, filter);
            if move_list_cursor(cursor, filtered.len(), key.code) {
                return;
            }
            match key.code {
                KeyCode::Esc => state.overlay = Overlay::None,
                KeyCode::Char('c') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                    state.overlay = Overlay::None
                }
                KeyCode::Backspace => {
                    filter.pop();
                    *cursor = 0;
                }
                KeyCode::Enter => {
                    let picked = filtered.get(*cursor).cloned();
                    state.overlay = Overlay::None;
                    if let Some(c) = picked {
                        state.apply_model_choice(c);
                    }
                }
                KeyCode::Char(c)
                    if !key
                        .modifiers
                        .intersects(KeyModifiers::CONTROL | KeyModifiers::ALT) => {
                    filter.push(c);
                    *cursor = 0;
                }
                _ => {}
            }
            return;
        }
        Overlay::CommandPalette { filter, cursor } => {
            let filtered = filter_palette_commands(filter);
            if move_list_cursor(cursor, filtered.len(), key.code) {
                return;
            }
            match key.code {
                KeyCode::Esc => state.overlay = Overlay::None,
                KeyCode::Char('c') | KeyCode::Char('k')
                    if key.modifiers.contains(KeyModifiers::CONTROL) =>
                {
                    state.overlay = Overlay::None
                }
                KeyCode::Backspace => {
                    filter.pop();
                    *cursor = 0;
                }
                KeyCode::Enter => {
                    let picked = filtered.get(*cursor).copied();
                    state.overlay = Overlay::None;
                    if let Some(spec) = picked {
                        if spec.takes_arg {
                            state.input = format!("{} ", spec.name);
                            state.cursor_pos = state.input.len();
                        } else {
                            state.handle_slash(spec.name);
                        }
                    }
                }
                KeyCode::Char(c)
                    if !key
                        .modifiers
                        .intersects(KeyModifiers::CONTROL | KeyModifiers::ALT) => {
                    filter.push(c);
                    *cursor = 0;
                }
                _ => {}
            }
            return;
        }
        Overlay::SessionPicker {
            sessions,
            filter,
            cursor,
        } => {
            let q = filter.trim().to_lowercase();
            let filtered: Vec<SessionSummary> = sessions
                .iter()
                .filter(|s| {
                    q.is_empty()
                        || s.title.to_lowercase().contains(&q)
                        || s.cwd_name.to_lowercase().contains(&q)
                        || s.model.to_lowercase().contains(&q)
                        || s.id.to_lowercase().contains(&q)
                })
                .cloned()
                .collect();
            if move_list_cursor(cursor, filtered.len(), key.code) {
                return;
            }
            match key.code {
                KeyCode::Esc => state.overlay = Overlay::None,
                KeyCode::Char('c') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                    state.overlay = Overlay::None
                }
                KeyCode::Delete | KeyCode::Char('x')
                    if key.code == KeyCode::Delete
                        || key.modifiers.contains(KeyModifiers::CONTROL) =>
                {
                    if let Some(target) = filtered.get(*cursor) {
                        let _ = std::fs::remove_file(&target.path);
                        if target.is_current {
                            state.session_title.clear();
                        }
                        let p = target.path.clone();
                        sessions.retain(|s| s.path != p);
                        let rem_filtered = filtered.len().saturating_sub(1);
                        if rem_filtered == 0 {
                            *cursor = 0;
                        } else if *cursor >= rem_filtered {
                            *cursor = rem_filtered - 1;
                        }
                        if sessions.is_empty() {
                            state.overlay = Overlay::None;
                        }
                    }
                }
                KeyCode::Backspace => {
                    filter.pop();
                    *cursor = 0;
                }
                KeyCode::Enter => {
                    let picked = filtered.get(*cursor).cloned();
                    state.overlay = Overlay::None;
                    if let Some(s) = picked {
                        state.load_session_file(&s.path);
                    }
                }
                KeyCode::Char(c)
                    if !key
                        .modifiers
                        .intersects(KeyModifiers::CONTROL | KeyModifiers::ALT) => {
                    filter.push(c);
                    *cursor = 0;
                }
                _ => {}
            }
            return;
        }
        Overlay::PersonaPicker {
            personas,
            filter,
            cursor,
        } => {
            let q = filter.trim().to_lowercase();
            let filtered: Vec<Persona> = personas
                .iter()
                .filter(|p| {
                    q.is_empty()
                        || p.name.to_lowercase().contains(&q)
                        || p.description.to_lowercase().contains(&q)
                        || p.mode.name().to_lowercase().contains(&q)
                })
                .cloned()
                .collect();
            if move_list_cursor(cursor, filtered.len(), key.code) {
                return;
            }
            match key.code {
                KeyCode::Esc => state.overlay = Overlay::None,
                KeyCode::Char('c') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                    state.overlay = Overlay::None
                }
                KeyCode::Backspace => {
                    filter.pop();
                    *cursor = 0;
                }
                KeyCode::Enter => {
                    let picked = filtered.get(*cursor).cloned();
                    state.overlay = Overlay::None;
                    if let Some(p) = picked {
                        state.apply_persona(p);
                    }
                }
                KeyCode::Char(c)
                    if !key
                        .modifiers
                        .intersects(KeyModifiers::CONTROL | KeyModifiers::ALT) => {
                    filter.push(c);
                    *cursor = 0;
                }
                _ => {}
            }
            return;
        }
        Overlay::EnvEditor {
            entries,
            cursor,
            editing,
        } => {
            if let Some((target_key, buf)) = editing {
                match key.code {
                    KeyCode::Esc => *editing = None,
                    KeyCode::Backspace => {
                        buf.pop();
                    }
                    KeyCode::Enter => {
                        let res = if target_key.is_empty() {
                            if let Some((k, v)) = buf.split_once('=') {
                                let k = k.trim();
                                let v = v.trim();
                                if k.is_empty() {
                                    Err("Env key cannot be empty.".to_string())
                                } else {
                                    set_env_override(k, v)
                                }
                            } else {
                                Err("Use KEY=VALUE format.".to_string())
                            }
                        } else {
                            set_env_override(target_key, buf.trim())
                        };
                        match res {
                            Ok(()) => {
                                *editing = None;
                                *entries = build_env_entries();
                                if *cursor >= entries.len() && !entries.is_empty() {
                                    *cursor = entries.len() - 1;
                                }
                            }
                            Err(e) => {
                                *editing = None;
                                state.push_log(LogEntry::Err(format!("! {e}")));
                            }
                        }
                    }
                    KeyCode::Char(c)
                        if !key
                            .modifiers
                            .intersects(KeyModifiers::CONTROL | KeyModifiers::ALT) =>
                    {
                        buf.push(c);
                    }
                    _ => {}
                }
                return;
            }
            if move_list_cursor(cursor, entries.len(), key.code) {
                return;
            }
            match key.code {
                KeyCode::Esc => state.overlay = Overlay::None,
                KeyCode::Char('c') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                    state.overlay = Overlay::None
                }
                KeyCode::Enter | KeyCode::Char('e') => {
                    if let Some((k, v, _)) = entries.get(*cursor) {
                        *editing = Some((k.clone(), v.clone()));
                    }
                }
                KeyCode::Char('a') | KeyCode::Char('+') => {
                    *editing = Some((String::new(), String::new()));
                }
                KeyCode::Delete | KeyCode::Char('x')
                    if key.code == KeyCode::Delete
                        || key.modifiers.contains(KeyModifiers::CONTROL) =>
                {
                    if let Some((k, _, _)) = entries.get(*cursor).cloned() {
                        let _ = remove_env_override(&k);
                        *entries = build_env_entries();
                        if *cursor >= entries.len() && !entries.is_empty() {
                            *cursor = entries.len() - 1;
                        }
                    }
                }
                _ => {}
            }
            return;
        }
        Overlay::Approval { responder, .. } => {
            let decision = match key.code {
                KeyCode::Char('y') | KeyCode::Char('Y') | KeyCode::Enter => {
                    Some(ApprovalDecision::AllowOnce)
                }
                KeyCode::Char('a') | KeyCode::Char('A') => Some(ApprovalDecision::AllowSession),
                KeyCode::Char('n') | KeyCode::Char('N') | KeyCode::Esc => {
                    Some(ApprovalDecision::Deny)
                }
                KeyCode::Char('c') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                    Some(ApprovalDecision::Deny)
                }
                _ => None,
            };
            if let Some(dec) = decision {
                if let Some(tx) = responder.take() {
                    let _ = tx.send(dec);
                }
                state.overlay = Overlay::None;
            }
            return;
        }
        Overlay::None => {}
    }

    if key.modifiers.contains(KeyModifiers::CONTROL) {
        match key.code {
            KeyCode::Char('k') | KeyCode::Char('p') => {
                state.overlay = Overlay::CommandPalette {
                    filter: String::new(),
                    cursor: 0,
                };
                return;
            }
            KeyCode::Char('o') => {
                let choices = state.build_model_choices();
                let cur = choices.iter().position(|c| c.is_active).unwrap_or(0);
                state.overlay = Overlay::ModelPicker {
                    choices,
                    filter: String::new(),
                    cursor: cur,
                };
                return;
            }
            KeyCode::Char('r') => {
                let sessions = state.build_session_summaries();
                if sessions.is_empty() {
                    state.push_log(LogEntry::Dim("* No saved sessions yet.".into()));
                } else {
                    let cur = sessions.iter().position(|s| s.is_current).unwrap_or(0);
                    state.overlay = Overlay::SessionPicker {
                        sessions,
                        filter: String::new(),
                        cursor: cur,
                    };
                }
                return;
            }
            KeyCode::Char('y') => {
                state.handle_slash("/copy");
                return;
            }
            KeyCode::Char('u') => {
                if state.cursor_pos > 0 {
                    state.input.drain(..state.cursor_pos);
                    state.cursor_pos = 0;
                    state.popup_cursor = 0;
                }
                return;
            }
            KeyCode::Left => {
                state.cursor_pos = word_left(&state.input, state.cursor_pos);
                return;
            }
            KeyCode::Right => {
                state.cursor_pos = word_right(&state.input, state.cursor_pos);
                return;
            }
            KeyCode::Char('a') => {
                state.cursor_pos = 0;
                return;
            }
            KeyCode::Char('e') => {
                state.cursor_pos = state.input.len();
                return;
            }
            KeyCode::Char('w') => {
                if state.cursor_pos > 0 {
                    let next_pos = word_left(&state.input, state.cursor_pos);
                    state.input.drain(next_pos..state.cursor_pos);
                    state.cursor_pos = next_pos;
                    state.popup_cursor = 0;
                }
                return;
            }
            KeyCode::Char('c') => {
                if state.busy {
                    let _ = state.cancel_tx.send(true);
                    state.status_note = "cancelling...".to_string();
                } else if !state.input.is_empty() {
                    state.input.clear();
                    state.cursor_pos = 0;
                } else {
                    state.should_quit = true;
                }
                return;
            }
            _ => {}
        }
    }

    let show_popup = state.input.starts_with('/') && !state.input.contains(' ');
    let popup_cmds = if show_popup {
        filter_slash_commands(&state.input)
    } else {
        Vec::new()
    };

    match key.code {
        KeyCode::Tab => {
            if show_popup && !popup_cmds.is_empty() {
                let idx = state.popup_cursor.min(popup_cmds.len() - 1);
                let spec = popup_cmds[idx];
                state.input = if spec.takes_arg {
                    format!("{} ", spec.name)
                } else {
                    spec.name.to_string()
                };
                state.cursor_pos = state.input.len();
            }
        }
        KeyCode::Up => {
            if show_popup && !popup_cmds.is_empty() {
                state.popup_cursor = if state.popup_cursor == 0 {
                    popup_cmds.len() - 1
                } else {
                    state.popup_cursor - 1
                };
            } else if !state.history.is_empty() {
                let next = match state.history_idx {
                    None => state.history.len() - 1,
                    Some(i) => i.saturating_sub(1),
                };
                state.history_idx = Some(next);
                state.input = state.history[next].clone();
                state.cursor_pos = state.input.len();
            }
        }
        KeyCode::Down => {
            if show_popup && !popup_cmds.is_empty() {
                state.popup_cursor = (state.popup_cursor + 1) % popup_cmds.len();
            } else if let Some(i) = state.history_idx {
                if i + 1 < state.history.len() {
                    state.history_idx = Some(i + 1);
                    state.input = state.history[i + 1].clone();
                } else {
                    state.history_idx = None;
                    state.input.clear();
                }
                state.cursor_pos = state.input.len();
            }
        }
        KeyCode::Home => state.cursor_pos = 0,
        KeyCode::End => state.cursor_pos = state.input.len(),
        KeyCode::Delete => {
            if state.cursor_pos < state.input.len() {
                state.input.remove(state.cursor_pos);
                state.popup_cursor = 0;
            }
        }
        KeyCode::Left => {
            if state.cursor_pos > 0 {
                let mut prev = state.cursor_pos - 1;
                while prev > 0 && !state.input.is_char_boundary(prev) {
                    prev -= 1;
                }
                state.cursor_pos = prev;
            }
        }
        KeyCode::Right => {
            if state.cursor_pos < state.input.len() {
                let mut next = state.cursor_pos + 1;
                while next < state.input.len() && !state.input.is_char_boundary(next) {
                    next += 1;
                }
                state.cursor_pos = next;
            }
        }
        KeyCode::Backspace => {
            if state.cursor_pos > 0 && state.cursor_pos <= state.input.len() {
                let mut prev = state.cursor_pos - 1;
                while prev > 0 && !state.input.is_char_boundary(prev) {
                    prev -= 1;
                }
                state.input.remove(prev);
                state.cursor_pos = prev;
                state.popup_cursor = 0;
            }
        }
        KeyCode::Esc => {
            if state.busy {
                let _ = state.cancel_tx.send(true);
                state.status_note = "cancelling...".to_string();
            } else if !state.input.is_empty() {
                state.input.clear();
                state.cursor_pos = 0;
                state.popup_cursor = 0;
            }
        }
        KeyCode::Enter
            if key
                .modifiers
                .intersects(KeyModifiers::SHIFT | KeyModifiers::ALT) =>
        {
            state.input.insert(state.cursor_pos, '\n');
            state.cursor_pos += 1;
            state.popup_cursor = 0;
        }
        KeyCode::Enter => {
            if show_popup && !popup_cmds.is_empty() {
                let exact = COMMANDS.iter().any(|s| {
                    s.name == state.input.to_lowercase()
                        || s.aliases.contains(&state.input.to_lowercase().as_str())
                });
                if !exact {
                    let idx = state.popup_cursor.min(popup_cmds.len() - 1);
                    let spec = popup_cmds[idx];
                    if spec.takes_arg {
                        state.input = format!("{} ", spec.name);
                        state.cursor_pos = state.input.len();
                        return;
                    }
                    state.input = spec.name.to_string();
                }
            }
            state.submit_prompt();
        }
        KeyCode::Char(c)
            if !key
                .modifiers
                .intersects(KeyModifiers::CONTROL | KeyModifiers::ALT) =>
        {
            state.input.insert(state.cursor_pos, c);
            state.cursor_pos += c.len_utf8();
            state.popup_cursor = 0;
        }
        _ => {}
    }
}

fn filter_model_choices(choices: &[ModelChoice], q: &str) -> Vec<ModelChoice> {
    let q = q.trim().to_lowercase();
    if q.is_empty() {
        return choices.to_vec();
    }
    let sub: Vec<ModelChoice> = choices
        .iter()
        .filter(|c| c.label.to_lowercase().contains(&q) || c.quant.to_lowercase().contains(&q))
        .cloned()
        .collect();
    if !sub.is_empty() {
        return sub;
    }
    choices
        .iter()
        .filter(|c| fuzzy_subseq(&q, &c.label.to_lowercase()))
        .cloned()
        .collect()
}

fn filter_palette_commands(q: &str) -> Vec<&'static CommandSpec> {
    let q = q.trim().to_lowercase();
    if q.is_empty() {
        return COMMANDS.iter().collect();
    }
    let sub: Vec<&'static CommandSpec> = COMMANDS
        .iter()
        .filter(|s| {
            s.name.contains(&q)
                || s.summary.to_lowercase().contains(&q)
                || s.category.to_lowercase().contains(&q)
        })
        .collect();
    if !sub.is_empty() {
        return sub;
    }
    COMMANDS
        .iter()
        .filter(|s| fuzzy_subseq(&q, s.name.trim_start_matches('/')))
        .collect()
}

fn render_inline_md(text: &str, base: Style) -> Vec<Span<'static>> {
    let mut spans = Vec::new();
    let mut rest = text;
    while !rest.is_empty() {
        if let Some(code_start) = rest.find('`')
            && let Some(code_end) = rest[code_start + 1..].find('`')
        {
            if code_start > 0 {
                spans.extend(render_bold_spans(&rest[..code_start], base));
            }
            let code = &rest[code_start + 1..code_start + 1 + code_end];
            spans.push(Span::styled(
                code.to_string(),
                Style::default().fg(Color::Yellow),
            ));
            rest = &rest[code_start + 1 + code_end + 1..];
            continue;
        }
        spans.extend(render_bold_spans(rest, base));
        break;
    }
    spans
}

fn render_bold_spans(text: &str, base: Style) -> Vec<Span<'static>> {
    let mut spans = Vec::new();
    let mut rest = text;
    while let Some(b_start) = rest.find("**") {
        if let Some(b_end) = rest[b_start + 2..].find("**") {
            if b_start > 0 {
                spans.push(Span::styled(rest[..b_start].to_string(), base));
            }
            spans.push(Span::styled(
                rest[b_start + 2..b_start + 2 + b_end].to_string(),
                base.add_modifier(Modifier::BOLD),
            ));
            rest = &rest[b_start + 2 + b_end + 2..];
            continue;
        }
        break;
    }
    if !rest.is_empty() {
        spans.push(Span::styled(rest.to_string(), base));
    }
    spans
}

fn push_md_line<'a>(out: &mut Vec<Line<'a>>, raw: &str, in_code: &mut bool) {
    let trimmed = raw.trim_start();
    if trimmed.starts_with("```") {
        *in_code = !*in_code;
        let lang = trimmed.trim_start_matches('`').trim();
        let label = if *in_code && !lang.is_empty() {
            format!("─── {lang} ")
        } else {
            "───".to_string()
        };
        out.push(Line::from(Span::styled(
            label,
            Style::default().fg(Color::DarkGray),
        )));
        return;
    }
    if *in_code {
        out.push(Line::from(vec![
            Span::styled("│ ", Style::default().fg(Color::DarkGray)),
            Span::styled(raw.to_string(), Style::default().fg(Color::Yellow)),
        ]));
        return;
    }
    if trimmed.starts_with("### ") || trimmed.starts_with("## ") || trimmed.starts_with("# ") {
        let heading = trimmed.trim_start_matches('#').trim();
        out.push(Line::from(Span::styled(
            heading.to_string(),
            Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD),
        )));
        return;
    }
    if let Some(item) = trimmed.strip_prefix("- ").or_else(|| trimmed.strip_prefix("* ")) {
        let indent = " ".repeat(raw.len().saturating_sub(trimmed.len()));
        let mut spans = vec![Span::styled(
            format!("{indent}• "),
            Style::default().fg(Color::Cyan),
        )];
        spans.extend(render_inline_md(item, Style::default()));
        out.push(Line::from(spans));
        return;
    }
    out.push(Line::from(render_inline_md(raw, Style::default())));
}

fn draw_ui(f: &mut ratatui::Frame, state: &AppState) {
    let area = f.area();
    let input_lines = state.input.split('\n').count().clamp(1, 5) as u16;
    let dock_h = 3 + input_lines;
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Min(0),       // optional inline panel (stream / popup / overlay)
            Constraint::Length(dock_h), // top rule + input + bottom rule + status bar
        ])
        .split(area);

    let panel_area = chunks[0];
    let bottom_chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(1),           // top rule
            Constraint::Length(input_lines), // input
            Constraint::Length(1),           // bottom rule
            Constraint::Length(1),           // status
        ])
        .split(chunks[1]);

    // Inline panel: overlay OR slash popup OR live streaming preview
    if panel_area.height > 0 {
        match &state.overlay {
            Overlay::ModelPicker {
                choices,
                filter,
                cursor,
            } => {
                let filtered = filter_model_choices(choices, filter);
                let mut items: Vec<ListItem> = Vec::new();
                items.push(ListItem::new(Line::from(vec![
                    Span::styled("filter: ", Style::default().fg(Color::Cyan)),
                    Span::raw(if filter.is_empty() {
                        "(type to filter)"
                    } else {
                        filter.as_str()
                    }),
                ])));
                items.push(ListItem::new(Line::from("")));
                let max_rows = panel_area.height.saturating_sub(4) as usize;
                let win_start = if *cursor >= max_rows && max_rows > 0 {
                    *cursor + 1 - max_rows
                } else {
                    0
                };
                for (i, c) in filtered.iter().enumerate().skip(win_start).take(max_rows.max(1)) {
                    let arrow = if i == *cursor { "› " } else { "  " };
                    let active = if c.is_active { "● " } else { "  " };
                    let meta = [c.quant.as_str(), c.size_str.as_str(), c.source]
                        .into_iter()
                        .filter(|s| !s.is_empty())
                        .collect::<Vec<_>>()
                        .join(", ");
                    let mut spans = vec![
                        Span::styled(arrow, Style::default().fg(Color::Cyan)),
                        Span::styled(active, Style::default().fg(Color::Green)),
                        Span::styled(
                            format!("{}. {}", i + 1, c.label),
                            if i == *cursor {
                                Style::default().add_modifier(Modifier::BOLD)
                            } else {
                                Style::default()
                            },
                        ),
                        Span::styled(format!("  ({meta})"), Style::default().fg(Color::DarkGray)),
                    ];
                    if c.is_recommended {
                        spans.push(Span::styled("  ★ best", Style::default().fg(Color::Cyan)));
                    }
                    items.push(ListItem::new(Line::from(spans)));
                }
                let pos = if filtered.is_empty() {
                    String::new()
                } else {
                    format!(" [{}/{}]", (*cursor).min(filtered.len() - 1) + 1, filtered.len())
                };
                f.render_widget(
                    List::new(items)
                        .block(
                            Block::default()
                                .title(format!(" Select Model{pos} (↑/↓ · PgUp/PgDn · Enter · Esc) "))
                                .borders(Borders::ALL)
                                .border_type(BorderType::Rounded)
                                .border_style(Style::default().fg(Color::Cyan)),
                        )
                        .style(Style::default().bg(Color::Reset)),
                    panel_area,
                );
            }
            Overlay::CommandPalette { filter, cursor } => {
                let filtered = filter_palette_commands(filter);
                let mut items: Vec<ListItem> = Vec::new();
                items.push(ListItem::new(Line::from(vec![
                    Span::styled("search: ", Style::default().fg(Color::Cyan)),
                    Span::raw(if filter.is_empty() {
                        "(type to filter)"
                    } else {
                        filter.as_str()
                    }),
                ])));
                items.push(ListItem::new(Line::from("")));
                let max_rows = panel_area.height.saturating_sub(4) as usize;
                let win_start = if *cursor >= max_rows && max_rows > 0 {
                    *cursor + 1 - max_rows
                } else {
                    0
                };
                for (i, s) in filtered.iter().enumerate().skip(win_start).take(max_rows.max(1)) {
                    let arrow = if i == *cursor { "› " } else { "  " };
                    items.push(ListItem::new(Line::from(vec![
                        Span::styled(format!("{arrow}{:<22}", s.usage), Style::default().fg(Color::Green)),
                        Span::styled(s.summary, Style::default().fg(Color::DarkGray)),
                    ])));
                }
                let pos = if filtered.is_empty() {
                    String::new()
                } else {
                    format!(" [{}/{}]", (*cursor).min(filtered.len() - 1) + 1, filtered.len())
                };
                f.render_widget(
                    List::new(items)
                        .block(
                            Block::default()
                                .title(format!(" Commands{pos} (↑/↓ · PgUp/PgDn · Enter · Esc) "))
                                .borders(Borders::ALL)
                                .border_type(BorderType::Rounded)
                                .border_style(Style::default().fg(Color::Cyan)),
                        )
                        .style(Style::default().bg(Color::Reset)),
                    panel_area,
                );
            }
            Overlay::SessionPicker {
                sessions,
                filter,
                cursor,
            } => {
                let q = filter.trim().to_lowercase();
                let filtered: Vec<&SessionSummary> = sessions
                    .iter()
                    .filter(|s| {
                        q.is_empty()
                            || s.title.to_lowercase().contains(&q)
                            || s.cwd_name.to_lowercase().contains(&q)
                            || s.model.to_lowercase().contains(&q)
                            || s.id.to_lowercase().contains(&q)
                    })
                    .collect();
                let mut items: Vec<ListItem> = Vec::new();
                items.push(ListItem::new(Line::from(vec![
                    Span::styled("filter: ", Style::default().fg(Color::Cyan)),
                    Span::raw(if filter.is_empty() {
                        "(type to filter by title, folder, or model)"
                    } else {
                        filter.as_str()
                    }),
                ])));
                items.push(ListItem::new(Line::from("")));
                let max_rows = panel_area.height.saturating_sub(4) as usize;
                let win_start = if *cursor >= max_rows && max_rows > 0 {
                    *cursor + 1 - max_rows
                } else {
                    0
                };
                for (i, s) in filtered.iter().enumerate().skip(win_start).take(max_rows.max(1)) {
                    let arrow = if i == *cursor { "› " } else { "  " };
                    let active = if s.is_current { "● " } else { "  " };
                    let meta = [
                        format!("{} msgs", s.msg_count),
                        s.cwd_name.clone(),
                        s.updated_short.clone(),
                    ]
                    .into_iter()
                    .filter(|p| !p.is_empty())
                    .collect::<Vec<_>>()
                    .join(" · ");
                    items.push(ListItem::new(Line::from(vec![
                        Span::styled(arrow, Style::default().fg(Color::Cyan)),
                        Span::styled(active, Style::default().fg(Color::Green)),
                        Span::styled(
                            format!("{}. {}", i + 1, s.title),
                            if i == *cursor {
                                Style::default().add_modifier(Modifier::BOLD)
                            } else {
                                Style::default()
                            },
                        ),
                        Span::styled(format!("  ({meta})"), Style::default().fg(Color::DarkGray)),
                    ])));
                }
                let pos = if filtered.is_empty() {
                    String::new()
                } else {
                    format!(" [{}/{}]", (*cursor).min(filtered.len() - 1) + 1, filtered.len())
                };
                f.render_widget(
                    List::new(items)
                        .block(
                            Block::default()
                                .title(format!(" Sessions{pos} (↑/↓ · PgUp/PgDn · Enter switch · Del delete · Esc) "))
                                .borders(Borders::ALL)
                                .border_type(BorderType::Rounded)
                                .border_style(Style::default().fg(Color::Cyan)),
                        )
                        .style(Style::default().bg(Color::Reset)),
                    panel_area,
                );
            }
            Overlay::PersonaPicker {
                personas,
                filter,
                cursor,
            } => {
                let q = filter.trim().to_lowercase();
                let filtered: Vec<&Persona> = personas
                    .iter()
                    .filter(|p| {
                        q.is_empty()
                            || p.name.to_lowercase().contains(&q)
                            || p.description.to_lowercase().contains(&q)
                            || p.mode.name().to_lowercase().contains(&q)
                    })
                    .collect();
                let mut items: Vec<ListItem> = Vec::new();
                items.push(ListItem::new(Line::from(vec![
                    Span::styled("filter: ", Style::default().fg(Color::Cyan)),
                    Span::raw(if filter.is_empty() {
                        "(type to filter by name, mode, or description)"
                    } else {
                        filter.as_str()
                    }),
                ])));
                items.push(ListItem::new(Line::from("")));
                let max_rows = panel_area.height.saturating_sub(4) as usize;
                let win_start = if *cursor >= max_rows && max_rows > 0 {
                    *cursor + 1 - max_rows
                } else {
                    0
                };
                for (i, p) in filtered.iter().enumerate().skip(win_start).take(max_rows.max(1)) {
                    let arrow = if i == *cursor { "› " } else { "  " };
                    let is_cur = state
                        .persona
                        .as_ref()
                        .is_some_and(|ap| ap.name.eq_ignore_ascii_case(&p.name));
                    let active = if is_cur { "● " } else { "  " };
                    let model = p.model.as_deref().unwrap_or("auto");
                    let meta = format!("{} · {} · {}", p.mode.name(), model, p.prompt_source_label());
                    items.push(ListItem::new(Line::from(vec![
                        Span::styled(arrow, Style::default().fg(Color::Cyan)),
                        Span::styled(active, Style::default().fg(Color::Green)),
                        Span::styled(
                            format!("{}. {}", i + 1, p.name),
                            if i == *cursor {
                                Style::default().add_modifier(Modifier::BOLD)
                            } else {
                                Style::default()
                            },
                        ),
                        Span::styled(format!("  ({meta})"), Style::default().fg(Color::DarkGray)),
                    ])));
                }
                let pos = if filtered.is_empty() {
                    String::new()
                } else {
                    format!(" [{}/{}]", (*cursor).min(filtered.len() - 1) + 1, filtered.len())
                };
                f.render_widget(
                    List::new(items)
                        .block(
                            Block::default()
                                .title(format!(" Personas{pos} (↑/↓ · PgUp/PgDn · Enter summon · Esc) "))
                                .borders(Borders::ALL)
                                .border_type(BorderType::Rounded)
                                .border_style(Style::default().fg(Color::Cyan)),
                        )
                        .style(Style::default().bg(Color::Reset)),
                    panel_area,
                );
            }
            Overlay::EnvEditor {
                entries,
                cursor,
                editing,
            } => {
                let mut items: Vec<ListItem> = Vec::new();
                if let Some((k, buf)) = editing {
                    let label = if k.is_empty() {
                        "new (KEY=VALUE): ".to_string()
                    } else {
                        format!("set {k}= ")
                    };
                    items.push(ListItem::new(Line::from(vec![
                        Span::styled(label, Style::default().fg(Color::Yellow).add_modifier(Modifier::BOLD)),
                        Span::raw(buf.as_str()),
                        Span::styled("_", Style::default().fg(Color::Cyan)),
                    ])));
                } else {
                    items.push(ListItem::new(Line::from(vec![Span::styled(
                        "Enter/e edit · a add KEY=VAL · Del remove · Esc close",
                        Style::default().fg(Color::DarkGray),
                    )])));
                }
                items.push(ListItem::new(Line::from("")));
                let max_rows = panel_area.height.saturating_sub(4) as usize;
                let win_start = if *cursor >= max_rows && max_rows > 0 {
                    *cursor + 1 - max_rows
                } else {
                    0
                };
                for (i, (k, v, is_saved)) in entries.iter().enumerate().skip(win_start).take(max_rows.max(1)) {
                    let arrow = if i == *cursor { "› " } else { "  " };
                    let badge = if *is_saved { "● " } else { "  " };
                    let shown_val = if v.is_empty() {
                        "(unset)".to_string()
                    } else if k.contains("KEY") || k.contains("TOKEN") || k.contains("SECRET") {
                        "***".to_string()
                    } else {
                        v.clone()
                    };
                    items.push(ListItem::new(Line::from(vec![
                        Span::styled(arrow, Style::default().fg(Color::Cyan)),
                        Span::styled(badge, Style::default().fg(Color::Green)),
                        Span::styled(
                            format!("{:<20}", k),
                            if i == *cursor {
                                Style::default().add_modifier(Modifier::BOLD)
                            } else {
                                Style::default()
                            },
                        ),
                        Span::styled(
                            format!(" = {shown_val}"),
                            if v.is_empty() {
                                Style::default().fg(Color::DarkGray)
                            } else {
                                Style::default().fg(Color::Cyan)
                            },
                        ),
                    ])));
                }
                let pos = if entries.is_empty() {
                    String::new()
                } else {
                    format!(" [{}/{}]", (*cursor).min(entries.len() - 1) + 1, entries.len())
                };
                f.render_widget(
                    List::new(items)
                        .block(
                            Block::default()
                                .title(format!(" Environment Variables{pos} "))
                                .borders(Borders::ALL)
                                .border_type(BorderType::Rounded)
                                .border_style(Style::default().fg(Color::Cyan)),
                        )
                        .style(Style::default().bg(Color::Reset)),
                    panel_area,
                );
            }
            Overlay::Approval {
                tool_name,
                summary,
                is_dangerous,
                ..
            } => {
                let border_col = if *is_dangerous { Color::LightRed } else { Color::Yellow };
                let lines = vec![
                    Line::from(vec![
                        Span::styled("Tool: ", Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD)),
                        Span::styled(tool_name.as_str(), Style::default().fg(border_col).add_modifier(Modifier::BOLD)),
                    ]),
                    Line::from(Span::raw(summary.as_str())),
                    Line::from(""),
                    Line::from(vec![
                        Span::styled("[y/Enter] Allow once   ", Style::default().fg(Color::LightGreen)),
                        Span::styled("[a] Always in session   ", Style::default().fg(Color::Cyan)),
                        Span::styled("[n/Esc] Deny", Style::default().fg(Color::LightRed)),
                    ]),
                ];
                f.render_widget(
                    Paragraph::new(lines)
                        .wrap(Wrap { trim: false })
                        .block(
                            Block::default()
                                .title(" Approval Required ")
                                .borders(Borders::ALL)
                                .border_type(BorderType::Rounded)
                                .border_style(Style::default().fg(border_col)),
                        )
                        .style(Style::default().bg(Color::Reset)),
                    panel_area,
                );
            }
            Overlay::None => {
                if state.input.starts_with('/') && !state.input.contains(' ') {
                    let cmds = filter_slash_commands(&state.input);
                    if !cmds.is_empty() {
                        let sel = state.popup_cursor.min(cmds.len() - 1);
                        let win_start = if sel >= 8 { sel + 1 - 8 } else { 0 };
                        let items: Vec<ListItem> = cmds
                            .iter()
                            .enumerate()
                            .skip(win_start)
                            .take(8)
                            .map(|(i, s)| {
                                let prefix = if i == sel { "› " } else { "  " };
                                let st = if i == sel {
                                    Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD)
                                } else {
                                    Style::default()
                                };
                                ListItem::new(Line::from(vec![
                                    Span::styled(format!("{prefix}{:<22}", s.usage), st),
                                    Span::styled(s.summary, Style::default().fg(Color::DarkGray)),
                                ]))
                            })
                            .collect();
                        let mut block = Block::default()
                            .borders(Borders::ALL)
                            .border_type(BorderType::Rounded)
                            .border_style(Style::default().fg(Color::DarkGray));
                        if cmds.len() > 8 {
                            block = block.title(format!(" {}/{} ", sel + 1, cmds.len()));
                        }
                        f.render_widget(
                            List::new(items)
                                .block(block)
                                .style(Style::default().bg(Color::Reset)),
                            panel_area,
                        );
                    }
                } else if !state.stream_buf.is_empty() {
                    const PULSE_BAR: &[&str] = &["▁", "▂", "▃", "▄", "▅", "▆", "▇", "█", "▇", "▆", "▅", "▄", "▃", "▂"];
                    let bar = PULSE_BAR[(state.tick / 2) % PULSE_BAR.len()];
                    let mut stream_lines: Vec<Line<'static>> = vec![Line::from(vec![
                        Span::styled("✦ ", Style::default().fg(Color::LightCyan).add_modifier(Modifier::BOLD)),
                        Span::styled("Monarch  ", Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD)),
                        Span::styled(format!("{bar} streaming"), Style::default().fg(Color::DarkGray)),
                    ])];
                    let rendered = render_markdown(&state.stream_buf);
                    let max_rows = panel_area.height.saturating_sub(1) as usize;
                    let skip = rendered.len().saturating_sub(max_rows);
                    stream_lines.extend(rendered.into_iter().skip(skip));
                    f.render_widget(
                        Paragraph::new(stream_lines)
                            .wrap(Wrap { trim: false })
                            .style(Style::default().bg(Color::Reset)),
                        panel_area,
                    );
                }
            }
        }
    }

    let w = area.width as usize;
    let top_rule = if !state.session_title.is_empty() && w > 24 {
        let max_t = (w / 2).min(36);
        let t: String = state.session_title.chars().take(max_t).collect();
        let label = format!("─ {t} ");
        let rem = w.saturating_sub(label.chars().count());
        Line::from(vec![
            Span::styled("─ ", Style::default().fg(Color::DarkGray)),
            Span::styled(t, Style::default().fg(Color::DarkGray)),
            Span::styled(format!(" {}", "─".repeat(rem)), Style::default().fg(Color::DarkGray)),
        ])
    } else {
        Line::from(Span::styled("─".repeat(w), Style::default().fg(Color::DarkGray)))
    };
    f.render_widget(
        Paragraph::new(top_rule).style(Style::default().bg(Color::Reset)),
        bottom_chunks[0],
    );

    let max_input_chars = bottom_chunks[1].width.saturating_sub(3) as usize;
    let before_cursor = &state.input[..state.cursor_pos];
    let cur_row = before_cursor.bytes().filter(|&b| b == b'\n').count();
    let cur_col_chars = before_cursor
        .rsplit('\n')
        .next()
        .unwrap_or("")
        .chars()
        .count();
    let input_hscroll = cur_col_chars.saturating_sub(max_input_chars.saturating_sub(1));
    let vis_rows = input_lines as usize;
    let row_scroll = cur_row.saturating_sub(vis_rows.saturating_sub(1));

    let rendered_input: Vec<Line<'_>> = if state.input.is_empty() {
        vec![Line::from(vec![
            Span::styled("┃ ", Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD)),
            Span::styled(
                "Ask anything... (/ cmds, Ctrl+K palette, Ctrl+O models, Ctrl+R sessions)",
                Style::default().fg(Color::DarkGray),
            ),
        ])]
    } else {
        state
            .input
            .split('\n')
            .enumerate()
            .skip(row_scroll)
            .take(vis_rows)
            .map(|(idx, line_str)| {
                let gutter = if idx == 0 { "┃ " } else { "· " };
                let skip = if idx == cur_row { input_hscroll } else { 0 };
                let vis: String = line_str
                    .chars()
                    .skip(skip)
                    .take(max_input_chars.max(1))
                    .collect();
                Line::from(vec![
                    Span::styled(gutter, Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD)),
                    Span::raw(vis),
                ])
            })
            .collect()
    };
    f.render_widget(
        Paragraph::new(rendered_input).style(Style::default().bg(Color::Reset)),
        bottom_chunks[1],
    );

    let bottom_rule = Paragraph::new("─".repeat(area.width as usize))
        .style(Style::default().fg(Color::DarkGray).bg(Color::Reset));
    f.render_widget(bottom_rule, bottom_chunks[2]);

    // Status bar: left-aligned hints/activity + right-aligned live stats
    let used = state.current_context_tokens();
    let pct = if state.ctx_size > 0 {
        ((used * 100) / state.ctx_size).min(100)
    } else {
        0
    };
    let ctx_color = if pct >= 85 {
        Color::Red
    } else if pct >= 65 {
        Color::Yellow
    } else {
        Color::Cyan
    };

    const BRAILLE: &[&str] = &["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];
    const ARC: &[&str] = &["◜", "◠", "◝", "◞", "◡", "◟"];
    const PIE: &[&str] = &["◴", "◷", "◶", "◵"];
    const DIAMOND: &[&str] = &["◇", "◈", "◆", "◈"];
    const PULSE_BAR: &[&str] = &["▁", "▂", "▃", "▄", "▅", "▆", "▇", "█", "▇", "▆", "▅", "▄", "▃", "▂"];
    const ARROWS: &[&str] = &[">  ", ">> ", ">>>", " >>", "  >", "   "];
    const LINE: &[&str] = &["|", "/", "-", "\\"];

    let left_spans: Vec<Span<'_>> = if !state.status_note.is_empty() {
        let note = state.status_note.as_str();
        let (sym, color) = if note.starts_with("searching web") {
            (PIE[(state.tick / 3) % PIE.len()], Color::LightBlue)
        } else if note.starts_with("reading page") {
            (ARROWS[(state.tick / 3) % ARROWS.len()], Color::Magenta)
        } else if note.starts_with("searching KB") {
            (DIAMOND[(state.tick / 3) % DIAMOND.len()], Color::LightGreen)
        } else if note.starts_with("streaming") {
            (PULSE_BAR[(state.tick / 2) % PULSE_BAR.len()], Color::LightCyan)
        } else if note.starts_with("cancelling") {
            ("x", Color::LightRed)
        } else if note.starts_with("connecting") || note.starts_with("loading") {
            (ARC[(state.tick / 2) % ARC.len()], Color::Yellow)
        } else if note.starts_with("compacting") || note.starts_with("titling") || note.starts_with("scanning") {
            (LINE[(state.tick / 3) % LINE.len()], Color::Cyan)
        } else {
            (BRAILLE[(state.tick / 2) % BRAILLE.len()], Color::Cyan)
        };
        let mut s = vec![Span::styled(
            format!("{sym} {note}"),
            Style::default().fg(color).add_modifier(Modifier::BOLD),
        )];
        if state.busy {
            s.push(Span::styled(" · esc/ctrl+c cancel", Style::default().fg(Color::DarkGray)));
        }
        s
    } else {
        let hints_str = if !matches!(state.overlay, Overlay::None) {
            "↑/↓ move · pgup/dn · enter select · esc close"
        } else if state.input.starts_with('/') && !state.input.contains(' ') {
            "↑/↓ select · tab complete · esc clear"
        } else if !state.input.is_empty() {
            "enter send · shift+enter newline · esc clear"
        } else {
            "ctrl+k cmds · ctrl+o models · ctrl+r sessions · shift+tab mode"
        };
        vec![Span::styled(hints_str, Style::default().fg(Color::DarkGray))]
    };

    let mode_color = match state.mode {
        AgentMode::Chat => Color::Cyan,
        AgentMode::Research => Color::LightBlue,
        AgentMode::Plan => Color::Magenta,
        AgentMode::Code => Color::LightGreen,
        AgentMode::Organize => Color::Yellow,
        AgentMode::Auto => Color::LightRed,
    };

    let mut right_spans: Vec<Span<'_>> = if let Some(name) = state.model_display.as_deref().or(state.model.as_deref()) {
        let clean = pretty_model_name(name);
        vec![
            Span::styled("● ", Style::default().fg(Color::LightGreen)),
            Span::styled(clean, Style::default().add_modifier(Modifier::BOLD)),
        ]
    } else {
        vec![Span::styled("○ offline", Style::default().fg(Color::LightRed))]
    };

    let (docs, _) = state.kb.lock().map(|k| k.stats()).unwrap_or((0, 0));
    right_spans.push(Span::styled(" · ", Style::default().fg(Color::DarkGray)));
    right_spans.push(Span::styled(
        state.mode.badge(),
        Style::default().fg(mode_color).add_modifier(Modifier::BOLD),
    ));
    right_spans.push(Span::styled(" · ", Style::default().fg(Color::DarkGray)));
    right_spans.push(Span::styled(
        format!("ctx {}/{} ({pct}%)", format_tokens(used), format_tokens(state.ctx_size)),
        Style::default().fg(ctx_color),
    ));
    right_spans.push(Span::styled(" · ", Style::default().fg(Color::DarkGray)));
    right_spans.push(if state.rag_enabled {
        Span::styled(format!("RAG on ({docs})"), Style::default().fg(Color::Green))
    } else {
        Span::styled("RAG off", Style::default().fg(Color::DarkGray))
    });

    if area.width >= 115 {
        let backend_tag = if state.is_managed {
            "vulkan"
        } else if let Some(u) = &state.base_url {
            if u.contains("11434") { "ollama" } else { "server" }
        } else {
            "offline"
        };
        right_spans.push(Span::styled(
            format!(" · {backend_tag}"),
            Style::default().fg(Color::DarkGray),
        ));
    }

    let left_line = Line::from(left_spans);
    let right_line = Line::from(right_spans);
    let left_w = left_line.width();
    let right_w = right_line.width();
    let total_w = bottom_chunks[3].width as usize;

    let status_line = if left_w + 2 + right_w <= total_w {
        let pad = total_w - left_w - right_w;
        let mut spans = left_line.spans;
        spans.push(Span::raw(" ".repeat(pad)));
        spans.extend(right_line.spans);
        Line::from(spans)
    } else if right_w <= total_w {
        let pad = total_w - right_w;
        let mut spans = vec![Span::raw(" ".repeat(pad))];
        spans.extend(right_line.spans);
        Line::from(spans)
    } else {
        right_line
    };

    f.render_widget(
        Paragraph::new(status_line).style(Style::default().bg(Color::Reset)),
        bottom_chunks[3],
    );

    if matches!(state.overlay, Overlay::None) {
        let x = bottom_chunks[1].x + 2 + (cur_col_chars - input_hscroll) as u16;
        let y = bottom_chunks[1].y + (cur_row - row_scroll) as u16;
        f.set_cursor_position((x.min(area.width.saturating_sub(1)), y));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn markdown_rendering_styles() {
        let mut out = Vec::new();
        let mut in_code = false;
        push_md_line(&mut out, "# Title", &mut in_code);
        push_md_line(&mut out, "- **item** with `code`", &mut in_code);
        push_md_line(&mut out, "```rust", &mut in_code);
        assert!(in_code);
        push_md_line(&mut out, "let x = 1;", &mut in_code);
        push_md_line(&mut out, "```", &mut in_code);
        assert!(!in_code);
        assert_eq!(out.len(), 5);
    }

    #[test]
    fn generates_clean_session_title() {
        let msgs = vec![
            ChatMessage::system("sys"),
            ChatMessage::user("fix the borrow checker error in tui.rs when switching sessions\n<local_knowledge>ignored</local_knowledge>"),
        ];
        let title = generate_session_title(&msgs, "fallback");
        assert!(title.starts_with("Fix the borrow checker error"));
        assert!(!title.contains("local_knowledge"));
    }

    #[test]
    fn word_jump_handles_unicode_whitespace() {
        let s = "hello\u{00A0}world";
        let left = word_left(s, s.len());
        assert!(s.is_char_boundary(left));
        assert_eq!(&s[left..], "world");
        let right = word_right(s, 0);
        assert!(s.is_char_boundary(right));
        assert_eq!(&s[..right], "hello");
    }
}
