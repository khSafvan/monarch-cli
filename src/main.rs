//! Monarch -- fast native Rust local-LLM agentic coding CLI summoned with `arise`.

mod agent;
mod backend;
mod butler;
mod commands;
mod markdown;
mod personas;
mod rag;
mod safety;
mod tools_fs;
mod tools_shell;
mod tui;

use clap::{Parser, Subcommand, ValueEnum};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use tokio::sync::watch;

use agent::{
    ChatMessage, TurnContext, UrlCache, build_system_prompt_with_persona, discover_backend,
    run_turn,
};
use backend::{
    ManagedLlamaServer, PreferredRuntime, calculate_safe_context, default_models_dir,
    detect_free_vram_gb, find_local_ggufs, load_config, pick_default_gguf, rank_ggufs,
};
use commands::{AgentMode, format_size_gb, parse_quant};
use personas::{
    INBUILT_PROMPT_KEYS, Persona, all_personas, delete_custom_persona, inbuilt_prompt_text,
    resolve_persona, save_custom_persona,
};
use rag::{KnowledgeBase, default_db_path};
use safety::UndoManager;
use tui::{AppConfig, run_tui};

#[derive(Parser)]
#[command(
    name = "arise",
    version,
    about = "Monarch -- fast local AI coding CLI summoned with `arise`",
    args_conflicts_with_subcommands = true
)]
struct Cli {
    /// Persona preset name to summon (e.g. `arise igris`, `arise beru`)
    #[arg(value_name = "PERSONA")]
    persona: Option<String>,

    #[command(subcommand)]
    command: Option<SubCmd>,

    /// OpenAI-compatible base URL (auto-detects LM Studio / Ollama by default)
    #[arg(long, env = "LOCAL_LLM_BASE_URL")]
    base_url: Option<String>,

    /// Model ID or local GGUF name/path to load
    #[arg(long, env = "LOCAL_LLM_MODEL")]
    model: Option<String>,

    /// Context window size or 'auto' for hardware-probed sizing
    #[arg(long = "ctx", alias = "ctx-size", env = "MONARCH_CTX_SIZE", default_value = "auto")]
    ctx_size: String,

    /// Do not auto-start llama-server if no server is running
    #[arg(long)]
    no_autostart: bool,

    /// Resume the most recent saved conversation session in this directory
    #[arg(short = 'c', long = "continue")]
    resume_latest: bool,

    /// Open the interactive session picker on startup
    #[arg(short = 'r', long = "resume")]
    resume_picker: bool,

    /// Preferred local inference runtime (vllm, llama-server, or auto)
    #[arg(long, env = "MONARCH_RUNTIME", default_value = "vllm")]
    runtime: String,

    /// Run a single prompt non-interactively and print the response
    #[arg(short = 'p', long = "print", num_args = 1..)]
    print_prompt: Option<Vec<String>>,
}

#[derive(Subcommand)]
enum SubCmd {
    /// List available models, execution modes, or personas
    List {
        #[arg(value_enum)]
        what: ListTarget,
    },
    /// Create, inspect, or delete persona presets
    Persona {
        #[command(subcommand)]
        action: PersonaCmd,
    },
    /// Butler: tidy loose files in the current or specified folder
    Tidy {
        /// Folder path to tidy (defaults to current directory)
        path: Option<PathBuf>,
        /// Preview planned moves without modifying files
        #[arg(long)]
        dry_run: bool,
        /// Apply moves without asking for confirmation
        #[arg(short = 'y', long)]
        yes: bool,
    },
    /// Generate rough VRAM/RAM memory configs for all detected GGUF models
    MemConfig,
}

#[derive(Copy, Clone, ValueEnum)]
enum ListTarget {
    Models,
    Modes,
    Personas,
}

#[derive(Subcommand)]
enum PersonaCmd {
    /// Create or update a custom persona preset
    Create {
        /// Persona name (used via `arise <name>`)
        name: String,
        /// Model ID or local GGUF filename/path
        #[arg(long)]
        model: Option<String>,
        /// Execution mode: chat, research, plan, code, organize, auto
        #[arg(long, default_value = "chat")]
        mode: String,
        /// Inbuilt system prompt preset: monarch, igris, beru, architect, scribe
        #[arg(long)]
        base: Option<String>,
        /// Custom system prompt text
        #[arg(long)]
        prompt: Option<String>,
        /// Read custom system prompt from a file
        #[arg(long)]
        prompt_file: Option<PathBuf>,
        /// Context window override (e.g. 32768 or auto)
        #[arg(long)]
        ctx: Option<String>,
        /// Short description shown in `arise list personas`
        #[arg(long, default_value = "")]
        description: String,
    },
    /// Show details and resolved system prompt for a persona
    Show { name: String },
    /// Delete a custom persona
    Delete { name: String },
}

fn resolve_ctx_arg(raw: &str, gguf: Option<&std::path::Path>) -> usize {
    if raw.trim().eq_ignore_ascii_case("auto") {
        calculate_safe_context(gguf, detect_free_vram_gb())
    } else {
        raw.trim().parse::<usize>().unwrap_or(16384).clamp(2048, 131072)
    }
}

async fn run_print_mode(cli: &Cli, persona: Option<&Persona>, prompt: &str) -> i32 {
    let kb = match KnowledgeBase::open(default_db_path()) {
        Ok(k) => Arc::new(Mutex::new(k)),
        Err(e) => {
            eprintln!("Error opening KB: {e}");
            return 1;
        }
    };
    let http = reqwest::Client::new();
    let cfg = load_config();
    let rag_enabled = cfg.rag_enabled.unwrap_or(true);
    let wanted_model = cli
        .model
        .clone()
        .or_else(|| persona.and_then(|p| p.model.clone()));
    let raw_ctx = if cli.ctx_size == "auto" {
        persona
            .and_then(|p| p.ctx_size.clone())
            .unwrap_or_else(|| cli.ctx_size.clone())
    } else {
        cli.ctx_size.clone()
    };
    let ggufs = find_local_ggufs(&default_models_dir());
    let chosen_gguf = pick_default_gguf(&ggufs, wanted_model.as_deref(), 16384);
    let ctx_size = resolve_ctx_arg(&raw_ctx, chosen_gguf.as_deref());
    let mut server = ManagedLlamaServer::new(1234, ctx_size, 99);

    let (base_url, model) = match discover_backend(&http, cli.base_url.as_deref()).await {
        Ok((u, models)) => {
            let m = wanted_model.clone().or_else(|| models.into_iter().next());
            (u, m)
        }
        Err(_) => {
            if cli.no_autostart || cli.base_url.is_some() {
                eprintln!("Error: No local LLM server found.");
                return 1;
            }
            let Some(gguf) = chosen_gguf else {
                eprintln!("Error: No .gguf models found.");
                return 1;
            };
            let runtime = PreferredRuntime::from_str(&cli.runtime);
            let url = match server.start_with_runtime(&gguf, runtime, 90).await {
                Ok(u) => u,
                Err(e) => {
                    eprintln!("Error: {e}");
                    return 1;
                }
            };
            match discover_backend(&http, Some(&url)).await {
                Ok((u, models)) => (u, models.into_iter().next()),
                Err(e) => {
                    eprintln!("Error: {e}");
                    return 1;
                }
            }
        }
    };

    let Some(model) = model else {
        eprintln!("Error: No model loaded.");
        return 1;
    };

    let workspace = std::env::current_dir().unwrap_or_else(|_| std::path::PathBuf::from("."));
    let mut llm_prompt = prompt.to_string();
    if rag_enabled
        && let Ok(k) = kb.lock()
        && k.stats().1 > 0
    {
        let ctx = k.format_context(prompt, 3, 2400);
        if !ctx.is_empty() {
            llm_prompt = format!("{prompt}\n\n<local_knowledge>\n{ctx}\n</local_knowledge>");
        }
    }

    let mode = persona.map(|p| p.mode).unwrap_or(AgentMode::Chat);
    let mut messages = vec![
        ChatMessage::system(build_system_prompt_with_persona(mode, &workspace, persona)),
        ChatMessage::user(llm_prompt),
    ];
    let cache = Arc::new(Mutex::new(UrlCache::default()));
    let undo = Arc::new(Mutex::new(UndoManager::new(&workspace, "print")));
    let (_cancel_tx, cancel_rx) = watch::channel(false);
    let api_key = std::env::var("LOCAL_LLM_API_KEY").unwrap_or_else(|_| "local".into());

    let mut tctx = TurnContext {
        http: &http,
        base_url: &base_url,
        api_key: &api_key,
        model: &model,
        mode,
        workspace: &workspace,
        kb: &kb,
        undo: &undo,
        url_cache: &cache,
        approval_tx: None,
        session_allow_mutations: false,
        cancel_rx,
    };

    let res = run_turn(&mut tctx, &mut messages, |_| {}).await;
    server.stop();

    match res {
        Ok((answer, _)) => {
            println!("{answer}");
            0
        }
        Err(e) => {
            eprintln!("Error: {e}");
            1
        }
    }
}

async fn run_list(what: ListTarget) -> i32 {
    match what {
        ListTarget::Models => {
            let ggufs = find_local_ggufs(&default_models_dir());
            let ranked = rank_ggufs(&ggufs, detect_free_vram_gb(), 16384);
            println!("Local GGUF models ({} found):", ranked.len());
            if ranked.is_empty() {
                println!("  (none in default/scanned dirs — run /scan inside `arise` to index)");
            } else {
                for (i, path) in ranked.iter().enumerate() {
                    let name = path
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("");
                    let q = parse_quant(name);
                    let sz = format_size_gb(path);
                    let best = if i == 0 { "  ★ best" } else { "" };
                    println!("  {}. {:<42} ({}, {}){}", i + 1, name, q, sz, best);
                }
            }
            let http = reqwest::Client::new();
            if let Ok((url, models)) = discover_backend(&http, None).await
                && !models.is_empty()
            {
                println!("\nActive server ({url}):");
                for m in models {
                    println!("  - {m}");
                }
            }
            0
        }
        ListTarget::Modes => {
            println!("Available execution modes:");
            for m in AgentMode::ALL {
                let access = if matches!(m, AgentMode::Plan) {
                    "read-only"
                } else {
                    "read/write + tools"
                };
                println!(
                    "  {:<10} steps={:<2} rag_k={}  ({})",
                    m.name(),
                    m.max_steps(),
                    m.rag_top_k(),
                    access
                );
            }
            0
        }
        ListTarget::Personas => {
            let list = all_personas();
            println!("Personas ({} total):", list.len());
            for p in list {
                let kind = if p.builtin { "builtin" } else { "custom" };
                let model = p.model.as_deref().unwrap_or("auto");
                println!(
                    "  {:<14} mode={:<9} model={:<22} prompt={} [{}]",
                    p.name,
                    p.mode.name(),
                    model,
                    p.prompt_source_label(),
                    kind
                );
                if !p.description.is_empty() {
                    println!("    {}", p.description);
                }
            }
            println!("\nSummon with: arise <persona_name>");
            println!("Create with: arise persona create <name> --model <m> --mode <mode> [--base <{}>] [--prompt <text>]", INBUILT_PROMPT_KEYS.join("|"));
            0
        }
    }
}

fn run_persona_cmd(action: PersonaCmd) -> i32 {
    match action {
        PersonaCmd::Create {
            name,
            model,
            mode,
            base,
            prompt,
            prompt_file,
            ctx,
            description,
        } => {
            let Some(parsed_mode) = AgentMode::from_name(&mode) else {
                eprintln!(
                    "Error: Unknown mode '{mode}'. Valid: chat, research, plan, code, organize, auto"
                );
                return 1;
            };
            if let Some(ref b) = base
                && inbuilt_prompt_text(b).is_none()
            {
                eprintln!(
                    "Error: Unknown --base '{b}'. Valid: {}",
                    INBUILT_PROMPT_KEYS.join(", ")
                );
                return 1;
            }
            let file_prompt = match prompt_file {
                Some(path) => match std::fs::read_to_string(&path) {
                    Ok(s) => Some(s),
                    Err(e) => {
                        eprintln!("Error reading {}: {e}", path.display());
                        return 1;
                    }
                },
                None => None,
            };
            let custom_prompt = match (prompt, file_prompt) {
                (Some(a), Some(b)) => Some(format!("{a}\n{b}")),
                (Some(a), None) => Some(a),
                (None, Some(b)) => Some(b),
                (None, None) => None,
            };
            let p = Persona {
                name: name.clone(),
                description,
                model,
                mode: parsed_mode,
                builtin_prompt: base,
                custom_prompt,
                ctx_size: ctx,
                builtin: false,
            };
            match save_custom_persona(p) {
                Ok(path) => {
                    println!("Saved persona '{name}' to {}", path.display());
                    println!("Summon it with: arise {name}");
                    0
                }
                Err(e) => {
                    eprintln!("Error saving persona: {e}");
                    1
                }
            }
        }
        PersonaCmd::Show { name } => match resolve_persona(&name) {
            Some(p) => {
                println!("Name:        {}", p.name);
                println!("Source:      {}", if p.builtin { "builtin" } else { "custom" });
                println!("Mode:        {}", p.mode.name());
                println!("Model:       {}", p.model.as_deref().unwrap_or("auto"));
                if let Some(c) = &p.ctx_size {
                    println!("Context:     {c}");
                }
                println!("Prompt type: {}", p.prompt_source_label());
                if !p.description.is_empty() {
                    println!("Description: {}", p.description);
                }
                println!("\n--- Resolved Identity Prompt ---\n{}", p.resolved_identity_prompt());
                0
            }
            None => {
                eprintln!("Unknown persona '{name}'. Run 'arise list personas'.");
                1
            }
        },
        PersonaCmd::Delete { name } => match delete_custom_persona(&name) {
            Ok(true) => {
                println!("Deleted custom persona '{name}'.");
                0
            }
            Ok(false) => {
                if resolve_persona(&name).is_some_and(|p| p.builtin) {
                    eprintln!("'{name}' is a built-in persona and cannot be deleted.");
                } else {
                    eprintln!("No custom persona named '{name}' found.");
                }
                1
            }
            Err(e) => {
                eprintln!("Error deleting persona: {e}");
                1
            }
        },
    }
}

fn run_mem_config_cmd() -> i32 {
    match backend::generate_and_save_mem_configs() {
        Ok((path, cfgs)) => {
            println!("Saved {} model memory config(s) to {}", cfgs.len(), path.display());
            for c in cfgs {
                println!(
                    "  {:<44} {:>5.2}G  {:<10} ctx={:<5} ngl={:<2} kv={} {}",
                    c.model,
                    c.size_gb,
                    c.tier,
                    c.ctx_size,
                    c.gpu_layers,
                    c.kv_cache_type,
                    if c.no_mmap { "no-mmap" } else { "mmap" }
                );
            }
            0
        }
        Err(e) => {
            eprintln!("Error generating mem configs: {e}");
            1
        }
    }
}

fn run_tidy_cmd(path: Option<PathBuf>, dry_run: bool, yes: bool) -> i32 {
    let target = path.unwrap_or_else(|| {
        std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
    });
    let moves = match butler::plan_tidy(&target) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("Error: {e}");
            return 1;
        }
    };
    if moves.is_empty() {
        println!("Folder is already tidy: {}", target.display());
        return 0;
    }
    println!("Butler plan for {} ({} file(s)):", target.display(), moves.len());
    for mv in &moves {
        let from_n = mv.from.file_name().and_then(|s| s.to_str()).unwrap_or("");
        let to_n = mv.to.file_name().and_then(|s| s.to_str()).unwrap_or("");
        println!("  {} -> {}/{}", from_n, mv.category, to_n);
    }
    if dry_run {
        return 0;
    }
    if !yes {
        use std::io::Write;
        print!("Apply these moves? [y/N] ");
        let _ = std::io::stdout().flush();
        let mut ans = String::new();
        if std::io::stdin().read_line(&mut ans).is_err()
            || !matches!(ans.trim().to_ascii_lowercase().as_str(), "y" | "yes")
        {
            println!("Cancelled.");
            return 0;
        }
    }
    match butler::apply_tidy(&moves) {
        Ok(counts) => {
            let summary = counts
                .into_iter()
                .map(|(cat, n)| format!("{cat} ({n})"))
                .collect::<Vec<_>>()
                .join(", ");
            println!("Tidied {} file(s): {summary}", moves.len());
            0
        }
        Err(e) => {
            eprintln!("Error: {e}");
            1
        }
    }
}

#[tokio::main]
async fn main() {
    backend::apply_saved_env_overrides();
    let cli = Cli::parse();

    if let Some(cmd) = cli.command {
        let code = match cmd {
            SubCmd::List { what } => run_list(what).await,
            SubCmd::Persona { action } => run_persona_cmd(action),
            SubCmd::Tidy { path, dry_run, yes } => run_tidy_cmd(path, dry_run, yes),
            SubCmd::MemConfig => run_mem_config_cmd(),
        };
        std::process::exit(code);
    }

    let persona = if let Some(name) = &cli.persona {
        match resolve_persona(name) {
            Some(p) => Some(p),
            None => {
                eprintln!("Unknown persona '{name}'. Run 'arise list personas' to see available presets.");
                std::process::exit(1);
            }
        }
    } else {
        None
    };

    if let Some(parts) = &cli.print_prompt {
        let prompt = parts.join(" ");
        let code = run_print_mode(&cli, persona.as_ref(), &prompt).await;
        std::process::exit(code);
    }

    let wanted_model = cli
        .model
        .clone()
        .or_else(|| persona.as_ref().and_then(|p| p.model.clone()));
    let raw_ctx = if cli.ctx_size == "auto" {
        persona
            .as_ref()
            .and_then(|p| p.ctx_size.clone())
            .unwrap_or_else(|| cli.ctx_size.clone())
    } else {
        cli.ctx_size.clone()
    };

    let ggufs = find_local_ggufs(&default_models_dir());
    let chosen_gguf = pick_default_gguf(&ggufs, wanted_model.as_deref(), 16384);
    let ctx_size = resolve_ctx_arg(&raw_ctx, chosen_gguf.as_deref());

    let cfg = AppConfig {
        base_url: cli.base_url,
        model: wanted_model,
        ctx_size,
        runtime: PreferredRuntime::from_str(&cli.runtime),
        autostart: !cli.no_autostart,
        resume_latest: cli.resume_latest,
        resume_picker: cli.resume_picker,
        persona,
    };

    match run_tui(cfg).await {
        Ok(code) => std::process::exit(code),
        Err(e) => {
            eprintln!("Error: {e}");
            std::process::exit(1);
        }
    }
}
