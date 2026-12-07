//! Managed llama-server (ggml-vulkan) lifecycle, VRAM detection, config, and GGUF discovery.

use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};
use walkdir::WalkDir;

const SERVER_LOG: &str = "/tmp/monarch-llama-server.log";
const VLLM_LOG: &str = "/tmp/monarch-vllm.log";

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct AisuraConfig {
    pub last_model: Option<String>,
    pub rag_enabled: Option<bool>,
    pub mode: Option<String>,
    #[serde(default)]
    pub scanned_ggufs: Vec<String>,
}

pub fn data_dir() -> PathBuf {
    if let Ok(p) = std::env::var("AISURA_DATA_DIR") {
        return PathBuf::from(p);
    }
    dirs::data_local_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join("aisura")
}

pub const KNOWN_ENV_KEYS: &[&str] = &[
    "MONARCH_RUNTIME",
    "MONARCH_VLLM_BIN",
    "MONARCH_MODELS_DIR",
    "MONARCH_CTX_SIZE",
    "LOCAL_LLM_BASE_URL",
    "LOCAL_LLM_MODEL",
    "LOCAL_LLM_API_KEY",
    "SEARXNG_URL",
];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelMemConfig {
    pub model: String,
    pub size_gb: f64,
    pub tier: String,
    pub ctx_size: usize,
    pub gpu_layers: i32,
    pub kv_cache_type: String,
    pub no_mmap: bool,
    pub flash_attn: bool,
}

pub fn mem_configs_path() -> PathBuf {
    data_dir().join("mem_configs.json")
}

pub fn load_mem_configs() -> Vec<ModelMemConfig> {
    fs::read_to_string(mem_configs_path())
        .ok()
        .and_then(|raw| serde_json::from_str(&raw).ok())
        .unwrap_or_default()
}

pub fn find_mem_config(model_path: &Path) -> Option<ModelMemConfig> {
    let fname = model_path.file_name()?.to_str()?;
    load_mem_configs()
        .into_iter()
        .find(|c| c.model.eq_ignore_ascii_case(fname))
}

pub fn generate_mem_configs_for_models(
    models: &[PathBuf],
    free_vram_gb: Option<f64>,
    free_ram_gb: Option<f64>,
) -> Vec<ModelMemConfig> {
    let vram_budget = free_vram_gb.unwrap_or(0.0);
    let ram_budget = free_ram_gb.unwrap_or(0.0);
    models
        .iter()
        .map(|p| {
            let name = p
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("model.gguf")
                .to_string();
            let bytes = fs::metadata(p).map(|m| m.len()).unwrap_or(0);
            let size_gb = (bytes as f64 / (1024.0 * 1024.0 * 1024.0) * 100.0).round() / 100.0;
            let ctx_size = calculate_safe_context_from_resources(Some(p), free_vram_gb, free_ram_gb);
            let gpu_layers =
                calculate_hybrid_gpu_layers_from_resources(Some(p), free_vram_gb, ctx_size);
            let kv_tight = free_vram_gb.is_some_and(|v| v < size_gb + 2.2);
            let kv_cache_type = if kv_tight { "q4_0" } else { "q8_0" }.to_string();
            let tier = if free_vram_gb.is_some() && gpu_layers == 99 {
                "VRAM".to_string()
            } else if size_gb <= vram_budget + (ram_budget - 2.0).max(0.0) {
                "VRAM + RAM".to_string()
            } else {
                "Tight / Slow".to_string()
            };
            ModelMemConfig {
                model: name,
                size_gb,
                tier,
                ctx_size,
                gpu_layers,
                kv_cache_type,
                no_mmap: gpu_layers < 99,
                flash_attn: true,
            }
        })
        .collect()
}

pub fn generate_and_save_mem_configs() -> Result<(PathBuf, Vec<ModelMemConfig>), String> {
    let models = find_local_ggufs(&default_models_dir());
    let cfgs = generate_mem_configs_for_models(&models, detect_free_vram_gb(), detect_free_ram_gb());
    let path = mem_configs_path();
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let json = serde_json::to_string_pretty(&cfgs).map_err(|e| e.to_string())?;
    fs::write(&path, json).map_err(|e| e.to_string())?;
    Ok((path, cfgs))
}

pub fn env_path() -> PathBuf {
    data_dir().join("env.json")
}

pub fn helper_dir() -> PathBuf {
    data_dir().join("helper")
}

pub fn find_helper_gguf() -> Option<PathBuf> {
    let dir = helper_dir();
    if let Ok(entries) = fs::read_dir(&dir) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_file() && is_usable_gguf(&p) {
                return Some(p);
            }
        }
    }
    for p in find_local_ggufs(&default_models_dir()) {
        let low = p
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if low.contains("0.5b") || low.contains("0.6b") || low.contains("360m") || low.contains("135m") {
            return Some(p);
        }
    }
    None
}

/// Temporarily loads the tiny helper GGUF on CPU/RAM (port 1235), runs one short
/// completion, and immediately unloads the server when done.
pub async fn run_helper_completion(
    helper_gguf: &Path,
    system_prompt: &str,
    user_prompt: &str,
    max_tokens: usize,
) -> Result<String, String> {
    let mut srv = ManagedLlamaServer::new(1235, 2048, 0);
    let base = srv.start_fixed_layers(helper_gguf, 30).await?;
    let endpoint = format!("{}/chat/completions", base.trim_end_matches('/'));
    let payload = serde_json::json!({
        "model": "helper",
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        "max_tokens": max_tokens,
        "temperature": 0.2
    });
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(30))
        .build()
        .map_err(|e| e.to_string())?;
    let res = client.post(&endpoint).json(&payload).send().await;
    srv.stop();
    let resp = res.map_err(|e| e.to_string())?;
    if !resp.status().is_success() {
        return Err(format!("Helper HTTP {}", resp.status()));
    }
    let v: serde_json::Value = resp.json().await.map_err(|e| e.to_string())?;
    let text = v["choices"][0]["message"]["content"]
        .as_str()
        .unwrap_or("")
        .trim()
        .to_string();
    if text.is_empty() {
        Err("Helper returned empty response".into())
    } else {
        Ok(text)
    }
}

pub fn load_env_overrides() -> std::collections::BTreeMap<String, String> {
    fs::read_to_string(env_path())
        .ok()
        .and_then(|raw| serde_json::from_str(&raw).ok())
        .unwrap_or_default()
}

pub fn save_env_overrides(map: &std::collections::BTreeMap<String, String>) -> Result<(), String> {
    let path = env_path();
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let json = serde_json::to_string_pretty(map).map_err(|e| e.to_string())?;
    fs::write(path, json).map_err(|e| e.to_string())
}

pub fn apply_saved_env_overrides() {
    for (k, v) in load_env_overrides() {
        if !k.trim().is_empty() {
            // Safe: called at startup before spawning worker threads.
            unsafe { std::env::set_var(k, v) };
        }
    }
}

pub fn config_path() -> PathBuf {
    if let Ok(p) = std::env::var("AISURA_CONFIG_PATH") {
        return PathBuf::from(p);
    }
    data_dir().join("config.json")
}

pub fn default_models_dir() -> PathBuf {
    if let Ok(p) = std::env::var("MONARCH_MODELS_DIR").or_else(|_| std::env::var("AISURA_MODELS_DIR")) {
        return PathBuf::from(p);
    }
    dirs::home_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join("Models")
}

pub fn load_config() -> AisuraConfig {
    let path = config_path();
    fs::read_to_string(path)
        .ok()
        .and_then(|raw| serde_json::from_str(&raw).ok())
        .unwrap_or_default()
}

pub fn save_config(last_model: Option<&str>, rag_enabled: Option<bool>) {
    let path = config_path();
    let mut cfg = load_config();
    if let Some(m) = last_model {
        cfg.last_model = Some(m.to_string());
    }
    if let Some(r) = rag_enabled {
        cfg.rag_enabled = Some(r);
    }
    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    if let Ok(json) = serde_json::to_string_pretty(&cfg) {
        let _ = fs::write(path, json);
    }
}

pub fn save_mode(mode: &str) {
    let path = config_path();
    let mut cfg = load_config();
    cfg.mode = Some(mode.to_string());
    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    if let Ok(json) = serde_json::to_string_pretty(&cfg) {
        let _ = fs::write(path, json);
    }
}

pub fn save_scanned_ggufs(paths: &[PathBuf]) {
    let path = config_path();
    let mut cfg = load_config();
    cfg.scanned_ggufs = paths
        .iter()
        .map(|p| p.to_string_lossy().into_owned())
        .collect();
    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    if let Ok(json) = serde_json::to_string_pretty(&cfg) {
        let _ = fs::write(path, json);
    }
}

fn is_usable_gguf(p: &Path) -> bool {
    let ext_ok = p
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.eq_ignore_ascii_case("gguf"))
        .unwrap_or(false);
    if !ext_ok {
        return false;
    }
    let low = p
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    !low.contains("mmproj")
        && !low.contains("embed")
        && !low.starts_with("downloading_")
}

const SCAN_SKIP_DIRS: &[&str] = &[
    ".git", ".venv", "venv", "node_modules", "__pycache__", "target", ".cargo", ".rustup",
    ".npm", ".gradle", ".m2", ".Trash", "proc", "sys", "dev", "run",
];

fn walk_ggufs_in(root: &Path, seen: &mut HashSet<PathBuf>, out: &mut Vec<PathBuf>) {
    if !root.exists() {
        return;
    }
    for entry in WalkDir::new(root)
        .follow_links(false)
        .into_iter()
        .filter_entry(|e| {
            if e.file_type().is_dir() {
                let name = e.file_name().to_str().unwrap_or("");
                !SCAN_SKIP_DIRS.contains(&name)
            } else {
                true
            }
        })
        .filter_map(|e| e.ok())
    {
        if entry.file_type().is_file() {
            let p = entry.into_path();
            if is_usable_gguf(&p) {
                let canon = fs::canonicalize(&p).unwrap_or(p);
                if seen.insert(canon.clone()) {
                    out.push(canon);
                }
            }
        }
    }
}

pub fn scan_pc_ggufs(custom_root: Option<&Path>) -> Vec<PathBuf> {
    let mut roots: Vec<PathBuf> = Vec::new();
    if let Some(r) = custom_root {
        roots.push(r.to_path_buf());
    } else {
        roots.push(default_models_dir());
        if let Some(home) = dirs::home_dir() {
            roots.push(home);
        }
        for sys_root in ["/mnt", "/media", "/run/media", "/opt", "/var/lib/ollama"] {
            let p = PathBuf::from(sys_root);
            if p.exists() {
                roots.push(p);
            }
        }
    }

    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for r in roots {
        walk_ggufs_in(&r, &mut seen, &mut out);
    }
    out.sort_by(|a, b| {
        let an = a.file_name().and_then(|s| s.to_str()).unwrap_or("").to_lowercase();
        let bn = b.file_name().and_then(|s| s.to_str()).unwrap_or("").to_lowercase();
        an.cmp(&bn)
    });
    if custom_root.is_none() {
        save_scanned_ggufs(&out);
    } else {
        let mut merged = load_config()
            .scanned_ggufs
            .into_iter()
            .map(PathBuf::from)
            .filter(|p| p.is_file())
            .collect::<Vec<_>>();
        for p in &out {
            if !merged.contains(p) {
                merged.push(p.clone());
            }
        }
        save_scanned_ggufs(&merged);
    }
    out
}

pub fn find_local_ggufs(models_dir: &Path) -> Vec<PathBuf> {
    let mut seen = HashSet::new();
    let mut files = Vec::new();
    walk_ggufs_in(models_dir, &mut seen, &mut files);
    for saved in load_config().scanned_ggufs {
        let p = PathBuf::from(saved);
        if p.is_file() && is_usable_gguf(&p) {
            let canon = fs::canonicalize(&p).unwrap_or(p);
            if seen.insert(canon.clone()) {
                files.push(canon);
            }
        }
    }
    files.sort_by(|a, b| {
        let an = a.file_name().and_then(|s| s.to_str()).unwrap_or("").to_lowercase();
        let bn = b.file_name().and_then(|s| s.to_str()).unwrap_or("").to_lowercase();
        an.cmp(&bn)
    });
    files
}

pub fn detect_vram_gb() -> Option<f64> {
    let drm = Path::new("/sys/class/drm");
    if let Ok(entries) = fs::read_dir(drm) {
        for entry in entries.flatten() {
            let path = entry.path().join("device/mem_info_vram_total");
            if let Ok(raw) = fs::read_to_string(path)
                && let Ok(bytes) = raw.trim().parse::<u64>()
                && bytes > 0
            {
                return Some(bytes as f64 / (1024.0 * 1024.0 * 1024.0));
            }
        }
    }
    None
}

pub fn detect_free_vram_gb() -> Option<f64> {
    let drm = Path::new("/sys/class/drm");
    if let Ok(entries) = fs::read_dir(drm) {
        for entry in entries.flatten() {
            let dev = entry.path().join("device");
            let total_path = dev.join("mem_info_vram_total");
            if let Ok(raw_total) = fs::read_to_string(&total_path)
                && let Ok(total_bytes) = raw_total.trim().parse::<u64>()
                && total_bytes > 0
            {
                let used_bytes = fs::read_to_string(dev.join("mem_info_vram_used"))
                    .ok()
                    .and_then(|s| s.trim().parse::<u64>().ok())
                    .unwrap_or(0);
                let free_bytes = total_bytes.saturating_sub(used_bytes);
                return Some(free_bytes as f64 / (1024.0 * 1024.0 * 1024.0));
            }
        }
    }
    if let Ok(out) = Command::new("nvidia-smi")
        .args(["--query-gpu=memory.free", "--format=csv,noheader,nounits"])
        .output()
        && out.status.success()
        && let Ok(s) = String::from_utf8(out.stdout)
        && let Some(first) = s.lines().next()
        && let Ok(mb) = first.trim().parse::<f64>()
        && mb > 0.0
    {
        return Some(mb / 1024.0);
    }
    detect_vram_gb()
}

pub fn parse_rebar_from_resource(raw: &str) -> Option<(bool, f64)> {
    let mut max_bytes: u64 = 0;
    for line in raw.lines() {
        let mut parts = line.split_whitespace();
        let (Some(s_hex), Some(e_hex), Some(f_hex)) = (parts.next(), parts.next(), parts.next()) else {
            continue;
        };
        let Ok(start) = u64::from_str_radix(s_hex.trim_start_matches("0x"), 16) else {
            continue;
        };
        let Ok(end) = u64::from_str_radix(e_hex.trim_start_matches("0x"), 16) else {
            continue;
        };
        let Ok(flags) = u64::from_str_radix(f_hex.trim_start_matches("0x"), 16) else {
            continue;
        };
        // Ignore I/O ports (0x100) and empty slots; look at memory BARs (0x200).
        if start > 0 && end >= start && (flags & 0x200) != 0 {
            let size = end.saturating_sub(start).saturating_add(1);
            max_bytes = max_bytes.max(size);
        }
    }
    if max_bytes == 0 {
        return None;
    }
    let gb = max_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
    Some((max_bytes >= 512 * 1024 * 1024, gb))
}

pub fn detect_rebar() -> Option<(bool, f64)> {
    let drm = Path::new("/sys/class/drm");
    let entries = fs::read_dir(drm).ok()?;
    for entry in entries.flatten() {
        let res_path = entry.path().join("device/resource");
        if let Ok(raw) = fs::read_to_string(res_path)
            && let Some(res) = parse_rebar_from_resource(&raw)
        {
            return Some(res);
        }
    }
    None
}

pub fn detect_free_ram_gb() -> Option<f64> {
    let raw = fs::read_to_string("/proc/meminfo").ok()?;
    for line in raw.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            let kb_str = rest.split_whitespace().next()?;
            if let Ok(kb) = kb_str.parse::<f64>()
                && kb > 0.0
            {
                return Some(kb / (1024.0 * 1024.0));
            }
        }
    }
    None
}

fn tool_score(name: &str) -> i32 {
    let low = name.to_lowercase();
    if low.contains("gemma-4-12b-it") {
        95
    } else if low.contains("qwen3.5-9b") || low.contains("qwen3.5") {
        92
    } else if low.contains("meta-llama-3.1-8b") {
        88
    } else if low.contains("qwen2.5-coder-7b") {
        82
    } else if low.contains("deepseek-r1-distill") {
        55
    } else {
        70
    }
}

pub fn rank_ggufs(models: &[PathBuf], vram_gb: Option<f64>, ctx_size: usize) -> Vec<PathBuf> {
    let vram_budget = vram_gb.unwrap_or(0.0) - 1.0;
    let ram_budget = detect_free_ram_gb().unwrap_or(0.0) - 2.0;
    let hybrid_budget = vram_budget.max(0.0) + ram_budget.max(0.0);
    let kv_est_gb = ((ctx_size as f64 / 16384.0) * 1.5).max(0.8);

    let mut scored: Vec<(u8, i32, u64, PathBuf)> = models
        .iter()
        .map(|p| {
            let bytes = fs::metadata(p).map(|m| m.len()).unwrap_or(0);
            let size_gb = bytes as f64 / (1024.0 * 1024.0 * 1024.0);
            let need = size_gb + kv_est_gb;
            let fits = if vram_gb.is_some() && need <= vram_budget {
                2
            } else if need <= hybrid_budget {
                1
            } else {
                0
            };
            let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
            (fits, tool_score(name), bytes, p.clone())
        })
        .collect();

    scored.sort_by(|a, b| b.0.cmp(&a.0).then(b.1.cmp(&a.1)).then(b.2.cmp(&a.2)));
    scored.into_iter().map(|t| t.3).collect()
}

fn estimate_kv_gb_per_1k(model_gb: f64, model_name: &str) -> f64 {
    let low = model_name.to_ascii_lowercase();
    if low.contains("1b") || low.contains("2b") || low.contains("3b") || model_gb <= 3.5 {
        0.04
    } else if low.contains("7b") || low.contains("8b") || low.contains("9b") || model_gb <= 6.5 {
        0.065
    } else if low.contains("12b") || low.contains("14b") || model_gb <= 10.5 {
        0.095
    } else {
        0.16
    }
}

pub fn calculate_safe_context_from_resources(
    gguf_path: Option<&Path>,
    free_vram_gb: Option<f64>,
    free_ram_gb: Option<f64>,
) -> usize {
    let model_gb = gguf_path
        .and_then(|p| fs::metadata(p).ok())
        .map(|m| m.len() as f64 / (1024.0 * 1024.0 * 1024.0))
        .unwrap_or(6.5);
    let model_name = gguf_path
        .and_then(|p| p.file_name())
        .and_then(|s| s.to_str())
        .unwrap_or("");
    let kv_per_1k = estimate_kv_gb_per_1k(model_gb, model_name);

    let (usable_gb, max_cap) = if let Some(vram) = free_vram_gb
        && vram >= model_gb + 1.0
    {
        (vram - model_gb - 1.0, 65536usize)
    } else if let Some(ram) = free_ram_gb {
        let total_free = free_vram_gb.unwrap_or(0.0) + (ram - 2.5).max(0.0);
        (total_free - model_gb - 1.5, 32768usize)
    } else {
        let vram = free_vram_gb.unwrap_or(12.0);
        (vram - model_gb - 1.5, 65536usize)
    };

    if usable_gb <= 0.3 {
        return 4096;
    }
    let raw_ctx = ((usable_gb / kv_per_1k) * 1024.0) as usize;
    let clamped = raw_ctx.clamp(4096, max_cap);
    (clamped / 1024) * 1024
}

pub fn calculate_safe_context(gguf_path: Option<&Path>, vram_gb: Option<f64>) -> usize {
    calculate_safe_context_from_resources(gguf_path, vram_gb, detect_free_ram_gb())
}

fn estimate_total_layers(model_gb: f64, model_name: &str) -> i32 {
    let low = model_name.to_ascii_lowercase();
    if low.contains("1b") || low.contains("2b") || low.contains("3b") || model_gb <= 3.5 {
        28
    } else if low.contains("7b") || low.contains("8b") || low.contains("9b") || model_gb <= 6.5 {
        32
    } else if low.contains("12b") || low.contains("14b") || model_gb <= 10.5 {
        40
    } else {
        64
    }
}

pub fn calculate_hybrid_gpu_layers_from_resources(
    gguf_path: Option<&Path>,
    free_vram_gb: Option<f64>,
    ctx_size: usize,
) -> i32 {
    let Some(vram) = free_vram_gb else {
        return 0;
    };
    let model_gb = gguf_path
        .and_then(|p| fs::metadata(p).ok())
        .map(|m| m.len() as f64 / (1024.0 * 1024.0 * 1024.0))
        .unwrap_or(6.5);
    let model_name = gguf_path
        .and_then(|p| p.file_name())
        .and_then(|s| s.to_str())
        .unwrap_or("");
    let kv_gb = (ctx_size as f64 / 1024.0) * estimate_kv_gb_per_1k(model_gb, model_name);
    let headroom = 1.0;

    if vram >= model_gb + kv_gb + headroom {
        return 99;
    }
    let vram_for_weights = (vram - kv_gb - headroom).max(0.0);
    if vram_for_weights <= 0.25 {
        return 0;
    }
    let total_layers = estimate_total_layers(model_gb, model_name);
    let ratio = (vram_for_weights / model_gb).clamp(0.0, 1.0);
    ((ratio * total_layers as f64).floor() as i32).clamp(0, total_layers)
}

pub fn calculate_hybrid_gpu_layers(gguf_path: Option<&Path>, ctx_size: usize) -> i32 {
    calculate_hybrid_gpu_layers_from_resources(gguf_path, detect_free_vram_gb(), ctx_size)
}

pub fn pick_default_gguf(
    models: &[PathBuf],
    requested: Option<&str>,
    ctx_size: usize,
) -> Option<PathBuf> {
    let cfg = load_config();
    let target = requested.map(str::to_string).or(cfg.last_model);
    if let Some(t) = target {
        let p = PathBuf::from(&t);
        if p.is_file() {
            return Some(p);
        }
        let needle = t.to_lowercase();
        for m in models {
            let m_str = m.to_string_lossy().to_lowercase();
            let m_name = m
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_lowercase();
            if m_name.contains(&needle) || m_str.contains(&needle) {
                return Some(m.clone());
            }
        }
    }
    rank_ggufs(models, detect_vram_gb(), ctx_size)
        .into_iter()
        .next()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreferredRuntime {
    Auto,
    Vllm,
    LlamaServer,
}

impl PreferredRuntime {
    pub fn from_str(s: &str) -> Self {
        match s.trim().to_lowercase().as_str() {
            "vllm" | "uv-vllm" | "uv" => Self::Vllm,
            "llama" | "llama-server" | "llamacpp" => Self::LlamaServer,
            _ => Self::Auto,
        }
    }
}

pub struct ManagedLlamaServer {
    pub port: u16,
    pub ctx_size: usize,
    pub gpu_layers: i32,
    pub proc: Option<Child>,
    pub model_path: Option<PathBuf>,
}

impl ManagedLlamaServer {
    pub fn new(port: u16, ctx_size: usize, gpu_layers: i32) -> Self {
        Self {
            port,
            ctx_size,
            gpu_layers,
            proc: None,
            model_path: None,
        }
    }

    pub fn base_url(&self) -> String {
        format!("http://127.0.0.1:{}/v1", self.port)
    }

    pub async fn start_with_runtime(
        &mut self,
        model_path: &Path,
        runtime: PreferredRuntime,
        timeout_s: u64,
    ) -> Result<String, String> {
        if matches!(runtime, PreferredRuntime::Vllm | PreferredRuntime::Auto)
            && let Some(url) = self.try_start_uv_vllm(model_path, 60).await
        {
            return Ok(url);
        }
        self.start(model_path, timeout_s).await
    }

    fn find_vllm_bin() -> Option<PathBuf> {
        if let Ok(custom) = std::env::var("MONARCH_VLLM_BIN") {
            let p = PathBuf::from(custom.trim());
            if p.is_file() {
                return Some(p);
            }
        }
        if let Ok(out) = Command::new("which").arg("vllm").output()
            && out.status.success()
            && let Ok(s) = String::from_utf8(out.stdout)
        {
            let p = PathBuf::from(s.trim());
            if p.is_file() {
                return Some(p);
            }
        }
        let mut candidates = Vec::new();
        if let Some(home) = dirs::home_dir() {
            candidates.push(home.join(".local/share/uv/tools/vllm/bin/vllm"));
            candidates.push(home.join(".local/bin/vllm"));
        }
        candidates.push(PathBuf::from(".venv/bin/vllm"));
        candidates.into_iter().find(|p| p.is_file())
    }

    async fn try_start_uv_vllm(&mut self, model_path: &Path, timeout_s: u64) -> Option<String> {
        let exe = Self::find_vllm_bin()?;
        let args: Vec<String> = vec![
            "serve".into(),
            model_path.to_string_lossy().into_owned(),
            "--host".into(),
            "127.0.0.1".into(),
            "--port".into(),
            "8000".into(),
            "--max-model-len".into(),
            self.ctx_size.to_string(),
        ];

        let log_file = fs::File::create(VLLM_LOG).ok()?;
        let log_err = log_file.try_clone().ok()?;
        let child = Command::new(exe)
            .args(&args)
            .stdout(Stdio::from(log_file))
            .stderr(Stdio::from(log_err))
            .spawn()
            .ok()?;

        self.proc = Some(child);
        self.model_path = Some(model_path.to_path_buf());

        let vllm_base = "http://127.0.0.1:8000/v1".to_string();
        let client = reqwest::Client::builder()
            .timeout(Duration::from_millis(1200))
            .build()
            .ok()?;
        let models_url = format!("{vllm_base}/models");
        let deadline = Instant::now() + Duration::from_secs(timeout_s);
        while Instant::now() < deadline {
            if let Some(child) = &mut self.proc
                && let Ok(Some(_)) = child.try_wait()
            {
                self.proc = None;
                return None;
            }
            if let Ok(resp) = client.get(&models_url).send().await
                && resp.status().is_success()
            {
                return Some(vllm_base);
            }
            tokio::time::sleep(Duration::from_millis(400)).await;
        }
        self.stop();
        None
    }

    pub async fn start_fixed_layers(
        &mut self,
        model_path: &Path,
        timeout_s: u64,
    ) -> Result<String, String> {
        let fixed = self.gpu_layers;
        let res = self.start_inner(model_path, timeout_s, Some(fixed)).await;
        res
    }

    pub async fn start(&mut self, model_path: &Path, timeout_s: u64) -> Result<String, String> {
        self.start_inner(model_path, timeout_s, None).await
    }

    async fn start_inner(
        &mut self,
        model_path: &Path,
        timeout_s: u64,
        forced_layers: Option<i32>,
    ) -> Result<String, String> {
        self.stop();
        let mem_cfg = if forced_layers.is_none() {
            find_mem_config(model_path)
        } else {
            None
        };
        self.gpu_layers = forced_layers.unwrap_or_else(|| {
            mem_cfg
                .as_ref()
                .map(|c| c.gpu_layers)
                .unwrap_or_else(|| calculate_hybrid_gpu_layers(Some(model_path), self.ctx_size))
        });

        let threads = std::thread::available_parallelism()
            .map(|n| n.get().min(8))
            .unwrap_or(8);

        let base_args = vec![
            "-m".to_string(),
            model_path.to_string_lossy().into_owned(),
            "--host".to_string(),
            "127.0.0.1".to_string(),
            "--port".to_string(),
            self.port.to_string(),
            "-c".to_string(),
            self.ctx_size.to_string(),
            "-ngl".to_string(),
            self.gpu_layers.to_string(),
            "-t".to_string(),
            threads.to_string(),
            "--jinja".to_string(),
        ];
        let mut opt_args = base_args.clone();
        let kv = mem_cfg
            .as_ref()
            .map(|c| c.kv_cache_type.as_str())
            .unwrap_or("q8_0");
        if mem_cfg.as_ref().is_none_or(|c| c.flash_attn) {
            opt_args.extend(["-fa", "on", "-ctk", kv, "-ctv", kv].map(str::to_string));
        } else {
            opt_args.extend(["-ctk", kv, "-ctv", kv].map(str::to_string));
        }
        if mem_cfg.as_ref().map(|c| c.no_mmap).unwrap_or(self.gpu_layers < 99) {
            opt_args.push("--no-mmap".to_string());
        }

        let client = reqwest::Client::builder()
            .timeout(Duration::from_millis(1200))
            .build()
            .map_err(|e| e.to_string())?;
        let models_url = format!("{}/models", self.base_url());

        let mut last_err = String::new();
        for args in [opt_args, base_args] {
            let log_file = fs::File::create(SERVER_LOG)
                .map_err(|e| format!("Failed to open {SERVER_LOG}: {e}"))?;
            let log_err = log_file.try_clone().map_err(|e| e.to_string())?;

            let child = Command::new("llama-server")
                .args(&args)
                .stdout(Stdio::from(log_file))
                .stderr(Stdio::from(log_err))
                .spawn()
                .map_err(|e| {
                    format!(
                        "Failed to start llama-server ({e}). Install with: sudo pacman -S llama-cpp ggml-vulkan"
                    )
                })?;

            self.proc = Some(child);
            self.model_path = Some(model_path.to_path_buf());

            let deadline = Instant::now() + Duration::from_secs(timeout_s);
            let mut exited_early = false;
            while Instant::now() < deadline {
                if let Some(child) = &mut self.proc
                    && let Ok(Some(status)) = child.try_wait()
                {
                    let tail = fs::read_to_string(SERVER_LOG).unwrap_or_default();
                    let tail_slice = tail
                        .chars()
                        .rev()
                        .take(500)
                        .collect::<String>()
                        .chars()
                        .rev()
                        .collect::<String>();
                    self.proc = None;
                    last_err = format!("llama-server exited early ({status}):\n{tail_slice}");
                    exited_early = true;
                    break;
                }
                if let Ok(resp) = client.get(&models_url).send().await
                    && resp.status().is_success()
                {
                    return Ok(self.base_url());
                }
                tokio::time::sleep(Duration::from_millis(350)).await;
            }

            if !exited_early {
                self.stop();
                return Err(format!(
                    "Timed out waiting for llama-server to load {}. Check {SERVER_LOG}",
                    model_path.display()
                ));
            }
        }
        Err(last_err)
    }

    pub fn stop(&mut self) {
        if let Some(mut child) = self.proc.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
        self.model_path = None;
    }
}

impl Drop for ManagedLlamaServer {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filters_mmproj_and_partial_ggufs() {
        assert!(!is_usable_gguf(Path::new("mmproj-model-f16.gguf")));
        assert!(!is_usable_gguf(Path::new("Huihui-Qwen3.5-9B-abliterated.mmproj-f16.gguf")));
        assert!(!is_usable_gguf(Path::new("nomic-embed-text-v1.5.Q4_K_M.gguf")));
        assert!(!is_usable_gguf(Path::new("downloading_qwen.gguf")));
        assert!(is_usable_gguf(Path::new("gemma-4-12B-it-QAT-Q4_0.gguf")));
    }

    #[test]
    fn calculates_safe_context_from_free_resources() {
        let low = calculate_safe_context_from_resources(None, Some(6.0), Some(4.0));
        assert_eq!(low, 4096);
        let high = calculate_safe_context_from_resources(None, Some(24.0), Some(32.0));
        assert_eq!(high, 65536);
        let mid = calculate_safe_context_from_resources(None, Some(10.0), Some(16.0));
        assert!(mid >= 16384 && mid <= 65536);
    }

    #[test]
    fn calculates_hybrid_vram_ram_gpu_layers() {
        assert_eq!(calculate_hybrid_gpu_layers_from_resources(None, None, 16384), 0);
        assert_eq!(calculate_hybrid_gpu_layers_from_resources(None, Some(16.0), 16384), 99);
        let partial = calculate_hybrid_gpu_layers_from_resources(None, Some(5.0), 8192);
        assert!(partial > 0 && partial < 99);
    }

    #[test]
    fn parses_rebar_from_pci_resource() {
        let on_raw = "0x000000f800000000 0x000000fbffffffff 0x000000000014220c\n";
        let (on, gb) = parse_rebar_from_resource(on_raw).unwrap();
        assert!(on);
        assert!((gb - 16.0).abs() < 0.01);

        let off_raw = "0x000000e000000000 0x000000e00fffffff 0x000000000014220c\n";
        let (off, gb2) = parse_rebar_from_resource(off_raw).unwrap();
        assert!(!off);
        assert!((gb2 - 0.25).abs() < 0.01);
    }

    #[test]
    fn generates_mem_configs_for_detected_models() {
        let models = vec![
            PathBuf::from("/tmp/gemma-4-12B-it-Q4_0.gguf"),
            PathBuf::from("/tmp/qwen2.5-coder-7b-q4_k_m.gguf"),
        ];
        let cfgs = generate_mem_configs_for_models(&models, Some(11.5), Some(12.0));
        assert_eq!(cfgs.len(), 2);
        assert!(cfgs[0].ctx_size >= 4096);
        assert_eq!(cfgs[0].gpu_layers, 99);
    }
}
