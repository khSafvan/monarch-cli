# Monarch CLI (`arise`)

Fast Rust terminal coding agent for local LLMs.

```text
  _   ,_,   _
 / `'=) (='` \
/.-.-.\ /.-.-.\
`      "      `
```

## Install / Update

```bash
git clone https://github.com/khSafvan/monarch-cli.git && cd monarch-cli && ./install.sh
```

Update:

```bash
./install.sh --update
```

Installs `arise` to `~/.local/bin/arise` (override: `MONARCH_BIN_DIR`).

## Uninstall

```bash
./uninstall.sh          # remove binary
./uninstall.sh --purge  # remove binary + ~/.local/share/aisura
```

## First Run

```bash
arise
```

- `/scan` finds `.gguf` models across your machine (or run `vllm`, `Ollama`, `LM Studio`).
- `/kb add <path>` indexes docs/code into local SQLite FTS5 RAG.
- `Shift+Tab` cycles modes (`chat`, `research`, `plan`, `code`, `organize`, `auto`).

## CLI

| Command | Action |
| :--- | :--- |
| `arise` | Start TUI |
| `arise <persona>` | Start with persona preset |
| `arise -c` | Resume latest session in current dir |
| `arise -r` | Open session picker on start |
| `arise -p "<prompt>"` | Single-turn print mode |
| `arise list models\|modes\|personas` | List models, modes, or personas |

## Personas

Built-ins: `monarch` (`chat`), `igris` (`code`), `beru` (`research`), `architect` (`plan`), `scribe` (`organize`).

Create a custom persona:

```bash
arise persona create rust-knight \
  --model gemma-4 --mode code --base igris \
  --prompt "Prefer zero-copy slices. Run cargo test after edits."
```

Summon with `arise rust-knight` or switch live via `/persona`.

## Keys

| Key | Action |
| :--- | :--- |
| `Ctrl+K` / `Ctrl+P` | Command palette |
| `Ctrl+O` | Model picker |
| `Ctrl+R` | Session picker |
| `Ctrl+Y` | Copy last reply |
| `Shift+Tab` | Cycle mode |
| `Shift+Enter` / `Alt+Enter` | Newline |
| `Ctrl+A` / `Ctrl+E` | Line start / end |
| `Ctrl+Left` / `Ctrl+Right` | Word jump |
| `Ctrl+W` / `Ctrl+U` | Delete word / line |
| `Esc` | Close overlay / cancel / clear |
| `Ctrl+C` / `Ctrl+D` | Cancel or clear / quit |

## Env Vars

| Var | Default | Purpose |
| :--- | :--- | :--- |
| `MONARCH_RUNTIME` | `vllm` | `vllm`, `llama-server`, or `auto` |
| `MONARCH_MODELS_DIR` | `~/Models` | Default `.gguf` dir |
| `MONARCH_CTX_SIZE` | `16384` | Context size or `auto` |
| `LOCAL_LLM_BASE_URL` | *(auto)* | External OpenAI-compatible URL |
| `LOCAL_LLM_MODEL` | *(auto)* | Model override |
| `SEARXNG_URL` | *(unset)* | Self-hosted SearXNG URL |
