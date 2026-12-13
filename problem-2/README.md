# Problem 2: Linux Hardware Q&A Assistant (`hwqa`)

A local-first conversational assistant that inspects a Linux laptop's hardware through strictly allowlisted, read-only system probes and answers plain-language questions (and follow-ups) without guessing.

## Architecture

```
User Question (CLI)
   │
   ▼
[1. Assistant / Tool-Calling Loop]  (src/hwqa/llm.py)
   │  Local Ollama (/api/chat tools) -> Remote API (optional) -> Offline deterministic planner
   │
   ▼
[2. Typed Tool Dispatcher]          (src/hwqa/tools.py)
   │  Pydantic-validated schemas (extra="forbid"), session cache, rejects unknown tools
   │
   ▼
[3. Safe System Layer]              (src/hwqa/safety.py)
   ├── SafeCommandRunner: fixed command IDs only, shell=False, sanitized env (LC_ALL=C), 5s timeout
   ├── SafeSysfsReader:   allowlisted /proc, /sys, /etc/os-release paths, symlink & traversal checks
   ├── Redaction Guard:   scrubs serial numbers, UUIDs, and MAC addresses by default
   └── Audit Log:         records every command/file read, status, and duration
   │
   ▼
[4. Output Parsers & Fallbacks]     (src/hwqa/parsers.py, src/hwqa/inspector.py)
   └── Normalizes lscpu, /proc/meminfo, dmidecode, lsblk, lspci, /sys/bus/pci, /sys/class/power_supply
```

## Key Design Decisions

### 1. Safety & Command Execution (`src/hwqa/safety.py`, `src/hwqa/tools.py`)
- **No arbitrary shell execution**: `subprocess.run(..., shell=False)` is only invoked with immutable `(binary, fixed_args)` entries from `COMMAND_ALLOWLIST`. The LLM never supplies shell strings, paths, or custom flags.
- **Strict `/proc` and `/sys` allowlist**: `validate_virtual_path` restricts file reads to known read-only hardware paths (e.g. `/proc/cpuinfo`, `/proc/meminfo`, `/sys/class/dmi/id/*`, `/sys/block/*`, `/sys/class/power_supply/BAT*/*`, `/sys/bus/pci/devices/*`) and blocks `..`, null bytes, `/proc/*/environ`, `/proc/*/mem`, `/sys/firmware/efi/efivars`, and symlink escapes.
- **Session auditability**: Every probe is logged in `SafeSystemClient.audit_log` (viewable via `/audit` in the CLI or `--show-tools`).

### 2. Root Permissions (`dmidecode`)
Commands like `dmidecode -t memory` (needed for DIMM slot counts and motherboard max RAM) require root on most Linux distros.
- **Unprivileged first**: OS memory (`/proc/meminfo`), CPU (`lscpu` / `/proc/cpuinfo`), storage (`lsblk` / `/sys/block`), GPU (`lspci` / `/sys/bus/pci`), battery, network, and `/sys/class/dmi/id/*` board info run without root.
- **Explicit escalation policies (`--allow-sudo-prompt` or `HWQA_SUDO_POLICY`)**:
  - `nopasswd_only` (default): checks `sudo -n` if a scoped `sudoers` rule is configured, never hangs on a password prompt.
  - `prompt`: asks the user `[y/N]` before running `sudo` for that single read-only command.
  - `never`: stays unprivileged.
- When `dmidecode` is denied, `inspect_memory` returns `status="partial"` with a `PermissionGap` explaining what is known vs unknown and how to configure a scoped read-only `sudoers` entry:
  ```text
  <user> ALL=(root) NOPASSWD: /usr/sbin/dmidecode -t memory
  ```

### 3. Grounding & Anti-Hallucination
- System prompts forbid guessing hardware specs from memory or laptop model names.
- All units and upgrade math are computed deterministically in `src/hwqa/parsers.py` (`per_slot_max_gb`, `upgrade_headroom_gb`, `max_addable_stick_gb`).
- Missing tools, permission gaps, or out-of-scope questions (e.g. screen refresh rate, physical color, warranty) produce explicit `"I don't know"` responses stating what could not be inspected.

### 4. Distro & Hardware Portability
- **CPU**: `lscpu -J` -> plain-text `lscpu` -> `/proc/cpuinfo`
- **Storage**: `lsblk -J -b` (full columns) -> minimal `lsblk -J` -> `/sys/block/*` (also normalizes `"0"`/`"1"` vs `true`/`false` `ROTA` values across `util-linux` versions)
- **GPU**: `lspci -vmm -nn -k` (+ optional `nvidia-smi`) -> `/sys/bus/pci/devices/*` class `0x03*` fallback when `lspci` is absent
- **Memory**: `/proc/meminfo` (locale-independent) -> `free -b`, enriched with `dmidecode -t memory` when permitted

### 5. Privacy (Local-First)
- `auto` mode prefers a local **Ollama** instance (`OLLAMA_BASE_URL`, `OLLAMA_MODEL`), falling back to optional `OPENAI_API_KEY` / `GEMINI_API_KEY`, and finally to an offline deterministic planner with zero network calls.
- Serial numbers, hardware UUIDs, and MAC addresses are redacted (`[REDACTED]`) before entering the LLM context unless `--include-identifiers` is passed.

## Quickstart

```powershell
cd problem-2
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pip install --no-deps -e .
```

*(On Linux, use `.venv/bin/python` instead of `.venv\Scripts\python.exe`.)*

### Run Interactive CLI (Live Linux Host)
```bash
.venv/bin/python -m hwqa.cli --show-tools
```

### Run Interactive CLI with Demo Linux Snapshots (Works on Linux, Windows, macOS)
Available profiles in `src/hwqa/fixtures.py`: `ubuntu_thinkpad`, `restricted_root`, `minimal_distro`.
```powershell
.venv\Scripts\python.exe -m hwqa.cli --demo ubuntu_thinkpad --show-tools
```

Single-question mode:
```powershell
.venv\Scripts\python.exe -m hwqa.cli --demo ubuntu_thinkpad --ask "Can I add more RAM, and how much?"
```

### Run the Scripted Multi-Scenario Demo
```powershell
.venv\Scripts\python.exe scripts\demo.py
```

### Run Tests
```powershell
.venv\Scripts\python.exe -m pytest -v
```
