# Linux Computer-Use (MCP Server & Antigravity Plugin)

[![CI](https://github.com/StefanRohringer/linux-computer-use/actions/workflows/ci.yml/badge.svg)](https://github.com/StefanRohringer/linux-computer-use/actions/workflows/ci.yml) [![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

<p align="center">
  <img src="assets/demo_dual_view.gif" width="100%" alt="Live X11 Dual-View Fovea demo: smooth-glide mouse, German UTF-8 XKB typing, and button click captured on Xvfb">
</p>
<p align="center"><sub>Captured live via <code>X11Controller.capture_dual_view()</code>, <code>glide_to()</code>, <code>click()</code>, and <code>type_text()</code> on a headless Xvfb display.</sub></p>

Standalone Linux X11 desktop control & Dual-View Vision engine (exported from **Open OS**), packaged as an **MCP (`Model Context Protocol`) server**, **Antigravity plugin**, **CLI**, and optional **local vision agent** (Ollama / `llama-server`).

## Features

- **Visible Smooth-Glide Mouse Control (`libXtst.so.6`)**: Uses a cubic ease-in-out curve (`3t² - 2t³`) so every cursor movement, click, double-click, drag, and wheel scroll glides visibly across the Linux desktop.
- **Native Layout-Aware XKB & German QWERTZ / UTF-8 Keyboard Engine (`libX11.so.6`)**: Queries active XKB key levels (`None`, `Shift`, `AltGr / ISO_Level3_Shift`, `Shift+AltGr`) plus dynamic scratch keycode remapping — types Umlauts (`äöüßÄÖÜ€`), code symbols (`@{}[]\|~`), and multi-key shortcuts (`ctrl+c`, `ctrl+shift+t`, `alt+Tab`, `Super_L`) without needing `xdotool`.
- **Dual-View Capture (Overview + 1:1 Fovea Magnifier)**: Direct `XGetImage` capture producing both a full-screen or single-window overview (with real screen-space coordinate ticks and cursor crosshair) and an unscaled `1:1` native-pixel Fovea crop for crisp button/text inspection.
- **Live Window Hitboxes & App Launching**: Lists all visible X11 desktop windows with exact `[x, y, w, h]` geometry via `wmctrl`, focuses windows by title/class/ID, and launches apps via `PATH` and FreeDesktop `.desktop` discovery.
- **Single-Turn Step Batching (`desktop_run_steps`)**: Chains focus, launch, mouse, keyboard, and wait steps in a single MCP tool call.
- **Optional Platonic `PRH1` Vision-JEPA (`DINOv2-S/14 Q8_0`)**: If `numpy`, `torch`, and a `platonic.bin` bundle are present, enables fast CUDA FP16 (or CPU FP32) `wait_change`/`wait_stable` reflexes and `16×16` spatial patch UI target localization (`jepa_remember_target`, `jepa_find_and_click`). All core X11 tools work **without** PyTorch or `platonic.bin`.
- **Top-Left `(0, 0)` Emergency Fail-Safe**: Moving the physical mouse into the top-left corner `(0, 0)` immediately aborts active automation.

## Requirements

- **OS / Display Server**: Linux with **X11** (`DISPLAY` + `libX11.so.6` + `libXtst.so.6`). *(Native Wayland sessions without X11/XWayland are not supported.)*
- **System packages** (Debian / Ubuntu):
  ```bash
  sudo apt update && sudo apt install -y wmctrl libx11-6 libxtst6 python3 python3-venv
  ```
- **Python**: Python 3.9+ with `mcp` and `Pillow` (`numpy` and `torch` are optional for Platonic JEPA Vision).

## Installation

```bash
git clone https://github.com/StefanRohringer/linux-computer-use.git
cd linux-computer-use

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# Or editable install (also provides `linux-cu`, `linux-cu-mcp`, `linux-cu-agent` CLI entrypoints):
# pip install -e .
```

*(Optional, for Platonic JEPA Vision only)*:
```bash
pip install -e ".[vision]"
# Place your PRH1 bundle at ./models/platonic.bin or set PLATONIC_BIN_PATH=/path/to/platonic.bin
```

## Antigravity Plugin Setup

Run the included installer script to install the plugin into `~/.gemini/config/plugins/linux-computer-use` and wire `mcp_config.json` to your local clone:

```bash
./install_plugin.sh
```

Then enable **Linux Computer-Use (Maus, Tastatur & Vision)** in Antigravity under **Plugins / Customizations**.

### Using with Any Other MCP Client

Point your MCP client's stdio server command to:
```text
/path/to/linux-computer-use/tools/mcp_antigravity.sh
```
The launcher automatically detects `./.venv/bin/python3` (or `$PYTHON_BIN` / system `python3`).

## Available MCP Tools

- `desktop_inspect` — Fast JPEG desktop or window (`window_query`) capture with real screen coordinates + optional `1:1` Fovea crop
- `desktop_run_steps` — Multi-step visible mouse, keyboard, app launch & JEPA reflex batch in 1 turn
- `mouse_move`, `mouse_click`, `mouse_drag`, `mouse_scroll`
- `keyboard_type`, `keyboard_hotkey`
- `window_list`, `window_focus`
- `app_launch`, `open_url`
- `jepa_remember_target`, `jepa_find_and_click`, `jepa_targets` *(optional, requires PyTorch + `platonic.bin`)*

## CLI Quickstart

```bash
python3 -m linux_cu.cli status
python3 -m linux_cu.cli windows
python3 -m linux_cu.cli inspect
python3 -m linux_cu.cli move 640 420
python3 -m linux_cu.cli click 640 420 --button left
python3 -m linux_cu.cli type "Hallo auf Linux! äöüß @ {}"
python3 -m linux_cu.cli hotkey "ctrl+l"
```

## Local Fast Mode (Ollama / `llama-server`)

Run a local multimodal model (such as `qwen3.5:9b` or `qwen3.5:4b` via Ollama or `llama-server` with `--mmproj`) directly against the same `linux-computer-use` MCP server:

```bash
# Option A: Ollama (auto-detected at http://127.0.0.1:11434)
ollama pull qwen3.5:9b
./tools/run_local_agent.sh --model qwen3.5:9b "Öffne den Taschenrechner und rechne 7*6"

# Option B: llama.cpp llama-server (auto-detected at http://127.0.0.1:8080/v1)
llama-server -m Qwen3.5-9B-Q4_K_M.gguf --mmproj mmproj-F16.gguf -ngl 99 --port 8080
./tools/run_local_agent.sh --url http://127.0.0.1:8080/v1 "Schau auf den Bildschirm und liste die offenen Fenster"

# Interactive chat mode (keeps MCP server warm across commands):
./tools/run_local_agent.sh --model qwen3.5:9b
```

## Safety & Fail-Safe

- **Desktop control warning**: This MCP server directly controls your real X11 mouse, keyboard, and applications. Only connect it to agents you trust.
- **Emergency stop**: Move your physical mouse cursor into the **top-left corner `(0, 0)`** to immediately raise `FailSafeTriggered` and abort automation.
- **URL restriction**: `open_url` only permits `http://` and `https://` URLs.

## License & Third-Party Notices

This project is licensed under the **MIT License** — see [LICENSE](LICENSE).

Runtime dependencies are installed separately by the user and are not vendored in this repository:
- [`mcp`](https://github.com/modelcontextprotocol/python-sdk) — MIT License
- [`Pillow`](https://python-pillow.org/) — MIT-CMU / HPND License
- [`wmctrl`](https://github.com/Conservatory/wmctrl) (invoked as external CLI subprocess) — GPL-2.0 License
- `libX11` / `libXtst` (system X.Org libraries loaded dynamically via `ctypes`) — MIT / X11 License
- Optional: [`NumPy`](https://numpy.org/) (BSD-3-Clause) and [`PyTorch`](https://pytorch.org/) (BSD-3-Clause)
- Optional: `models/platonic.bin` is **not** distributed in this repository.
