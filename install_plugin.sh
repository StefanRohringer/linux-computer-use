#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PLUGIN_SRC="${REPO_DIR}/plugin"
TARGET_BASE="${GEMINI_CONFIG_DIR:-${HOME}/.gemini/config}/plugins"
TARGET_DIR="${TARGET_BASE}/linux-computer-use"

mkdir -p "${TARGET_DIR}"
cp -a "${PLUGIN_SRC}/." "${TARGET_DIR}/"

# Substitute __REPO_DIR__ safely using Python so special characters in paths never break JSON
python3 - "${TARGET_DIR}/mcp_config.json" "${REPO_DIR}" <<'PY'
import json
import os
import sys

cfg_path, repo_dir = sys.argv[1], sys.argv[2]
with open(cfg_path, "r", encoding="utf-8") as f:
    data = json.load(f)

data["mcpServers"]["linux-computer-use"]["command"] = os.path.join(
    repo_dir, "tools", "mcp_antigravity.sh"
)
with open(cfg_path, "w", encoding="utf-8") as f:
    json.dump(data, f, indent=2, ensure_ascii=False)
    f.write("\n")
PY

chmod +x "${REPO_DIR}/tools/mcp_antigravity.sh" "${REPO_DIR}/tools/run_local_agent.sh"

echo "Installed Antigravity plugin to: ${TARGET_DIR}"
echo "MCP server command configured to: ${REPO_DIR}/tools/mcp_antigravity.sh"
echo "Enable 'Linux Computer-Use' in Antigravity -> Plugins / Customizations."
