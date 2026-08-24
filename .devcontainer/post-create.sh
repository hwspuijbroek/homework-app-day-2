#!/usr/bin/env bash
# Provisions the dev container: Databricks CLI, Python deps, Databricks AI Dev Kit.
set -euo pipefail

log() { printf '\n\033[1;34m==> %s\033[0m\n' "$1"; }

log "Installing Databricks CLI"
if ! command -v databricks >/dev/null 2>&1; then
  curl -fsSL https://raw.githubusercontent.com/databricks/setup-cli/main/install.sh | sudo sh
fi
databricks --version

log "Installing Python dependencies (CPU-only torch)"
pip install --upgrade pip
# Pull torch from the CPU wheel index first; the default PyPI wheel bundles CUDA (~2.5GB).
pip install --index-url https://download.pytorch.org/whl/cpu torch
pip install -r requirements.txt

log "Installing Claude Code CLI"
# Required on PATH: 'databricks aitools install' shells out to 'claude' to
# register the databricks plugin.
npm install -g @anthropic-ai/claude-code
claude --version

log "Installing Databricks AI Dev Kit"
# Non-interactive, project-scoped install of all skills for Claude Code.
bash <(curl -sL https://raw.githubusercontent.com/databricks-solutions/ai-dev-kit/main/install.sh) \
  --tools claude \
  --skills-profile all \
  --yes

log "Done. Run 'databricks auth login --host <workspace-url>' to authenticate."
