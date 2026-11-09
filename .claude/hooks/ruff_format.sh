#!/usr/bin/env bash
file=$(jq -r '.tool_input.file_path // empty')
[[ "$file" == *.py && -f "$file" ]] || exit 0
cd "$CLAUDE_PROJECT_DIR" || exit 0
uv run --quiet ruff format --quiet "$file" >/dev/null 2>&1
uv run --quiet ruff check --fix --quiet "$file" >/dev/null 2>&1
exit 0
