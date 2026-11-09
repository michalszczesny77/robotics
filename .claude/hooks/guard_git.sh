#!/usr/bin/env bash
cmd=$(jq -r '.tool_input.command // empty')
cd "$CLAUDE_PROJECT_DIR" || exit 0

SECRETS='(^|/)(\.env(\..*)?|.*\.pem|.*\.key|id_rsa.*|id_ed25519.*|credentials.*\.json|secrets?\..*|\.netrc|settings\.local\.json)$'

block() { echo "Blocked: $1" >&2; exit 2; }

while IFS= read -r seg; do
  [[ "$seg" =~ ^[[:space:]]*git([[:space:]]+-C[[:space:]]+[^[:space:]]+)?[[:space:]]+add([[:space:]]|$) ]] || continue
  [[ "$seg" =~ [[:space:]](-f|--force)([[:space:]]|$) ]] && block "git add --force is not allowed (bypasses .gitignore)."
  for word in $seg; do
    [[ "$word" =~ $SECRETS ]] && block "private file must never be staged: $word"
  done
done < <(printf '%s\n' "$cmd" | sed -E 's/(&&|\|\||;|\|)/\n/g')

if [[ "$cmd" =~ git[[:space:]].*(commit|push) ]]; then
  staged=$(git diff --cached --name-only 2>/dev/null | grep -E "$SECRETS" || true)
  [[ -n "$staged" ]] && block "private files staged: $staged. Run: git restore --staged <file>"
fi
exit 0
