#!/usr/bin/env bash
# PreToolUse hook: blocks destructive git commands issued by Claude via Bash.
cmd=$(jq -r '.tool_input.command // empty')

patterns=(
  'git[[:space:]]+push'
  'git[[:space:]]+reset[[:space:]]+.*--hard'
  'git[[:space:]]+clean[[:space:]]+.*-[a-zA-Z]*f'
  'git[[:space:]]+branch[[:space:]]+.*-D'
  'git[[:space:]]+checkout[[:space:]]+(.*[[:space:]])?\.([[:space:]]|$)'
  'git[[:space:]]+checkout[[:space:]]+.*--[[:space:]]'
  'git[[:space:]]+restore[[:space:]]+'
  'git[[:space:]]+stash[[:space:]]+(drop|clear)'
  'git[[:space:]]+rebase'
  'git[[:space:]]+filter-branch'
  'git[[:space:]]+reflog[[:space:]]+(expire|delete)'
  'git[[:space:]]+update-ref[[:space:]]+-d'
  'git[[:space:]]+gc[[:space:]]+.*--prune'
)

for p in "${patterns[@]}"; do
  if [[ "$cmd" =~ $p ]]; then
    echo "BLOCKED by git guardrails: '$cmd' matches a destructive git pattern ($p). Ask the user to run it themselves if it is really needed." >&2
    exit 2
  fi
done
exit 0
