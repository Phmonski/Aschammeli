#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ ! -x "$project_dir/.venv/bin/python" ]]; then
  echo "Run: bash scripts/setup-linux.sh" >&2
  exit 1
fi
cd "$project_dir"
exec "$project_dir/.venv/bin/python" "$project_dir/aschammeli.py" "$@"
