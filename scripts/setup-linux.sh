#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
python_bin="${ASCHAMMELI_PYTHON:-python3}"
"$python_bin" - <<'PY'
import sys
if sys.version_info < (3, 12):
    raise SystemExit('Aschammeli needs Python 3.12 or newer. Set ASCHAMMELI_PYTHON to its executable.')
try:
    import tkinter
except ImportError:
    print('The desktop viewer needs Python Tk bindings (Debian/Ubuntu: python3-tk).', file=sys.stderr)
PY
"$python_bin" -m venv "$project_dir/.venv"
"$project_dir/.venv/bin/python" -m pip install -r "$project_dir/requirements.txt"
"$project_dir/.venv/bin/python" "$project_dir/aschammeli.py" --version
printf '%s\n' 'Setup complete. Start with: bash launch.sh'
