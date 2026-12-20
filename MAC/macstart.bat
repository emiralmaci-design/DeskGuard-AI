#!/bin/zsh
cd "$(dirname "$0")" || exit 1
if [[ -x ".venv/bin/python" ]]; then
  ".venv/bin/python" macmain.py --mode screen --timeout 3
else
  python3 macmain.py --mode screen --timeout 3
fi
