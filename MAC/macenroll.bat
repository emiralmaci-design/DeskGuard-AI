#!/bin/zsh
cd "$(dirname "$0")" || exit 1
if [[ -x ".venv/bin/python" ]]; then
  ".venv/bin/python" macmain.py --enroll --preview
else
  python3 macmain.py --enroll --preview
fi
