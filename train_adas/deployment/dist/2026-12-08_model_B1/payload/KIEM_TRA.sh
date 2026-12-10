#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
PYTHON_BIN="${PYTHON_BIN:-/home/phuong/Khoa_da2/yolop_pi/.venv/bin/python}"
if [[ ! -x "$PYTHON_BIN" ]]; then
  echo 'Khong tim thay Python. Chay: PYTHON_BIN=/duong/dan/python bash KIEM_TRA.sh' >&2
  exit 1
fi
exec "$PYTHON_BIN" verify_package.py "$@"
