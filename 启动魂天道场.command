#!/bin/bash
set -eu
cd "$(dirname "$0")"

if [[ ! -x .venv/bin/python ]]; then
    echo "请先按 README.md 的 macOS 步骤创建 Python 3.12 虚拟环境。" >&2
    exit 1
fi

.venv/bin/python auto_update.py
.venv/bin/python -m backend.ai.macos
exec .venv/bin/python -m backend --open
