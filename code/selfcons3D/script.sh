#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
for i in 0.00 0.05 0.10 0.15 0.20 0.25; do
    python3 main.py "$i"
done
