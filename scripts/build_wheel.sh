#!/usr/bin/env bash
# The package as it is published: the canvas is built into it, so installing needs no Node.
#   scripts/build_wheel.sh [out dir, default dist/]
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=$(realpath -m "${1:-dist}")
(cd web && pnpm install --frozen-lockfile --silent && pnpm exec vite build --outDir ../src/weightsmith/canvas --emptyOutDir >/dev/null)
# a clone keeps serving web/dist, so the copy must not outlive the build
trap 'rm -rf src/weightsmith/canvas' EXIT
uv build --package weightsmith-studio -o "$OUT"
python3 - "$OUT" <<'PY'
import sys, zipfile
from pathlib import Path
wheel = max(Path(sys.argv[1]).glob("weightsmith_studio-*.whl"), key=lambda p: p.stat().st_mtime)
names = zipfile.ZipFile(wheel).namelist()
for want in ("weightsmith/canvas/index.html", "weightsmith/schema/ir.schema.json", "weightsmith/codegen/templates/train.py"):
    assert want in names, f"{want} is missing from {wheel.name}"
print(f"{wheel} ({wheel.stat().st_size / 1e6:.1f} MB)")
PY
