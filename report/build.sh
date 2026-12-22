#!/usr/bin/env bash
# Build report.pdf with Tectonic (XeTeX engine). Run scripts/05_export_results.py first.
set -euo pipefail
cd "$(dirname "$0")"
command -v tectonic >/dev/null || { echo "Install Tectonic first: brew install tectonic" >&2; exit 1; }
tectonic -X compile report.tex "$@"
echo "Built $(pwd)/report.pdf"
