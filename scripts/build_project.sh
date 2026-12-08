#!/bin/bash
# Build the Canvas submission: refresh project/src, run the notebook, export HTML, zip.
# Needs project/data/ first (from `python src/export_sample.py` on HPC3, copied back).
#
#   bash scripts/build_project.sh        # -> project.zip in the repo root
set -euo pipefail
cd "$(dirname "$0")/.."

[[ -f project/data/probes.npz ]] || { echo "project/data/ is missing: run src/export_sample.py on HPC3 and copy outputs/project_data to project/data" >&2; exit 1; }

rm -rf project/src && mkdir project/src && cp src/*.py project/src/
find project -name .DS_Store -delete
rm -rf project/.ipynb_checkpoints project/src/__pycache__

start=$(date +%s)
(cd project && jupyter nbconvert --to notebook --execute project.ipynb --inplace && jupyter nbconvert --to html project.ipynb)
echo "notebook ran in $(( $(date +%s) - start )) s (limit 60)"
rm -rf project/src/__pycache__

du -sh project/data
rm -f project.zip && zip -qr project.zip project -x '*.DS_Store' '*__pycache__*' '*.ipynb_checkpoints*'
unzip -l project.zip | tail -1
