#!/usr/bin/env bash
# Only publish the runtime files to an existing Docker Space.
set -eu
cd "$(dirname "$0")"
space=${1:?Pass owner/space}
files=(README.md Caddyfile Dockerfile requirements.txt start.sh .streamlit/config.toml
       app/*.py monitoring/*.py monitoring/triggers.json ui/*.py ui/assets/logo.svg
       data/{test,valid}{,_predictions}_sample.parquet artifacts/{champion_model.joblib,model_config.json})
args=()
for file in "${files[@]}"; do
    test -f "$file" || { echo "Missing $file" >&2; exit 1; }
    args+=(--include "$file")
done
hf upload "$space" . . --type space "${args[@]}" --commit-message 'Publish PaySim scoring and monitoring demo'
