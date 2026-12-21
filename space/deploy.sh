#!/usr/bin/env bash
# Upload the app, main.py and the adapter to a Hugging Face ZeroGPU Space.
# A new Space starts private; make it public in its settings once it works.
#   space/deploy.sh <hf-username>/arabic-tashkeel
set -euo pipefail
space="${1:?usage: space/deploy.sh <hf-username>/<space-name>}"
cd "$(dirname "$0")/.."
stage="$(mktemp -d)"
trap 'rm -rf "$stage"' EXIT
cp space/app.py space/README.md space/requirements.txt main.py "$stage/"
cp -r adapter "$stage/"
hf repos create "$space" --type space --sdk gradio --flavor zero-a10g --private --exist-ok
hf upload "$space" "$stage" . --repo-type space
echo "https://huggingface.co/spaces/$space"
