#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: bash train-foundational-urban-od-local.sh PROVIDER MODEL [MLX_OPTIONS...]

Run from the MLX repository root with the desired Python environment activated.
Additional MLX options override the defaults below.

Examples:
  bash train-foundational-urban-od-local.sh libreyolo yolox-m
  bash train-foundational-urban-od-local.sh libreyolo libreyolo26-n
  bash train-foundational-urban-od-local.sh libreyolo yolox-s --device cpu --epochs 1

LibreYOLO26 nano uses the alias libreyolo26-n and requires a LibreYOLO
installation that exports LibreYOLO26 in the active Python environment.
EOF
}

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    usage
    exit 0
fi

if [[ $# -lt 2 || -z ${1:-} || -z ${2:-} || $1 == -* || $2 == -* ]]; then
    usage >&2
    exit 2
fi

provider=$1
model=$2
shift 2
# Keep model paths usable without embedding directory separators in the run name.
run_name="foundational-urban-${provider//[^a-zA-Z0-9_-]/_}-${model//[^a-zA-Z0-9_-]/_}"

exec python -m mlx \
    --mode object_detection \
    --platform local \
    --action train \
    --provider "$provider" \
    --model "$model" \
    --dataset-s3-uri s3://mlx-object-detection-datasets/foundational-urban.zip \
    --output "./runs/$run_name" \
    --run-name "$run_name" \
    --device 0 \
    --epochs 100 \
    --batch-size 8 \
    --height 640 \
    --width 640 \
    --pretrained \
    --optimizer auto \
    --amp \
    --use-best \
    --random-seed 42 \
    --validate-after-training \
    --validation-split val \
    "$@"
