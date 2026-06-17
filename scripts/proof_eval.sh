#!/usr/bin/env bash
set -euo pipefail

EXPERIMENT="${1:-main}"
CHECKPOINT="${2:-runs/${EXPERIMENT}/best.ckpt}"

cotnfnet evaluate-run "${EXPERIMENT}" --checkpoint "${CHECKPOINT}"
