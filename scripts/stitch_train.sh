#!/usr/bin/env bash
set -euo pipefail

EXPERIMENT="${1:-main}"

cotnfnet train "${EXPERIMENT}"

# multi-GPU example (single node, 4 ranks); CoT-NFNet trains on one A100 by default:
# torchrun --standalone --nproc_per_node=4 -m cotnfnet.bindery train "${EXPERIMENT}"
