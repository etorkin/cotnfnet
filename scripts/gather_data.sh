#!/usr/bin/env bash
set -euo pipefail

# The two NSCWP cohorts are public-domain NIOSH releases. Download the fixed-width record
# files from the dataset pages below, then point folios/nscwp.py at the extracted directory.
# Without these files the loader falls back to the deterministic synthetic cohort.

DEST="${1:-data/raw}"
mkdir -p "${DEST}"

echo "NSCWP Round 4 (Dataset 1003): https://www.cdc.gov/niosh/data/datasets/1003/default.html"
echo "NSCWP Round 1 (Dataset 1002): https://www.cdc.gov/niosh/data/datasets/1002/default.html"
echo "Place the downloaded record files under ${DEST}/round4 and ${DEST}/round1."
