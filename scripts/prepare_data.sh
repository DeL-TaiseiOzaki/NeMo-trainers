#!/bin/bash
# Usage: ./scripts/prepare_data.sh <dataset_name> [options...]
set -euo pipefail

DATASET="${1:?Usage: $0 <dataset_name> [--split SPLIT] [--output DIR] ...}"
shift

cd "$(dirname "$0")/.."
python3 -m data.prepare "$DATASET" "$@"
