#!/usr/bin/env bash
# Strategy Foundry CLI demo.
# Run from the project root with the virtual environment active:
#   bash scripts/demo.sh

set -euo pipefail

EXPERIMENTS_DIR="experiments"

echo "=== Strategy Foundry CLI Demo ==="
echo ""

echo "--- 1. Create a minimal experiment (RUNNING state) ---"
python -m src.cli --experiments-dir "$EXPERIMENTS_DIR" create --name "minimal-skeleton"
echo ""

echo "--- 2. Run full-lifecycle demo experiment (all pipeline stages) ---"
python -m src.cli --experiments-dir "$EXPERIMENTS_DIR" demo-experiment
echo ""

echo "--- 3. List all experiments ---"
LATEST_ID=$(python -m src.cli --experiments-dir "$EXPERIMENTS_DIR" list \
  | grep -E '^\s+[0-9a-f-]{36}$' | tail -1 | tr -d ' ')
python -m src.cli --experiments-dir "$EXPERIMENTS_DIR" list
echo ""

echo "--- 4. Show the demo experiment ---"
if [ -n "$LATEST_ID" ]; then
  python -m src.cli --experiments-dir "$EXPERIMENTS_DIR" show "$LATEST_ID"
else
  echo "(Could not extract latest experiment ID)"
fi
echo ""

echo "Demo complete.  Experiments stored in: $EXPERIMENTS_DIR/"
echo "Note: $EXPERIMENTS_DIR/ is gitignored — generated data never enters version control."
