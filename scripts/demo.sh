#!/usr/bin/env bash
# Strategy Foundry CLI demo.
# Run from the project root with the virtual environment active:
#   bash scripts/demo.sh

set -euo pipefail

EXPERIMENTS_DIR="experiments"

echo "=== Strategy Foundry CLI Demo ==="
echo ""

echo "--- Creating a new experiment ---"
python -m src.cli --experiments-dir "$EXPERIMENTS_DIR" create
echo ""

echo "--- Creating a named experiment ---"
python -m src.cli --experiments-dir "$EXPERIMENTS_DIR" create --name "sma-crossover-v1"
echo ""

echo "--- Listing all experiments ---"
python -m src.cli --experiments-dir "$EXPERIMENTS_DIR" list
echo ""

echo "Demo complete.  Experiments stored in: $EXPERIMENTS_DIR/"
