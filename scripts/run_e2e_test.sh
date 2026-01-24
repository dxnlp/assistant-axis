#!/bin/bash
# Run end-to-end test for the Student-Teacher Experiment Framework
#
# Usage:
#   ./scripts/run_e2e_test.sh
#   ./scripts/run_e2e_test.sh --use-synthetic
#   ./scripts/run_e2e_test.sh --model google/gemma-2-27b-it

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
VENV_DIR="$PROJECT_ROOT/.venv"

# Check if venv exists (setup_env.sh creates it in .venv).
if [ ! -d "$VENV_DIR" ]; then
    echo "Error: Virtual environment not found at $VENV_DIR"
    echo "Please run './scripts/setup_env.sh' first."
    exit 1
fi

# Activate virtual environment
echo "Activating virtual environment..."
source "$VENV_DIR/bin/activate"

# Change to project root
cd "$PROJECT_ROOT"

# Run the test, forwarding any CLI args to the Python script.
echo "Running end-to-end test..."
echo ""
python scripts/e2e_test.py "$@"
