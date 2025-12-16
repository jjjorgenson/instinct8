#!/bin/bash
cd /Users/loganmay/My\ Applications/Gauntlet/instinct8/sfhm
source /Users/loganmay/My\ Applications/Gauntlet/instinct8/main/.env
export OPENAI_API_KEY
export ANTHROPIC_API_KEY
echo "OPENAI_API_KEY set: ${OPENAI_API_KEY:0:10}..."
/Users/loganmay/My\ Applications/Gauntlet/instinct8/main/venv/bin/python3.13 scripts/run_sfhm_benchmark.py "$@"
