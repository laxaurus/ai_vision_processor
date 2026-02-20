#!/bin/bash
# Run the API server with proper Python path

cd "$(dirname "$0")/.."
export PYTHONPATH=src:$PYTHONPATH
export $(grep -v '^#' .env | xargs)

python start_server.py
