#!/usr/bin/env bash
export MLFLOW_TRACKING_URI=http://127.0.0.1:5000
uv run mlflow models serve -m "models:/iris-classifier@champion" -p 5001 --env-manager local
