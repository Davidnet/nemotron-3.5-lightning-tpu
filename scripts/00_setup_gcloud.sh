#!/bin/bash
# Run once. Set PROJECT_ID first. Reviews before running; does not create billable resources.
set -euo pipefail
: "${PROJECT_ID:?set PROJECT_ID}"
gcloud auth login
gcloud auth application-default login
gcloud config set project "$PROJECT_ID"
gcloud services enable compute.googleapis.com tpu.googleapis.com
gcloud components install alpha --quiet
curl -sSO https://gist.githubusercontent.com/RobMulla/ee1a530f9ff0bdb9aa5b493c7faf9aa2/raw/tpu_diagnostic.py
echo "Review tpu_diagnostic.py before running it: python3 tpu_diagnostic.py"
