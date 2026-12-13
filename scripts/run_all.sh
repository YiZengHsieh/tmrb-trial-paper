#!/usr/bin/env bash
# Full pipeline: download + preprocess the three public datasets, run all experiments,
# then regenerate every table and figure used in the paper.
set -euo pipefail
cd "$(dirname "$0")/.."
for s in $(seq 1 10); do python3 scripts/extract_hyser.py --subject "$s"; done
python3 scripts/extract_grabmyo.py
python3 scripts/extract_gait.py
for s in $(seq 1 10); do python3 scripts/run_hyser.py --subject "$s"; done
for p in $(seq 1 10); do python3 scripts/run_grabmyo.py --participant "$p"; done
python3 scripts/run_gait.py
python3 scripts/make_figures.py all
python3 scripts/make_tables.py
