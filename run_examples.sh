#!/usr/bin/env bash
set -euo pipefail
# Offline examples; run from the repository root.
python src/reproduce_revision.py --rq rq0
python src/reproduce_revision.py --rq rq3
python src/validate_revision.py --rq all
