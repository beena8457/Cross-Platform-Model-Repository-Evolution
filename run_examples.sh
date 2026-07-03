#!/usr/bin/env bash
# Example command list. Run commands one by one from the repository root.
# Some collection scripts call external APIs and may take a long time.

set -euo pipefail

python src/rq0_dataset_construction/compute_contributor_overlap_statistics.py --config configs/rq0_contributor_overlap_statistics.yaml
python src/rq2_commit_change_analysis/classify_model_card_section_changes.py --config configs/rq2_model_card_section_changes.yaml
python src/rq2_commit_change_analysis/classify_ui_metadata_tag_changes.py --config configs/rq2_ui_metadata_tag_changes.yaml
python src/rq3_cross_platform_temporal_analysis/mine_cross_platform_association_rules.py --config configs/rq3_cross_platform_association_rules.yaml
