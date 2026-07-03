# Reproducibility commands

Run commands from the repository root after installing dependencies:

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

For scripts that call GitHub or Hugging Face APIs, create a `.env` file or export tokens in the shell:

```bash
export GITHUB_TOKEN="your_github_token"
export HF_TOKEN="your_huggingface_token"
```

On Windows PowerShell:

```powershell
$env:GITHUB_TOKEN="your_github_token"
$env:HF_TOKEN="your_huggingface_token"
```

## RQ0: dataset construction and contributor overlap

```bash
python src/rq0_dataset_construction/collect_hf_models_with_github_links.py --config configs/rq0_collect_hf_models_with_github_links.yaml
python src/rq0_dataset_construction/collect_model_issue_discussion_stats.py --config configs/rq0_model_issue_discussion_stats.yaml
python src/rq0_dataset_construction/collect_model_issue_pr_discussion_counts.py --config configs/rq0_model_issue_pr_discussion_counts.yaml
python src/rq0_dataset_construction/collect_top_hf_models_commit_counts.py --config configs/rq0_top_hf_models_commit_counts.yaml
python src/rq0_dataset_construction/compute_contributor_overlap_statistics.py --config configs/rq0_contributor_overlap_statistics.yaml
```

## RQ1: file inventory

```bash
python src/rq1_file_inventory/github_file_inventory.py --config configs/rq1_github_file_inventory.yaml
python src/rq1_file_inventory/hf_file_inventory.py --config configs/rq1_hf_file_inventory.yaml
```

## RQ2: commit and model-card change analysis

```bash
python src/rq2_commit_change_analysis/compute_commit_distribution.py --config configs/rq2_compute_commit_distribution.yaml
python src/rq2_commit_change_analysis/github_commit_file_change_inventory.py --config configs/rq2_github_commit_file_change_inventory.yaml
python src/rq2_commit_change_analysis/hf_commit_file_change_inventory.py --config configs/rq2_hf_commit_file_change_inventory.yaml
python src/rq2_commit_change_analysis/classify_model_card_section_changes.py --config configs/rq2_model_card_section_changes.yaml
python src/rq2_commit_change_analysis/classify_ui_metadata_tag_changes.py --config configs/rq2_ui_metadata_tag_changes.yaml
```

## RQ3: temporal and cross-platform association analysis

```bash
python src/rq3_cross_platform_temporal_analysis/compute_cross_platform_commit_time_differences.py --config configs/rq3_commit_time_differences.yaml
python src/rq3_cross_platform_temporal_analysis/mine_cross_platform_association_rules.py --config configs/rq3_cross_platform_association_rules.yaml
```

## Direct command-line override examples

You can override important paths without editing config files:

```bash
python src/rq1_file_inventory/hf_file_inventory.py \
  --input data/rq0_dataset_construction/selected_models_dataset.csv \
  --output data/rq1_file_inventory/hf_file_inventory_long.csv
```

```bash
python src/rq3_cross_platform_temporal_analysis/mine_cross_platform_association_rules.py \
  --input data/rq3_cross_platform_temporal_analysis/merged_commit_level_with_time_differences.csv \
  --min-support 0.08 \
  --min-confidence 0.80 \
  --min-lift 1.5
```
