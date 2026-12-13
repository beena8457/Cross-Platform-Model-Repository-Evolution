# Cross-Platform Evolution of Hugging Face and GitHub Model Repositories

This repository contains the scripts, datasets, and derived results used to study how machine-learning model repositories evolve across Hugging Face and GitHub.

## Repository layout

```text
.
├── configs/    # YAML configuration files used to run scripts reproducibly
├── data/       # Cleaned analysis datasets and intermediate CSV/JSON files
├── results/    # Tables, statistical summaries, and figures used in the paper
├── src/        # Python scripts grouped by research question
├── docs/       # File manifest
├── requirements.txt
├── .env.example
├── run_examples.sh
└── README.md
```

## Research-question folders

| Folder | Purpose |
| --- | --- |
| `rq0_dataset_construction` | Builds the study dataset, extracts GitHub links from Hugging Face model cards, collects issue/discussion/PR counts, and computes paired Wilcoxon comparisons and contributor-overlap statistics. |
| `rq1_file_inventory` | Inventories files in Hugging Face and GitHub repositories and maps files to analysis categories such as code, documentation, configuration, dependencies, model weights, and CI/CD. |
| `rq2_commit_change_analysis` | Extracts file-level commit histories, model-card section changes, UI metadata/tag changes, and commit-count distributions. |
| `rq3_cross_platform_analysis` | Exports macro-category commit classifications, evaluates label agreement, and analyzes cross-platform weekly activity using Granger tests. |

## Setup

Create a virtual environment and install dependencies:

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
```

Some collection scripts use the GitHub API and Hugging Face Hub. Set the following environment variables when collecting live data; `.env.example` lists their names:

```bash
GITHUB_TOKEN=...
HF_TOKEN=...
```

## Reproduction order

The scripts are organized by research question. A typical execution order is:

1. `src/rq0_dataset_construction/` to build the model sample and collect model-level metadata.
2. `src/rq1_file_inventory/` to build Hugging Face and GitHub file inventories.
3. `src/rq2_commit_change_analysis/` to extract commit histories and model-card changes.
4. `src/rq3_cross_platform_analysis/` to reproduce macro-category labels, agreement, weekly Granger results and figures.

The repository includes the datasets and analysis results used in the study, together with the scripts needed to reproduce the analyses.

For the revised RQ0/RQ3 analyses, reproduce the saved results with:

```bash
python src/reproduce_revision.py --rq rq0
python src/reproduce_revision.py --rq rq3
```

These commands use saved inputs without API collection or fresh LLM inference.
The RQ3 workflow independently verifies the saved statistics and regenerates tables
and figures. Add `--full-granger --workers 4` to refit all Granger tests first.
The selected six-month windows are the recorded activity-selected 26-week windows.

The complete file listing is in `docs/file_manifest.csv`. After intentionally
regenerating files, refresh it with `python src/update_file_manifest.py`;
use `--check` to verify the recorded checksums.

Example:

```bash
python src/rq2_commit_change_analysis/classify_model_card_section_changes.py --config configs/rq2_model_card_section_changes.yaml
```

Primary input/output paths can also be overridden directly with `--input` and `--output` where supported.

## Directory and file information

### Root files

| File | Type | Rows | Size | Description |
| --- | --- | --- | --- | --- |
| `requirements.txt` | TXT | — | 194 B | Python package requirements. |
| `.env.example` | EXAMPLE | — | 77 B | Template for required environment variables and API tokens. |
| `.gitignore` |  | — | 261 B | Git ignore rules for local caches, environments, and sensitive files. |
| `.gitattributes` | File | — | 158 B | Preserves frozen file bytes and marks binary figures and archives. |
| `run_examples.sh` | SH | — | 219 B | Small shell script with example analysis runs. |

### `configs/`

| File | Type | Rows | Size | Description |
| --- | --- | --- | --- | --- |
| `revision_workflows.yaml` | YAML | — | 1.5 KB | Offline RQ0/RQ3 reproduction steps. |
| `rq0_collect_hf_models_with_github_links.yaml` | YAML | — | 88 B | Config for collecting top Hugging Face models and GitHub links. |
| `rq0_community_counts.yaml` | YAML | — | 529 B | Settings for issue, PR and discussion collection. |
| `rq0_contributor_overlap_statistics.yaml` | YAML | — | 587 B | Config for contributor-overlap statistics. |
| `rq0_paired_community_counts.yaml` | YAML | — | 158 B | Inputs and outputs for paired community-count tests. |
| `rq0_paired_contributors.yaml` | YAML | — | 323 B | Inputs and outputs for paired contributor-count tests. |
| `rq1_github_file_inventory.yaml` | YAML | — | 242 B | Config for GitHub repository file inventory. |
| `rq1_hf_file_inventory.yaml` | YAML | — | 235 B | Config for Hugging Face repository file inventory. |
| `rq2_compute_commit_distribution.yaml` | YAML | — | 313 B | Config for commit-distribution summary. |
| `rq2_github_commit_file_change_inventory.yaml` | YAML | — | 654 B | Config for GitHub file-level commit-change extraction. |
| `rq2_hf_commit_file_change_inventory.yaml` | YAML | — | 630 B | Config for Hugging Face file-level commit-change extraction. |
| `rq2_model_card_section_changes.yaml` | YAML | — | 459 B | Config for model-card section change classification. |
| `rq2_ui_metadata_tag_changes.yaml` | YAML | — | 543 B | Config for UI metadata/tag change classification. |

### `data/`

#### `data/rq0_dataset_construction/`

| File | Type | Rows | Size | Description |
| --- | --- | --- | --- | --- |
| `community_descriptive_statistics_manuscript.csv` | CSV | 5 | 504 B | Reviewed activity summary used for the manuscript table. |
| `github_contributors_deduplicated.csv` | CSV | 7126 | 531.6 KB | Deduplicated GitHub contributor list by model. |
| `hf_contributors_deduplicated.csv` | CSV | 502 | 39.4 KB | Deduplicated Hugging Face contributor list by model. |
| `hf_github_contributor_matches.csv` | CSV | 248 | 32.6 KB | Matched Hugging Face and GitHub contributors used for overlap analysis. |
| `hf_models_with_github_links_manual_sort.csv` | CSV | 190 | 17.5 KB | hf models with github links manual sort. |
| `hf_models_with_github_links_unsorted.csv` | CSV | 190 | 25.3 KB | hf models with github links unsorted. |
| `hf_user_github_profile_links.csv` | CSV | 757 | 81.1 KB | GitHub profile links extracted from Hugging Face user profiles. |
| `model_repository_associations_148.csv` | CSV | 148 | 7.8 KB | Selected model-to-repository mapping for paired analyses. |
| `selected_models_dataset.csv` | CSV | 148 | 12.6 KB | Final validated model sample used for the analysis. |

Additional folders: `automated_screening/`, `collection_audit/`, `screening/`, `working_mapping_audit/`.

#### `data/rq1_file_inventory/`

| File | Type | Rows | Size | Description |
| --- | --- | --- | --- | --- |
| `github_file_inventory_long.csv` | CSV | 47589 | 6.4 MB | Long-format GitHub repository file inventory with file categories. |
| `github_repositories_selected.csv` | CSV | 77 | 5.5 KB | Selected GitHub repositories retained for file-inventory analysis. |
| `hf_file_inventory_long.csv` | CSV | 2786 | 227.5 KB | Long-format Hugging Face repository file inventory with file categories. |

#### `data/rq2_commit_change_analysis/`

| File | Type | Rows | Size | Description |
| --- | --- | --- | --- | --- |
| `github_file_commit_history_until_2025_11_30.csv` | CSV | 45733 | 18.5 MB | GitHub file-level commit history up to the analysis cutoff date. |
| `hf_file_commit_history_until_2025_11_30.csv` | CSV | 2705 | 483.9 KB | Hugging Face file-level commit history up to the analysis cutoff date. |
| `model_card_changes_detailed.csv` | CSV | 3262 | 490.1 KB | Detailed model-card changes extracted from README/model-card history. |
| `model_card_changes_detailed.json` | JSON | 1440 | 773.2 KB | JSON version of detailed model-card change records. |
| `models_with_commit_counts.csv` | CSV | 148 | 14.1 KB | Model-level Hugging Face and GitHub commit-count dataset. |
| `section_taxonomy_mapping_used.csv` | CSV | 1586 | 116.8 KB | Mapping from model-card sections to section-level taxonomy categories. |
| `ui_metadata_field_mapping_used.csv` | CSV | 32 | 806 B | Mapping from UI metadata fields to metadata categories. |

#### `data/rq3_cross_platform_analysis/`

| File | Type | Rows | Size | Description |
| --- | --- | --- | --- | --- |
| `Content_Linked_Cases.csv` | CSV | 7 | 5.2 KB | Content Linked Cases. |
| `Existing_Total_Commit_Tests_592.csv` | CSV | 592 | 384.7 KB | Earlier total-activity statistics retained for verification. |
| `Final_Unique_Commit_Labels_53792.csv` | CSV | 53792 | 11.2 MB | Final labels for 53,792 distinct repository commits. |
| `Model_Cohort_148.csv` | CSV | 148 | 23.5 KB | Model cohort and linked repositories used by RQ3. |
| `Original_Window_Selection_Plan.json` | JSON | — | 1.6 KB | Original Window Selection Plan. |
| `RQ3_Content_Change_Sequences.pdf` | PDF | — | 34.3 KB | RQ3 Content Change Sequences. |
| `Selected_Window_Dates_148.csv` | CSV | 148 | 15.1 KB | Recorded activity-selected 26-week windows and availability. |

Additional folders: `brand_assets/`, `classification/`, `content_cases/`, `examples/`, `manual_evaluation/`, `overlap_analysis/`, `prompts/`, `temporal_gaps/`.

### `results/`

#### `results/rq0_dataset_construction/`

| File | Type | Rows | Size | Description |
| --- | --- | --- | --- | --- |
| `community_descriptive_statistics_snapshot.csv` | CSV | 5 | 513 B | Manuscript activity summary reproduced from the reviewed summary input. |
| `contributor_count_descriptives_working_77.csv` | CSV | 2 | 256 B | contributor count descriptives working 77. |
| `contributor_counts_per_association.csv` | CSV | 148 | 5.1 KB | contributor counts per association. |
| `contributor_input_filter_audit.csv` | CSV | 4 | 383 B | contributor input filter audit. |
| `contributor_model_coverage_148.csv` | CSV | 148 | 7.3 KB | contributor model coverage 148. |
| `contributor_overlap_both_platforms_descriptive_stats.csv` | CSV | 3 | 300 B | contributor overlap both platforms descriptive stats. |
| `contributor_overlap_descriptive_stats.csv` | CSV | 3 | 292 B | Descriptive statistics for contributor overlap metrics. |
| `contributor_overlap_per_model_metrics.csv` | CSV | 148 | 10.8 KB | Per-model contributor overlap metrics. |
| `model_counts_148.csv` | CSV | 148 | 25.7 KB | model counts 148. |
| `model_issue_pr_discussion_counts_refined.csv` | CSV | 148 | 25.6 KB | model issue pr discussion counts refined. |
| `verification.json` | JSON | — | 297 B | verification. |

Additional folders: `automated_screening/`, `paired_community_tests/`, `paired_contributor_test/`, `tables/`.

#### `results/rq1_file_inventory/`

| File | Type | Rows | Size | Description |
| --- | --- | --- | --- | --- |
| `github_file_category_counts_per_model.csv` | CSV | 77 | 7.1 KB | Per-model GitHub file-category counts. |
| `github_file_category_descriptive_stats.csv` | CSV | 8 | 415 B | Descriptive statistics for GitHub file categories. |
| `hf_file_category_counts_per_model.csv` | CSV | 148 | 6.9 KB | Per-model Hugging Face file-category counts. |
| `hf_file_category_descriptive_stats.csv` | CSV | 8 | 418 B | Descriptive statistics for Hugging Face file categories. |

#### `results/rq2_commit_change_analysis/`

| File | Type | Rows | Size | Description |
| --- | --- | --- | --- | --- |
| `commit_distribution_summary.csv` | CSV | 2 | 120 B | Descriptive statistics comparing Hugging Face and GitHub commit counts. |
| `github_category_commit_descriptive_stats.csv` | CSV | 8 | 395 B | Descriptive statistics for GitHub category-level commit changes. |
| `github_category_commit_stats_vs_total_commits.csv` | CSV | 448 | 31.4 KB | GitHub category-level commits compared with total repository commits. |
| `github_commit_collection_audit_until_2025_11_30.csv` | CSV | 77 | 75.1 KB | Audit log for GitHub commit collection up to the cutoff date. |
| `hf_category_commit_descriptive_stats.csv` | CSV | 7 | 361 B | Descriptive statistics for Hugging Face category-level commit changes. |
| `hf_category_commit_stats_vs_total_commits.csv` | CSV | 600 | 36.6 KB | Hugging Face category-level commits compared with total repository commits. |
| `hf_commit_collection_audit_until_2025_11_30.csv` | CSV | 147 | 31.7 KB | Audit log for Hugging Face commit collection up to the cutoff date. |
| `hf_file_commit_history_failures_until_2025_11_30.csv` | CSV | 1 | 392 B | Failed Hugging Face file-history collection records. |
| `model_card_change_extraction_debug_log.csv` | CSV | 148 | 10.0 KB | Debug log for model-card change extraction. |
| `section_taxonomy_change_counts_per_model_ignore_initial.csv` | CSV | 148 | 12.0 KB | Per-model section taxonomy change counts after ignoring initial additions. |
| `section_taxonomy_change_statistics_ignore_initial.csv` | CSV | 13 | 1.2 KB | Summary statistics for section taxonomy changes. |
| `ui_metadata_change_counts_per_model_ignore_initial.csv` | CSV | 148 | 13.7 KB | Per-model UI metadata change counts after ignoring initial additions. |
| `ui_metadata_change_statistics_ignore_initial.csv` | CSV | 11 | 929 B | Summary statistics for UI metadata changes. |
| `ui_metadata_mean_changes_ignore_initial.png` | PNG | — | 164.4 KB | Figure showing mean UI metadata changes after ignoring initial additions. |

#### `results/rq3_cross_platform_analysis/`

| File | Type | Rows | Size | Description |
| --- | --- | --- | --- | --- |
| `All_10064_Tests.csv` | CSV | 10064 | 4.2 MB | All planned total-activity and macro-category tests. |
| `All_BH_Significant_Tests.csv` | CSV | 396 | 182.3 KB | All BH Significant Tests. |
| `Analysis_Overview.csv` | CSV | 4 | 652 B | Planned, estimable and adjusted-significant tests and model counts. |
| `Analysis_Plan.json` | JSON | — | 2.5 KB | Analysis Plan. |
| `Category_Combination_Frequencies.csv` | CSV | 68 | 20.9 KB | Category Combination Frequencies. |
| `Category_Combination_Percentages.csv` | CSV | 64 | 8.2 KB | Category Combination Percentages. |
| `Five_Project_Illustrative_Tests.csv` | CSV | 10 | 5.0 KB | Earlier five-project supporting results. |
| `Four_Project_Main_Tests.csv` | CSV | 8 | 4.1 KB | Current four-project illustrative results using cohort-wide BH values. |
| `Inspected_Content_Cases_New_Macro_Results.csv` | CSV | 24 | 5.9 KB | Inspected Content Cases New Macro Results. |
| `Macro_Category_Definitions.csv` | CSV | 13 | 765 B | Macro Category Definitions. |
| `Macro_Category_Tests_9472.csv` | CSV | 9472 | 3.9 MB | All macro-category combinations, directions and periods. |
| `Model_Analysis_Coverage_148.csv` | CSV | 148 | 40.1 KB | Model Analysis Coverage 148. |
| `Model_Window_Eligibility_148.csv` | CSV | 148 | 16.5 KB | Model Window Eligibility 148. |
| `Nonestimable_Test_Reasons.csv` | CSV | 17 | 1.9 KB | Nonestimable Test Reasons. |
| `Overall_Macro_Category_Distribution.csv` | CSV | 4 | 386 B | Overall Macro Category Distribution. |
| `Overview_With_Coefficient_Signs.csv` | CSV | 4 | 783 B | Overview With Coefficient Signs. |
| `Reproduced_Window_Selection_148.csv` | CSV | 148 | 12.2 KB | Reproduced Window Selection 148. |
| `Runtime_Versions.json` | JSON | — | 152 B | Runtime Versions. |
| `Series_Stationarity_Checks.csv` | CSV | 2960 | 2.6 MB | Series Stationarity Checks. |
| `Summary.json` | JSON | — | 2.6 KB | Summary. |
| `Supporting_All_Granger_Results.xlsx` | XLSX | — | 104.6 KB | Supporting All Granger Results. |
| `Total_Commit_Tests_592.csv` | CSV | 592 | 252.7 KB | Total-activity tests in both directions and periods. |
| `Verification.json` | JSON | — | 497 B | Verification. |
| `Weekly_Macro_Counts.csv` | CSV | 246500 | 23.1 MB | Weekly counts for each association, period, platform and macro category. |
| `Weekly_Macro_Counts.csv.gz` | GZ | — | 862.5 KB | Weekly Macro Counts.csv. |

Additional folders: `classification/`, `content_evidence/`, `figures/`, `overlap_analysis/`, `prompts/`, `tables/`, `temporal_gaps/`.

### `src/`

#### `src/`

| File | Type | Default config | Description |
| --- | --- | --- | --- |
| `build_revision_outputs.py` | PY | — | Generates revision tables and the results index. |
| `reproduce_revision.py` | PY | `configs/revision_workflows.yaml` | Runs the configured RQ0/RQ3 offline reproduction steps. |
| `runtime_config.py` | PY | — | Shared runtime helper used by scripts to read YAML configs and CLI overrides. |
| `update_file_manifest.py` | PY | — | Builds or verifies the file manifest and SHA-256 checksums. |
| `validate_revision.py` | PY | — | Checks revised cohort coverage and reported statistics. |

Additional folders: `rq0_dataset_construction/`, `rq1_file_inventory/`, `rq2_commit_change_analysis/`, `rq3_cross_platform_analysis/`.

#### `src/rq0_dataset_construction/`

| File | Type | Default config | Description |
| --- | --- | --- | --- |
| `build_model_repository_mapping.py` | PY | — | Builds model-level repository associations for the selected cohort. |
| `collect_hf_models_with_github_links.py` | PY | `configs/rq0_collect_hf_models_with_github_links.yaml` | Collects top Hugging Face models and extracts GitHub repository links from model cards. |
| `collect_rq0_community_counts_repo.py` | PY | `configs/rq0_community_counts.yaml` | Collects GitHub and HF issue, PR and discussion counts. |
| `compare_paired_community_counts.py` | PY | `configs/rq0_paired_community_counts.yaml` | Paired Wilcoxon tests and effect sizes for PR and discussion counts. |
| `compare_paired_contributors.py` | PY | `configs/rq0_paired_contributors.yaml` | Paired Wilcoxon contributor comparison and matched-pairs rank-biserial effect. |
| `compute_contributor_overlap_statistics.py` | PY | `configs/rq0_contributor_overlap_statistics.yaml` | Computes contributor overlap between Hugging Face and GitHub contributors. |
| `compute_descriptive_statistics.py` | PY | — | Rebuilds RQ0 community and contributor descriptive summaries. |

Additional folders: `automated_screening/`.

#### `src/rq1_file_inventory/`

| File | Type | Default config | Description |
| --- | --- | --- | --- |
| `github_file_inventory.py` | PY | `configs/rq1_github_file_inventory.yaml` | Builds a categorized file inventory for GitHub repositories. |
| `hf_file_inventory.py` | PY | `configs/rq1_hf_file_inventory.yaml` | Builds a categorized file inventory for Hugging Face repositories. |

#### `src/rq2_commit_change_analysis/`

| File | Type | Default config | Description |
| --- | --- | --- | --- |
| `classify_model_card_section_changes.py` | PY | `configs/rq2_model_card_section_changes.yaml` | Classifies README/model-card changes into section taxonomy categories. |
| `classify_ui_metadata_tag_changes.py` | PY | `configs/rq2_ui_metadata_tag_changes.yaml` | Classifies UI metadata and tag changes into metadata categories. |
| `compute_commit_distribution.py` | PY | `configs/rq2_compute_commit_distribution.yaml` | Computes descriptive statistics for Hugging Face and GitHub commit counts. |
| `github_commit_file_change_inventory.py` | PY | `configs/rq2_github_commit_file_change_inventory.yaml` | Extracts GitHub file-level commit-change inventory. |
| `hf_commit_file_change_inventory.py` | PY | `configs/rq2_hf_commit_file_change_inventory.yaml` | Extracts Hugging Face file-level commit-change inventory. |

#### `src/rq3_cross_platform_analysis/`

| File | Type | Default config | Description |
| --- | --- | --- | --- |
| `classify_commits.py` | PY | — | Classifies saved commit evidence with the configured LLM endpoint. |
| `export_macro_classifications.py` | PY | — | Maps functional labels to macro categories and reproduces agreement. |
| `plot_macro_activity.py` | PY | — | Generates macro-category timelines and frequency figures. |
| `plot_weekly_content_examples.py` | PY | — | Draws inspected examples in adjacent weekly bins. |
| `prepare_inputs.py` | PY | — | Prepares analysis inputs from saved classified commit records. |
| `run_macro_granger.py` | PY | — | Fits total-activity and all macro-category combination Granger tests. |
| `summarize_temporal_gaps.py` | PY | — | Summarizes the saved temporal-gap events. |
| `verify_results.py` | PY | — | Independently verifies saved F statistics, BH families and weekly counts. |

Additional folders: `overlap_analysis/`.

### `docs/`

| File | Type | Rows | Size | Description |
| --- | --- | --- | --- | --- |
| `file_manifest.csv` | CSV | 297 | 46.0 KB | Complete file listing, logical CSV row counts, sizes and SHA-256 checksums. |

## Notes

- The repository uses config-based paths. Check `configs/` before refreshing or rerunning a dataset collection step.
- The Hugging Face top-1000 model list was collected as a snapshot at the time of data collection. Hugging Face rankings, download counts, and model-card contents are dynamic, so rerunning the live API may produce a different candidate set. The initial screening set contains 190 model–repository associations; the revised analysis cohort contains 148 selected models.
