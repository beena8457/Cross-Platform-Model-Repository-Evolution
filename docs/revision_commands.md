# Added RQ0 and RQ3 files

Only the requested collection/classification/Granger material is added. Existing unrelated files remain unchanged from main.

## RQ0 community counts

Inputs: data/rq0_dataset_construction/community_collection/model_repository_mapping.csv.
Saved outputs: results/rq0_dataset_construction/community_collection/.

```bash
python src/rq0_dataset_construction/collect_rq0_community_counts.py --no-prompt
```

This makes live API calls and writes community_collection_recollected/, preserving the saved outputs. Set GITHUB_TOKEN and HF_TOKEN as environment variables. Read the saved output README for cutoff, scope and alias limitations; these observations do not automatically reproduce the paper's 77-repository frame.

## RQ3 classification

Human BiRefNet labels and frozen evaluation packets are under data/rq3_cross_platform_temporal_analysis/birefnet_evaluation/. The codebook, main bounded packets and unique-commit register are under data/rq3_cross_platform_temporal_analysis/classification/. Original predictions, 40 reviewed core reassignments, seven accepted supplementary labels and the final 53,792-row label table are under results/rq3_cross_platform_temporal_analysis/classification/. Original labels/predictions are preserved; the five candidate human corrections were not applied.

Final coverage: 53,003 commits with core labels; seven supplementary-only; 169 Unclear; 613 unresolved. The 13 core series and Total exclude supplementary labels. The historical core export still has the seven original proposals; use the final label table and supplementary decision ledger for accepted status. Legacy Unresolved columns in weekly snapshots predate supplementary acceptance and are not tested by Granger.

```bash
python src/rq3_cross_platform_temporal_analysis/score_all_441_outputs.py --human data/rq3_cross_platform_temporal_analysis/birefnet_evaluation/human_labels_441.csv --automated results/rq3_cross_platform_temporal_analysis/birefnet_evaluation/automated_labels_441.csv --codebook data/rq3_cross_platform_temporal_analysis/birefnet_evaluation/codebook.json --output-dir results/rq3_cross_platform_temporal_analysis/recomputed/birefnet_evaluation
```

Kappa is a mean of 13 category-wise binary human-pipeline comparisons, not human-human IRR. The original 439-pair coverage file is retained as historical; the final all-441 summary explicitly handles one out-of-codebook proposal and one policy-assigned Unclear result. Classification uses a lab-hosted inference endpoint; review classify_commits.py --help for explicit endpoint, model, input, codebook, output and checkpoint arguments. No inference server is bundled.

## RQ3 Granger

Frozen weekly inputs: data/rq3_cross_platform_temporal_analysis/weekly_core_inputs/.
Archived outputs: results/rq3_cross_platform_temporal_analysis/granger_full/, granger_six_months/, granger_content_pairs/ and paper_tables/.

```bash
python src/rq3_cross_platform_temporal_analysis/run_classified_weekly_granger.py
python src/rq3_cross_platform_temporal_analysis/run_selected_26week_granger.py
python src/rq3_cross_platform_temporal_analysis/run_content_granger_24.py
```

These commands write recomputed/ and preserve supplied outputs. Full: 4,144 planned, 1,004 estimable, 96 BH-significant across 54 models. Six months: 4,144 planned, 769 estimable, 29 BH-significant across 18 models. None passes the combined activity/diagnostic screen. Six months means 26 complete Friday-Thursday weeks; selected windows exist for 113 models. The third command reproduces the 24 post-hoc tests using their own correction family; its Kokoro adjusted values therefore differ from the main 4,144-test family. The legacy temporal-gap table is not changed by this update.
