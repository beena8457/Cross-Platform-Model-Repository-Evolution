# Completed engagement collection and repository reconciliation

The source database, source exports and all 148 model IDs are preserved. This folder uses the completed collection; it makes no further API requests.

| Frame | Count |
|---|---:|
| Selected HF model IDs | 148 |
| Distinct GitHub input URL paths in that mapping | 82 |
| Current GitHub repository identities returned by the API | 80 |
| Rows in the supplied RQ1 GitHub repository list | 77 |
| Current identities covered by those 77 rows | 76 |
| Selected models whose linked repository is outside that list | 4 |

The supplied list matches the archived `github_repositories_selected.csv`. Its Qwen2-VL and Qwen3-VL entries resolve to the same current `QwenLM/Qwen3-VL` repository. The original 77-row frame is preserved, but their counts must not be added when aggregating current repositories. Current alias resolution does not establish whether the historical sampling denominator was correct; that requires checking the original snapshot/mapping history.

In the full mapping, Qwen2.5 and Qwen3 resolve to Qwen3; Qwen2-VL and Qwen2.5-VL resolve to Qwen3-VL. These account for 82 input paths becoming 80 current identities. Other renamed paths are also recorded. Aliases were not summed. Their cutoff and all-observed counts agreed for all three metrics. One most recently completed source-alias observation was selected per repository, keeping the same source alias for all three metrics.

The four repositories absent from the supplied list are:

| GitHub repository | Selected HF model |
|---|---|
| black-forest-labs/flux | black-forest-labs/FLUX.1-dev |
| lucadiliello/bleurt-pytorch | lucadiliello/BLEURT-20-D12 |
| qwenlm/qwen3-embedding | Qwen/Qwen3-Embedding-0.6B |
| salesforceairesearch/uni2ts | Salesforce/moirai-2.0-R-small |

Do not exclude these models merely to obtain a desired repository count. Determine whether their omission from the RQ1 inventory frame was intentional, an unavailable snapshot, or a mapping/collection omission. No inclusion/exclusion decision has been made here.

## Files

- `Model_Counts_148_Reconciled.csv`: main model-linked table preserving every HF result and all 148 rows. GitHub names/counts use the current resolved identity. `github_in_supplied_77_list` is 0 for the four models needing review. Shared-repository counts still repeat across model rows and must not be summed.
- `Supplied_77_Repository_Rows_With_Counts.csv`: the exact 77-row repository frame with saved GitHub metrics. A duplicate-identity flag identifies the second Qwen3-VL entry. Its listed model is a representative example, not the only model linked to the repository.
- `GitHub_Canonical_Repository_Counts_80.csv`: one row per currently resolved repository without alias duplication. Membership flags distinguish the supplied list from the four additional repositories. This is the full current mapping frame, not an automatic replacement for the manuscript denominator.
- `Mapping_Repositories_Absent_From_77_List.csv`: four rows for the outstanding cohort review.
- `Repository_Alias_Audit.csv`: source aliases, chosen observation and count agreement by metric.
- `Reconciliation_Summary.json`: frame counts and checks.

All 246 GitHub input-path/type tasks completed. HF collection completed for 142 models; six explicitly report discussions disabled. Those six have unavailable HF counts, not zeros. All 148 models have collected GitHub results. No download needs repeating for these reconciled files.

Use creation-cutoff columns for 30 November 2025. All-observed totals and open/closed/merged/draft counts describe the current collection, not reconstructed historical states. Deleted threads, present-day renames and repository scope remain limitations. Full measurement definitions and API references are in the parent collection guide. Statistical comparisons and reviewer-response conclusions remain pending the cohort review.
