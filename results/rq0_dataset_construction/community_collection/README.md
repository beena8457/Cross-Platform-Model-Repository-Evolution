# Collected RQ0 issue, pull-request and discussion counts

These are the saved outputs of collect_rq0_community_counts.py, not newly downloaded counts. Creation cutoff: 30 November 2025 UTC. Missing/disabled counts are blank, not zero. HF has no separate issue type: PRs and non-PR discussions are reported separately. GitHub issues exclude PRs. Current open/closed states and all-observed totals are not reconstructed historical states.

model_counts_148.csv contains one row per selected HF model; shared GitHub counts repeat and must not be summed. repository_counts.csv contains repository/metric observations. The source mapping has 82 distinct GitHub input URL paths, including aliases; it is not a certified 77-distinct-repository table. Existing manuscript tables are not silently replaced by these exports. Resolve the historical mapping before deriving the final 77-repository comparison.

The original collector uses an SQLite checkpoint internally for resumability. No database is required to read these CSV outputs, and no additional database is published here. Recollection creates a new output folder and needs GITHUB_TOKEN and optionally HF_TOKEN in the environment; never commit tokens or local checkpoint files.
