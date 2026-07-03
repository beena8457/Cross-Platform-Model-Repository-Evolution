from pathlib import Path
import sys
sys.path.append(str(Path(__file__).resolve().parents[1]))
from runtime_config import load_runtime_config, cfg_value, ensure_parent, ensure_parents
_RUNTIME_CONFIG = load_runtime_config()
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

DETAIL_FILE = cfg_value(_RUNTIME_CONFIG, "detail_csv", "data/rq2_commit_change_analysis/model_card_changes_detailed.csv")
DEBUG_FILE = cfg_value(_RUNTIME_CONFIG, "debug_csv", "results/rq2_commit_change_analysis/model_card_change_extraction_debug_log.csv")

PER_MODEL_OUT = cfg_value(_RUNTIME_CONFIG, "per_model_csv", "results/rq2_commit_change_analysis/ui_metadata_change_counts_per_model_ignore_initial.csv")
STATS_OUT = cfg_value(_RUNTIME_CONFIG, "stats_csv", "results/rq2_commit_change_analysis/ui_metadata_change_statistics_ignore_initial.csv")
MAPPING_OUT = cfg_value(_RUNTIME_CONFIG, "mapping_csv", "data/rq2_commit_change_analysis/ui_metadata_field_mapping_used.csv")
PLOT_OUT = cfg_value(_RUNTIME_CONFIG, "plot_output", "results/rq2_commit_change_analysis/ui_metadata_mean_changes_ignore_initial.png")

CATEGORY_ORDER = [
    "license",
    "datasets",
    "language",
    "metrics",
    "base_model",
    "new_version",
    "pipeline_tag",
    "library_name",
    "tags",
    "Eval Results",
    "other_metadata"
]


def normalize_field_name(field):
    field = str(field).strip().lower()
    field = field.replace("-", "_").replace(" ", "_")
    return field


def map_to_category(field):
    f = normalize_field_name(field)

    if "license" in f:
        return "license"
    if "dataset" in f:
        return "datasets"
    if "language" in f or f == "lang":
        return "language"
    if "metric" in f:
        return "metrics"
    if "base_model" in f or "finetuned_from" in f:
        return "base_model"
    if "new_version" in f or f == "version" or f.endswith("_version"):
        if "library" in f:
            return "library_name"
        return "new_version"
    if "pipeline" in f or f in ["task", "tasks"]:
        return "pipeline_tag"
    if "library" in f or "framework" in f:
        return "library_name"
    if f in ["tags", "tag"]:
        return "tags"
    if (
        "model_index" in f
        or "eval" in f
        or "evaluation" in f
        or "leaderboard" in f
        or f == "results"
    ):
        return "Eval Results"

    return "other_metadata"


df = pd.read_csv(DETAIL_FILE)
debug_df = pd.read_csv(DEBUG_FILE)

df["model_id"] = df["model_id"].astype(str).str.strip()
debug_df["model_id"] = debug_df["model_id"].astype(str).str.strip()

if "change_type" not in df.columns:
    df["change_type"] = "update"

if "date" in df.columns:
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
else:
    df["date"] = pd.NaT

df_meta = df.dropna(subset=["meta_changes"]).copy()


rows = []

for _, row in df_meta.iterrows():
    model_id = row["model_id"]
    commit = row.get("commit", "")
    date = row.get("date", pd.NaT)
    change_type = row.get("change_type", "update")
    meta_raw = row["meta_changes"]

    if not isinstance(meta_raw, str) or not meta_raw.strip():
        continue

    fields = [m.strip() for m in meta_raw.split(",") if m.strip()]

    for field in fields:
        rows.append({
            "model_id": model_id,
            "commit": commit,
            "date": date,
            "change_type": change_type,
            "original_metadata_field": field,
            "metadata_category": map_to_category(field)
        })

flat = pd.DataFrame(rows)

if flat.empty:
    print("No metadata changes found.")
    raise SystemExit

# FIELD MAPPING

mapping_table = (
    flat[["original_metadata_field", "metadata_category"]]
    .drop_duplicates()
    .sort_values(["metadata_category", "original_metadata_field"])
)

ensure_parent(MAPPING_OUT)
mapping_table.to_csv(MAPPING_OUT, index=False)
print(f"Field mapping saved to: {MAPPING_OUT}")


# PRESENCE TABLE

appeared_pairs = (
    flat[["model_id", "metadata_category"]]
    .drop_duplicates()
)


# ONE EVENT PER MODEL / COMMIT / CATEGORY

flat_unique = (
    flat[["model_id", "commit", "date", "change_type", "metadata_category"]]
    .drop_duplicates()
    .sort_values(["model_id", "metadata_category", "date", "commit"])
)

# First occurrence of category per model = initial addition
flat_unique["event_number"] = (
    flat_unique
    .groupby(["model_id", "metadata_category"])
    .cumcount()
)

# Real changes = category appears after initial addition
real_changes = flat_unique[
    flat_unique["event_number"] > 0
].copy()

# NEW TOTAL COLUMN:
# Count README commits where at least one UI metadata category changed
# This value will always be <= total_readme_changes


metadata_readme_change_count = (
    real_changes[["model_id", "commit"]]
    .drop_duplicates()
    .groupby("model_id")
    .size()
    .reset_index(name="readme_changes_with_ui_metadata_change")
)



per_model_counts = (
    real_changes
    .groupby(["model_id", "metadata_category"])
    .size()
    .reset_index(name="count")
)

if per_model_counts.empty:
    pivot = pd.DataFrame(columns=["model_id"] + CATEGORY_ORDER)
else:
    pivot = (
        per_model_counts
        .pivot_table(
            index="model_id",
            columns="metadata_category",
            values="count",
            aggfunc="sum",
            fill_value=0
        )
        .reset_index()
    )

pivot.columns.name = None

for cat in CATEGORY_ORDER:
    if cat not in pivot.columns:
        pivot[cat] = np.nan

pivot["model_id"] = pivot["model_id"].astype(str).str.strip()



debug_base = debug_df.copy()

required_debug_cols = [
    "model_id",
    "status",
    "total_commits_found",
    "commits_checked",
    "readme_versions_found",
    "unique_readme_versions",
    "pairs_compared",
    "changes_found",
    "initial_metadata_fields_found"
]

for col in required_debug_cols:
    if col not in debug_base.columns:
        debug_base[col] = "" if col == "status" else 0

debug_base = debug_base[required_debug_cols].copy()

debug_base = debug_base.rename(columns={
    "changes_found": "total_readme_changes"
})

numeric_debug_cols = [
    "total_commits_found",
    "commits_checked",
    "readme_versions_found",
    "unique_readme_versions",
    "pairs_compared",
    "total_readme_changes",
    "initial_metadata_fields_found"
]

for col in numeric_debug_cols:
    debug_base[col] = pd.to_numeric(debug_base[col], errors="coerce").fillna(0).astype(int)



per_model_final = debug_base.merge(
    pivot[["model_id"] + CATEGORY_ORDER],
    on="model_id",
    how="left"
)

per_model_final = per_model_final.merge(
    metadata_readme_change_count,
    on="model_id",
    how="left"
)

per_model_final["readme_changes_with_ui_metadata_change"] = (
    per_model_final["readme_changes_with_ui_metadata_change"]
    .fillna(0)
    .astype(int)
)


for cat in CATEGORY_ORDER:
    appeared_models = set(
        appeared_pairs.loc[
            appeared_pairs["metadata_category"] == cat,
            "model_id"
        ].astype(str)
    )

    def fix_value(row):
        model_id = str(row["model_id"]).strip()

        if model_id not in appeared_models:
            return np.nan

        val = row[cat]

        if pd.isna(val):
            return 0

        return int(val)

    per_model_final[cat] = per_model_final.apply(fix_value, axis=1)


detailed_rows_count = (
    df.groupby("model_id")
    .size()
    .reset_index(name="total_detailed_rows")
)

per_model_final = per_model_final.merge(
    detailed_rows_count,
    on="model_id",
    how="left"
)

per_model_final["total_detailed_rows"] = (
    per_model_final["total_detailed_rows"]
    .fillna(0)
    .astype(int)
)



final_cols = [
    "model_id",
    "status",
    "total_readme_changes",
    "readme_changes_with_ui_metadata_change",
    "total_detailed_rows",
    "initial_metadata_fields_found",
    "readme_versions_found",
    "unique_readme_versions",
    "pairs_compared",
    "commits_checked",
    "total_commits_found"
] + CATEGORY_ORDER

per_model_final = per_model_final[final_cols]

try:
    ensure_parent(PER_MODEL_OUT)
    per_model_final.to_csv(PER_MODEL_OUT, index=False)
except PermissionError:
    PER_MODEL_OUT = cfg_value(_RUNTIME_CONFIG, "per_model_fallback_csv", "results/rq2_commit_change_analysis/ui_metadata_change_counts_per_model_ignore_initial_NEW.csv")
    ensure_parent(PER_MODEL_OUT)
    per_model_final.to_csv(PER_MODEL_OUT, index=False)
    print(f"Original output file was open. Saved instead to: {PER_MODEL_OUT}")

print(f"Per-model table saved to: {PER_MODEL_OUT}")


stats_rows = []

for cat in CATEGORY_ORDER:
    series = pd.to_numeric(per_model_final[cat], errors="coerce")
    non_na_series = series.dropna()

    stats_rows.append({
        "metadata_category": cat,
        "total_category_changes_after_ignoring_initial": non_na_series.sum(),
        "models_where_category_appeared": non_na_series.shape[0],
        "models_changed_after_initial": (non_na_series > 0).sum(),
        "models_only_initial_added": (non_na_series == 0).sum(),
        "models_category_not_available_NA": series.isna().sum(),
        "min_value": non_na_series.min() if len(non_na_series) else np.nan,
        "q1": non_na_series.quantile(0.25) if len(non_na_series) else np.nan,
        "median": non_na_series.quantile(0.50) if len(non_na_series) else np.nan,
        "q3": non_na_series.quantile(0.75) if len(non_na_series) else np.nan,
        "max_value": non_na_series.max() if len(non_na_series) else np.nan,
        "mean_value": non_na_series.mean() if len(non_na_series) else np.nan
    })

stats = pd.DataFrame(stats_rows)

stats = stats.sort_values(
    by=["total_category_changes_after_ignoring_initial", "models_changed_after_initial"],
    ascending=False
)

try:
    ensure_parent(STATS_OUT)
    stats.to_csv(STATS_OUT, index=False)
except PermissionError:
    STATS_OUT = cfg_value(_RUNTIME_CONFIG, "stats_fallback_csv", "results/rq2_commit_change_analysis/ui_metadata_change_statistics_ignore_initial_NEW.csv")
    ensure_parent(STATS_OUT)
    stats.to_csv(STATS_OUT, index=False)
    print(f"Original stats file was open. Saved instead to: {STATS_OUT}")

print(f"Statistics table saved to: {STATS_OUT}")
print("\nStats preview:")
print(stats)
