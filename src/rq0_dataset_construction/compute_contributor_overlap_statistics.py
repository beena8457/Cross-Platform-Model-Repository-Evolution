"""Compute contributor counts and cross-platform overlap for the selected models."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
import sys
sys.path.insert(0,str(ROOT / "src"))
from runtime_config import load_runtime_config, cfg_value, ensure_parent, ensure_parents
_RUNTIME_CONFIG = load_runtime_config()
import pandas as pd
import numpy as np
import re


HF_PLATFORM_CSV = cfg_value(_RUNTIME_CONFIG, "hf_platform_csv", ROOT / "data/rq0_dataset_construction/hf_contributors_deduplicated.csv")
GH_PLATFORM_CSV = cfg_value(_RUNTIME_CONFIG, "github_platform_csv", ROOT / "data/rq0_dataset_construction/github_contributors_deduplicated.csv")

HEURISTIC_CSV   = cfg_value(_RUNTIME_CONFIG, "heuristic_csv", ROOT / "data/rq0_dataset_construction/hf_github_contributor_matches.csv")
AUGMENTED_CSV   = cfg_value(_RUNTIME_CONFIG, "augmented_csv", ROOT / "data/rq0_dataset_construction/hf_user_github_profile_links.csv")


OUT_PER_MODEL       = cfg_value(_RUNTIME_CONFIG, "per_model_csv", ROOT / "results/rq0_dataset_construction/contributor_overlap_per_model_metrics.csv")
OUT_TABLE4          = cfg_value(_RUNTIME_CONFIG, "stats_csv", ROOT / "results/rq0_dataset_construction/contributor_overlap_descriptive_stats.csv")


GH_NOREPLY_RE = re.compile(r"^(?:\d+\+)?(?P<u>[^@]+)@users\.noreply\.github\.com$", re.I)
HF_NOREPLY_RE = re.compile(r"^(?:\d+\+)?(?P<u>[^@]+)@users\.noreply\.huggingface\.co$", re.I)

def norm_str(x):
    return "" if pd.isna(x) else str(x).strip()

def norm_name(x):
    x = norm_str(x).lower()
    x = re.sub(r"[^a-z0-9]+", "", x)
    return x

def norm_email(x):
    return norm_str(x).lower()

def hf_user_from_email(email: str) -> str:
    email = norm_email(email)
    m = HF_NOREPLY_RE.match(email)
    return m.group("u").strip().lower() if m else ""

def gh_user_from_email(email: str) -> str:
    email = norm_email(email)
    m = GH_NOREPLY_RE.match(email)
    return m.group("u").strip().lower() if m else ""

def safe_div(a, b):
    return float(a) / float(b) if b and b != 0 else 0.0

def desc_stats(series: pd.Series):
    series = series.dropna().astype(float)
    if len(series) == 0:
        return {"Min": 0, "Q1": 0, "Median": 0, "Q3": 0, "Max": 0, "Mean": 0}
    return {
        "Min": float(series.min()),
        "Q1": float(series.quantile(0.25)),
        "Median": float(series.quantile(0.5)),
        "Q3": float(series.quantile(0.75)),
        "Max": float(series.max()),
        "Mean": float(series.mean()),
    }

def pick_col(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None

SELECTED_MODELS_CSV = cfg_value(_RUNTIME_CONFIG, "selected_models_csv",
    ROOT / "data/rq0_dataset_construction/selected_models_dataset.csv")
selected_frame = pd.read_csv(SELECTED_MODELS_CSV, dtype=str, keep_default_na=False)
if "model_id" not in selected_frame or selected_frame["model_id"].nunique() != 148 or len(selected_frame) != 148:
    raise ValueError("Allowlist must contain exactly 148 distinct model IDs.")
selected_ids = set(selected_frame["model_id"])
input_audit = []

def read_selected(path):
    frame = pd.read_csv(path)
    frame.columns = [c.strip() for c in frame.columns]
    if "model_id" not in frame:
        raise ValueError(f"Missing model_id column: {path}")
    filtered = frame.loc[frame["model_id"].isin(selected_ids)].copy()
    input_audit.append(dict(file=str(path), original_rows=len(frame), selected_rows=len(filtered),
        excluded_rows=len(frame)-len(filtered), selected_models=filtered["model_id"].nunique()))
    return filtered

ensure_parents(OUT_PER_MODEL, OUT_TABLE4)
hf = read_selected(HF_PLATFORM_CSV)
gh = read_selected(GH_PLATFORM_CSV)

hf.columns = [c.strip() for c in hf.columns]
gh.columns = [c.strip() for c in gh.columns]

hf = hf.rename(columns={"contributor_name": "hf_name", "contributor_email": "hf_email"})
gh = gh.rename(columns={"contributor_name": "gh_name", "contributor_email": "gh_email"})


#1) BUILD CANONICAL HF CONTRIBUTORS + ALIASES
hf["hf_email_n"] = hf["hf_email"].apply(norm_email) if "hf_email" in hf.columns else ""
hf["hf_name_n"]  = hf["hf_name"].apply(norm_name) if "hf_name" in hf.columns else ""

# Canonical HF contributor identity: prefer email, else name
hf["hf_canon"] = hf.apply(
    lambda r: f"canon_email:{r['hf_email_n']}" if r["hf_email_n"] else (
        f"canon_name:{r['hf_name_n']}" if r["hf_name_n"] else ""
    ),
    axis=1
)

hf = hf[hf["hf_canon"].ne("")].copy()

# Build HF alias map
hf_alias_rows = []
for _, r in hf.iterrows():
    model_id = r["model_id"]
    canon    = r["hf_canon"]

    # alias from noreply-derived HF username
    u = hf_user_from_email(r["hf_email_n"])
    if u:
        hf_alias_rows.append((model_id, f"hf_user:{u}", canon))

    # alias from email
    if r["hf_email_n"]:
        hf_alias_rows.append((model_id, f"hf_email:{r['hf_email_n']}", canon))

    # alias from name
    if r["hf_name_n"]:
        hf_alias_rows.append((model_id, f"hf_name:{r['hf_name_n']}", canon))

hf_alias = pd.DataFrame(hf_alias_rows, columns=["model_id", "hf_alias_id", "hf_canon"]).drop_duplicates()

# HF total contributors per model
hf_counts = hf.groupby("model_id")["hf_canon"].nunique().reset_index(name="HF")

# 2) BUILD CANONICAL GH CONTRIBUTORS + STRICT ALIASES
if "contributor_login" in gh.columns:
    gh["gh_login_n"] = gh["contributor_login"].apply(lambda x: norm_str(x).lower())
else:
    gh["gh_login_n"] = ""

gh["gh_email_n"] = gh["gh_email"].apply(norm_email) if "gh_email" in gh.columns else ""
gh["gh_name_n"]  = gh["gh_name"].apply(norm_name) if "gh_name" in gh.columns else ""

def gh_canon_id(row):
    if row["gh_login_n"]:
        return f"gh_login:{row['gh_login_n']}"
    u = gh_user_from_email(row["gh_email_n"])
    if u:
        return f"gh_login:{u}"
    if row["gh_email_n"]:
        return f"gh_email:{row['gh_email_n']}"
    if row["gh_name_n"]:
        return f"gh_name:{row['gh_name_n']}"
    return ""

gh["gh_canon"] = gh.apply(gh_canon_id, axis=1)
gh = gh[gh["gh_canon"].ne("")].copy()

# GH total contributors per model
gh_counts = gh.groupby("model_id")["gh_canon"].nunique().reset_index(name="GH")

# Build strict GH alias table from actual GH platform data
gh_alias_rows = []
for _, r in gh.iterrows():
    model_id = r["model_id"]
    gh_canon = r["gh_canon"]

    # login alias
    if r["gh_login_n"]:
        gh_alias_rows.append((model_id, f"gh_login:{r['gh_login_n']}", gh_canon))

    # noreply-derived login alias
    u = gh_user_from_email(r["gh_email_n"])
    if u:
        gh_alias_rows.append((model_id, f"gh_login:{u}", gh_canon))

    # email alias
    if r["gh_email_n"]:
        gh_alias_rows.append((model_id, f"gh_email:{r['gh_email_n']}", gh_canon))

    # strict name alias only
    if r["gh_name_n"]:
        gh_alias_rows.append((model_id, f"gh_name:{r['gh_name_n']}", gh_canon))

gh_platform_alias = pd.DataFrame(
    gh_alias_rows,
    columns=["model_id", "gh_alias_id", "gh_canon"]
).drop_duplicates()


# 3) BUILD METHOD UNION MATCHES (heuristic ∪ augmented)
heu = read_selected(HEURISTIC_CSV)
aug = read_selected(AUGMENTED_CSV)

heu.columns = [c.strip() for c in heu.columns]
aug.columns = [c.strip() for c in aug.columns]

# Identify heuristic column names
heu_hf_name_col  = pick_col(heu, ["hf_name", "hf_contributor_name"])
heu_hf_email_col = pick_col(heu, ["hf_email", "hf_contributor_email"])
heu_gh_name_col  = pick_col(heu, ["gh_name", "gh_contributor_name"])
heu_gh_email_col = pick_col(heu, ["gh_email", "gh_contributor_email"])
heu_gh_login_col = pick_col(heu, ["gh_login", "gh_contributor_login", "contributor_login"])
heu_match_type_col = pick_col(heu, ["match_type"])

if heu_match_type_col is None:
    raise ValueError("Heuristic CSV must contain a 'match_type' column.")

# Keep valid heuristic matches
heu["is_match"] = (
    heu[heu_match_type_col].astype(str).str.strip().str.lower().ne("") &
    heu[heu_match_type_col].astype(str).str.strip().str.lower().ne("no_match")
)
heu = heu[heu["is_match"]].copy()

def build_hf_id(r):
    hf_email = norm_email(r[heu_hf_email_col]) if heu_hf_email_col else ""
    hf_name  = norm_name(r[heu_hf_name_col]) if heu_hf_name_col else ""

    if hf_email:
        return f"hf_email:{hf_email}"
    if hf_name:
        return f"hf_name:{hf_name}"
    return ""

def build_gh_id(r):
    gh_login = norm_str(r[heu_gh_login_col]).lower() if heu_gh_login_col else ""
    gh_email = norm_email(r[heu_gh_email_col]) if heu_gh_email_col else ""
    gh_name  = norm_name(r[heu_gh_name_col]) if heu_gh_name_col else ""

    if gh_login:
        return f"gh_login:{gh_login}"

    u = gh_user_from_email(gh_email) if gh_email else ""
    if u:
        return f"gh_login:{u}"

    if gh_email:
        return f"gh_email:{gh_email}"

    if gh_name:
        return f"gh_name:{gh_name}"

    return ""

heu["hf_id"] = heu.apply(build_hf_id, axis=1)
heu["gh_id"] = heu.apply(build_gh_id, axis=1)

heu_m = heu[
    heu["hf_id"].ne("") & heu["gh_id"].ne("")
][["model_id", "hf_id", "gh_id"]].drop_duplicates()

# Augmented matches
aug_has_link_col = pick_col(aug, ["has_github_link"])
if aug_has_link_col is None:
    raise ValueError("Augmented CSV must contain a 'has_github_link' column.")

aug["is_match"] = aug[aug_has_link_col].astype(str).str.strip().str.lower().isin(["yes", "true", "1"])
aug = aug[aug["is_match"]].copy()

aug_hf_user_col = pick_col(aug, ["hf_username"])
aug_gh_user_col = pick_col(aug, ["github_username"])

if aug_hf_user_col is None or aug_gh_user_col is None:
    raise ValueError("Augmented CSV must contain 'hf_username' and 'github_username' columns.")

aug["hf_id"] = aug[aug_hf_user_col].apply(
    lambda u: f"hf_user:{norm_str(u).lower()}" if norm_str(u) else ""
)
aug["gh_id"] = aug[aug_gh_user_col].apply(
    lambda u: f"gh_login:{norm_str(u).lower()}" if norm_str(u) else ""
)

aug_m = aug[
    aug["hf_id"].ne("") & aug["gh_id"].ne("")
][["model_id", "hf_id", "gh_id"]].drop_duplicates()

# Combined match candidates
match_union = pd.concat([heu_m, aug_m], ignore_index=True).drop_duplicates()

# 4) MAP MATCHES TO CANONICAL HF + GH
# Map HF side
match_union_mapped = match_union.merge(
    hf_alias,
    left_on=["model_id", "hf_id"],
    right_on=["model_id", "hf_alias_id"],
    how="inner"
)

# Map GH side
match_union_mapped = match_union_mapped.merge(
    gh_platform_alias,
    left_on=["model_id", "gh_id"],
    right_on=["model_id", "gh_alias_id"],
    how="inner"
)

# Conservative exact matched pairs
matched_pairs = match_union_mapped[
    ["model_id", "hf_canon", "gh_canon"]
].drop_duplicates()

# 5) INTERSECTION COUNTS FROM DEDUPED MATCHED PAIRS
i_hf_counts = (
    matched_pairs.groupby("model_id")["hf_canon"]
    .nunique()
    .reset_index(name="I_HF")
)

i_gh_counts = (
    matched_pairs.groupby("model_id")["gh_canon"]
    .nunique()
    .reset_index(name="I_GH")
)

matched_entities = i_hf_counts.merge(i_gh_counts, on="model_id", how="outer").fillna(0)
matched_entities["I_HF"] = matched_entities["I_HF"].astype(int)
matched_entities["I_GH"] = matched_entities["I_GH"].astype(int)

# Conservative overlap entity count
matched_entities["I"] = matched_entities[["I_HF", "I_GH"]].min(axis=1)


# 6) FINAL PER-MODEL METRICS
per_model = (
    hf_counts
    .merge(gh_counts, on="model_id", how="outer")
    .merge(matched_entities[["model_id", "I", "I_HF", "I_GH"]], on="model_id", how="outer")
    .fillna(0)
)

for c in ["HF", "GH", "I", "I_HF", "I_GH"]:
    per_model[c] = per_model[c].astype(int)

# Correct union
per_model["U"] = per_model["HF"] + per_model["GH"] - per_model["I"]

# Metrics
per_model["overlap_ratio"] = per_model.apply(lambda r: safe_div(r["I"], r["U"]), axis=1)
per_model["hf_coverage"]   = per_model.apply(lambda r: safe_div(r["I_HF"], r["HF"]), axis=1)
per_model["gh_coverage"]   = per_model.apply(lambda r: safe_div(r["I_GH"], r["GH"]), axis=1)

#replace 0-division results for HF==0 / GH==0 with NaN
per_model.loc[per_model["HF"] == 0, "hf_coverage"] = np.nan
per_model.loc[per_model["GH"] == 0, "gh_coverage"] = np.nan

per_model = per_model.sort_values("model_id").reset_index(drop=True)
per_model.to_csv(OUT_PER_MODEL, index=False, encoding="utf-8")

# 7) TABLE 4 DESCRIPTIVE STATS
rows = []
rows.append({"Metric": "Overlap Ratio (I / U)", **desc_stats(per_model["overlap_ratio"])})
rows.append({"Metric": "HF Coverage (I_HF / HF)", **desc_stats(per_model["hf_coverage"])})
rows.append({"Metric": "GH Coverage (I_GH / GH)", **desc_stats(per_model["gh_coverage"])})

table4 = pd.DataFrame(rows)[["Metric", "Min", "Q1", "Median", "Q3", "Max", "Mean"]]
table4.to_csv(OUT_TABLE4, index=False, encoding="utf-8")


# 8) VALIDATION
print(" Done.")
print("Per-model:", OUT_PER_MODEL)
print("Table 4:", OUT_TABLE4)

print("\nValidation:")
print("Any overlap_ratio > 1:", (per_model["overlap_ratio"] > 1).any())
print("Any hf_coverage > 1:", (per_model["hf_coverage"] > 1).dropna().any())
print("Any gh_coverage > 1:", (per_model["gh_coverage"] > 1).dropna().any())

bad_hf = per_model[per_model["hf_coverage"] > 1]
bad_gh = per_model[per_model["gh_coverage"] > 1]

if not bad_hf.empty:
    print("\nRows with hf_coverage > 1:")
    print(bad_hf[["model_id", "HF", "I", "I_HF", "hf_coverage"]].to_string(index=False))

if not bad_gh.empty:
    print("\nRows with gh_coverage > 1:")
    print(bad_gh[["model_id", "GH", "I", "I_GH", "gh_coverage"]].to_string(index=False))

mismatch = per_model[per_model["I_HF"] != per_model["I_GH"]]
print("\nRows where I_HF != I_GH:", len(mismatch))
if not mismatch.empty:
    print(mismatch[["model_id", "HF", "GH", "I_HF", "I_GH", "I"]].head(20).to_string(index=False))

# Record cohort coverage and summarize models with contributors on both platforms.
audit_dir = Path(OUT_PER_MODEL).parent
pd.DataFrame(input_audit).to_csv(audit_dir / "contributor_input_filter_audit.csv", index=False)
pair_eligible = per_model.loc[(per_model["HF"] > 0) & (per_model["GH"] > 0)].copy()
both_stats = []
for label, field in [("Overlap Ratio (I / U)", "overlap_ratio"),
                     ("HF Coverage (I_HF / HF)", "hf_coverage"),
                     ("GH Coverage (I_GH / GH)", "gh_coverage")]:
    both_stats.append({"Metric": label, "n": len(pair_eligible), **desc_stats(pair_eligible[field])})
pd.DataFrame(both_stats).to_csv(audit_dir / "contributor_overlap_both_platforms_descriptive_stats.csv", index=False)
coverage = pd.DataFrame({"model_id": sorted(selected_ids)}).merge(per_model[["model_id", "HF", "GH"]], on="model_id", how="left")
coverage["hf_records_available"] = coverage["HF"].fillna(0).gt(0)
coverage["gh_records_available"] = coverage["GH"].fillna(0).gt(0)
coverage["eligible_for_overlap"] = coverage["hf_records_available"] & coverage["gh_records_available"]
coverage.to_csv(audit_dir / "contributor_model_coverage_148.csv", index=False)
assert set(per_model["model_id"]) <= selected_ids
if any(per_model[c].dropna().gt(1).any() or per_model[c].dropna().lt(0).any() for c in ["overlap_ratio", "hf_coverage", "gh_coverage"]):
    raise ValueError("Contributor ratios outside [0,1]; inspect the identity mappings.")
print("Selected cohort:", len(selected_ids), "Both-platform records:", len(pair_eligible))
print("Ratios are fractions, not percentages. The paired-only summary is separate from the all-model summary.")
