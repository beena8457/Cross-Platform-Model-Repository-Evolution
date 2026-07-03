from pathlib import Path
import sys
sys.path.append(str(Path(__file__).resolve().parents[1]))
from runtime_config import load_runtime_config, cfg_value, ensure_parent, ensure_parents
_RUNTIME_CONFIG = load_runtime_config()
import pandas as pd
import numpy as np
import re
from rapidfuzz import fuzz



DETAIL_FILE = cfg_value(_RUNTIME_CONFIG, "detail_csv", "data/rq2_commit_change_analysis/model_card_changes_detailed.csv")
DEBUG_FILE = cfg_value(_RUNTIME_CONFIG, "debug_csv", "results/rq2_commit_change_analysis/model_card_change_extraction_debug_log.csv")



PER_MODEL_OUT = cfg_value(_RUNTIME_CONFIG, "per_model_csv", "results/rq2_commit_change_analysis/section_taxonomy_change_counts_per_model_ignore_initial.csv")
STATS_OUT = cfg_value(_RUNTIME_CONFIG, "stats_csv", "results/rq2_commit_change_analysis/section_taxonomy_change_statistics_ignore_initial.csv")
MAPPING_OUT = cfg_value(_RUNTIME_CONFIG, "mapping_csv", "data/rq2_commit_change_analysis/section_taxonomy_mapping_used.csv")

FUZZY_THRESHOLD = 88

# TAXONOMY

CLASS_MAP = {
    "Model_Overview": [
        "model card", "model details", "model description", "model overview",
        "model summary", "model information", "summary", "overview",
        "introduction", "intro", "highlights", "key features", "what is",
        "about", "tldr", "abstract", "contents", "table of contents",
        "news", "details", "model facts"
    ],
    "Usage_Inference": [
        "usage", "how to use", "quickstart", "getting started", "model usage",
        "inference", "inference example", "usage with transformers",
        "usage with huggingface transformers", "usage with sentence-transformers",
        "usage with sentence transformers", "usage with diffusers",
        "usage with autogluon", "usage with inference library",
        "usage with triton", "text embeddings inference", "tei usage",
        "transformers usage", "sentence transformers usage", "vllm usage",
        "api usage", "tool use", "agentic use", "processing long texts",
        "processing ultra-long texts", "batch inference", "load model",
        "load the model", "load pre-trained", "load pretrained",
        "tokenize", "compute token embeddings", "perform pooling",
        "normalize embeddings", "prepare input", "prepare inputs",
        "forward pass", "generate forecasts", "transcription", "translation",
        "retrieval", "reranker", "chat", "model loading", "deploying",
        "load pipe", "load image", "prediction", "visualization",
        "use with transformers", "use with llama", "use with llama3",
        "use with diffusers", "use with sentence-transformers",
        "zero-shot inference", "inference with transformers",
        "streaming generation", "reasoning levels", "processing on gpu",
        "processing from memory"
    ],
    "Installation_Setup": [
        "installation", "install", "install dependencies", "clone the repository",
        "requirements", "environment", "environment setup", "hardware",
        "software", "hardware and software", "infrastructure",
        "software integration", "running on gpu", "running on cpu",
        "cpu", "gpu", "download the model", "download codes", "imports",
        "load weights", "framework versions", "compile model",
        "optional: compile model", "setup", "deploying", "deployment",
        "sagemaker", "triton server", "api endpoints"
    ],
    "Architecture_Technical_Details": [
        "architecture", "model architecture and objective",
        "technical specifications", "technical details", "specification",
        "specs", "model type", "model version", "compute infrastructure",
        "compute", "full model architecture", "pipeline description",
        "feature map extraction", "image embeddings", "model comparison",
        "hyperparameters", "quantization", "quantization scheme",
        "quantization-aware training", "spinquant", "model directory structure",
        "detailed search relevance", "processing long texts",
        "processing ultra-long texts", "glossary", "framework versions",
        "supported languages", "language", "model sources", "documents"
    ],
    "Training": [
        "training", "training details", "training procedure",
        "training hyperparameters", "training results", "pre-training",
        "pretraining", "fine-tuning", "fine tuning", "fine-tune", "finetune",
        "train", "preprocessing", "collection process", "model pretraining",
        "pretraining data", "pre-training details", "training process",
        "model selection", "hyperparameter tuning", "quantization-aware training",
        "reproducible research", "reproducing", "train"
    ],
    "Evaluation_Benchmarks": [
        "evaluation", "evaluation results", "evaluation & performance",
        "performance", "results", "benchmark", "benchmarks",
        "benchmark evaluation", "benchmark results", "benchmark scores",
        "model performance", "metrics", "testing data, factors & metrics",
        "testing data", "factors", "our results", "inference time",
        "eval results", "mteb", "c-mteb", "wer", "grounding benchmarks",
        "image benchmark", "image benchmarks", "video benchmark",
        "video benchmarks", "agent benchmark", "agent benchmarks",
        "distilled model evaluation", "open llm leaderboard evaluation results",
        "performance recommendations", "base performance", "noise robustness",
        "telephony audio performance", "quantitative analysis"
    ],
    "Data_Datasets": [
        "data", "dataset", "datasets", "training data", "training datasets",
        "evaluation datasets", "data mission statement", "documents",
        "corpus", "corpora", "pre-training corpora", "training data summary",
        "supported languages", "available checkpoints", "model downloads",
        "data visualization", "deepfashion2", "face", "hand", "person",
        "conll", "dataset statistics"
    ],
    "Applications_Intended_Use": [
        "intended use", "intended uses", "model use", "uses", "use",
        "direct use", "downstream use", "use case", "use cases",
        "applications", "task", "tasks", "evaluated use",
        "image classification", "speaker diarization", "speaker verification",
        "voice activity detection", "overlapped speech detection",
        "resegmentation", "zero-shot text classification",
        "zero-shot image classification", "sentiment analysis",
        "nli-based zero shot text classification", "feature map extraction",
        "reranker", "retrieval task", "classification"
    ],
    "Limitations_Risks_Safety": [
        "limitations", "limitations and bias", "bias and fairness",
        "bias", "risks", "bias, risks, and limitations",
        "ethical considerations", "ethical considerations and limitations",
        "broader implications", "responsibility & safety",
        "responsible deployment", "responsible deployment",
        "critical risks", "critical and other risks", "safety", "security",
        "privacy", "unsafe files", "misuse", "malicious use",
        "out-of-scope use", "out-of-scope use cases",
        "sensitive use", "child safety", "cyber security",
        "fairness", "disclaimer", "reporting issues",
        "acceptable use policy", "community license agreement",
        "license and terms of use", "license summary"
    ],
    "Licensing_Citation_Authorship": [
        "citation", "citations", "citation instructions", "bibtex",
        "bibtex entry and citation info", "citation information",
        "references", "reference", "citing", "citing & authors",
        "license", "licenses", "creative commons attribution",
        "license/terms of use", "license and terms of use",
        "model card authors", "model card contact", "author", "authors",
        "contact", "contact and information", "acknowledgment",
        "acknowledgement", "acknowledgments", "acknowledgements",
        "contributors", "paper", "referencing", "about us", "questions?"
    ],
    "Resources_Community": [
        "news", "model list", "models", "releases", "available checkpoints",
        "additional resources", "key resources", "faq", "frequently asked questions",
        "support", "community", "community models", "demo spaces",
        "hosted inference api", "cloud api services", "invitation to evaluate",
        "updates", "update history", "branches", "supported branches",
        "deprecated branches", "more information", "further information",
        "join the nomic community", "get in touch", "contact"
    ],
    "Examples_Demos": [
        "example", "examples", "example usage", "demo", "python code", "cli",
        "onnx runtime", "inference examples", "example pipeline",
        "full classification example", "sample code", "basic usage",
        "advanced usage", "api usage notebook", "using the pytorch model",
        "using pure transformers", "in haystack", "in farm",
        "in transformers", "masked language modeling prediction example",
        "usage recommendations", "demo", "predict labels", "restore punctuation",
        "generate, display, and save audio files in a loop",
        "how to get started with the model"
    ]
}

CATEGORY_ORDER = list(CLASS_MAP.keys()) + ["Artifacts_Noise"]

# NORMALIZATION + CLASSIFIER

def normalize_text(s):
    s = str(s or "").strip().lower()
    s = re.sub(r"<.*?>", " ", s)
    s = s.replace("**", " ").replace("`", " ")
    s = re.sub(r"[_]+", " ", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def is_noise_heading(text):
    t = normalize_text(text)

    if not t:
        return True

    if re.fullmatch(r"[\d\s\[\]\(\)\{\}\.,:;\'\"_\-\+\=/\\%]+", t):
        return True

    noise_patterns = [
        r"torch\.size",
        r"tensor\(",
        r"^\[\[.*\]\]$",
        r"^\[.*\]$",
        r"^'.*':\s*\[.*\]$",
        r"^'.*':\s*.*$",
        r"^\d+(\.\d+)?$",
        r"^e\.g\.:?$",
        r"^or equivalently",
        r"^output is ",
        r"^encoded_input\s*=",
        r"^model\s*=",
        r"^text\s*=",
        r"^scores?\s*[:=]",
        r"^sim scores",
        r"^dense_scores",
        r"^sparse_scores",
        r"^hybrid_scores",
        r"^load_in_8bit",
        r"^load_in_4bit",
        r"^strict:",
        r"^adapter:",
        r"^lora_",
        r"^resume_from_checkpoint",
        r"^out-",
        r"^min_pixels",
        r"^max_pixels",
        r"^processor\s*=",
        r"^llm_cfg\s*=",
        r"^context must be either",
        r"^chronos-bolt models generate quantile forecasts",
        r"^the default range for the number of visual tokens",
        r"^you can set min_pixels",
        r"^the queries and documents to embed",
        r"^each query must come with",
        r"^no need to add instruction",
        r"^for tasks other than retrieval",
        r"^for retrieval task",
        r"^for s2p",
        r"^doc[s]?\s+do not need any prompts",
        r"^by default",
        r"^will save under",
        r"^step \d",
        r"^\d+\.\s",
        r"^\d+\.\d+\s",
        r"^pt$",
        r"^# tf$",
        r"^cpu$",
        r"^gpu$",
    ]

    for pat in noise_patterns:
        if re.search(pat, t):
            return True

    if ("=" in t and len(t.split()) > 2) or ("::" in t):
        return True

    if len(t) < 3:
        return True

    alpha_count = sum(ch.isalpha() for ch in t)
    nonspace_count = sum(not ch.isspace() for ch in t)

    if nonspace_count > 0 and alpha_count / nonspace_count < 0.2:
        return True

    return False


def assign_primary_class(text):
    text_norm = normalize_text(text)

    if is_noise_heading(text_norm):
        return "Artifacts_Noise"

    matched_classes = set()

    for cls, keywords in CLASS_MAP.items():
        for kw in keywords:
            kw_norm = normalize_text(kw)

            if text_norm == kw_norm or kw_norm in text_norm:
                matched_classes.add(cls)

    if matched_classes:
        return sorted(matched_classes)[0]

    best_cls = "Artifacts_Noise"
    best_score = 0

    for cls, keywords in CLASS_MAP.items():
        for kw in keywords:
            score = fuzz.partial_ratio(normalize_text(kw), text_norm)
            if score > best_score:
                best_score = score
                best_cls = cls

    if best_score >= FUZZY_THRESHOLD:
        return best_cls

    return "Artifacts_Noise"


def get_best_section_text(row):
    """
    Use the most specific available heading:
    subsubsection > subsection > section
    """
    for col in ["subsubsection", "subsection", "section"]:
        val = row.get(col, np.nan)

        if pd.notna(val) and str(val).strip():
            return str(val).strip()

    return ""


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

for col in ["section", "subsection", "subsubsection"]:
    if col not in df.columns:
        df[col] = np.nan


section_rows = []

for _, row in df.iterrows():
    model_id = row["model_id"]
    commit = row.get("commit", "")
    date = row.get("date", pd.NaT)
    change_type = row.get("change_type", "update")

    section_text = get_best_section_text(row)

    if not section_text:
        continue

    section_category = assign_primary_class(section_text)

    section_rows.append({
        "model_id": model_id,
        "commit": commit,
        "date": date,
        "change_type": change_type,
        "section_text": section_text,
        "section_category": section_category
    })

sections = pd.DataFrame(section_rows)

if sections.empty:
    print("No section/subsection/subsubsection changes found.")
    raise SystemExit



mapping_table = (
    sections[[
        "model_id",
        "section_text",
        "section_category"
    ]]
    .drop_duplicates()
    .sort_values([
        "model_id",
        "section_category",
        "section_text"
    ])
)

ensure_parent(MAPPING_OUT)
mapping_table.to_csv(MAPPING_OUT, index=False)
print(f"Section mapping saved to: {MAPPING_OUT}")


section_unique = (
    sections[["model_id", "commit", "date", "change_type", "section_category"]]
    .drop_duplicates()
    .sort_values(["model_id", "section_category", "date", "commit"])
)

# First occurrence of each section category per model = initial addition
section_unique["event_number"] = (
    section_unique
    .groupby(["model_id", "section_category"])
    .cumcount()
)

# Real updates only after first appearance
real_section_changes = section_unique[
    section_unique["event_number"] > 0
].copy()



readme_changes_with_section_taxonomy_change = (
    real_section_changes[["model_id", "commit"]]
    .drop_duplicates()
    .groupby("model_id")
    .size()
    .reset_index(name="readme_changes_with_section_taxonomy_change")
)



per_model_counts = (
    real_section_changes
    .groupby(["model_id", "section_category"])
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
            columns="section_category",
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
    "changes_found"
]

for col in required_debug_cols:
    if col not in debug_base.columns:
        debug_base[col] = "" if col == "status" else 0

debug_base = debug_base[required_debug_cols].copy()

debug_base = debug_base.rename(columns={
    "changes_found": "total_readme_changes"
})

for col in ["total_commits_found", "total_readme_changes"]:
    debug_base[col] = pd.to_numeric(
        debug_base[col],
        errors="coerce"
    ).fillna(0).astype(int)



per_model_final = debug_base.merge(
    pivot[["model_id"] + CATEGORY_ORDER],
    on="model_id",
    how="left"
)

per_model_final = per_model_final.merge(
    readme_changes_with_section_taxonomy_change,
    on="model_id",
    how="left"
)

per_model_final["readme_changes_with_section_taxonomy_change"] = (
    per_model_final["readme_changes_with_section_taxonomy_change"]
    .fillna(0)
    .astype(int)
)

# NA = category never appeared for that model
# 0 = category appeared initially but never updated later
# >0 = category updated after initial appearance

appeared_pairs = (
    section_unique[["model_id", "section_category"]]
    .drop_duplicates()
)

for cat in CATEGORY_ORDER:
    appeared_models = set(
        appeared_pairs.loc[
            appeared_pairs["section_category"] == cat,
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


final_cols = [
    "model_id",
    "status",
    "total_readme_changes",
    "readme_changes_with_section_taxonomy_change",
    "total_commits_found"
] + CATEGORY_ORDER

per_model_final = per_model_final[final_cols]

ensure_parent(PER_MODEL_OUT)
per_model_final.to_csv(PER_MODEL_OUT, index=False)
print(f"Per-model section taxonomy table saved to: {PER_MODEL_OUT}")



stats_rows = []

for cat in CATEGORY_ORDER:
    series = pd.to_numeric(per_model_final[cat], errors="coerce")
    non_na = series.dropna()

    stats_rows.append({
        "section_category": cat,
        "total_changes_after_ignoring_initial": non_na.sum(),
        "models_where_category_appeared": len(non_na),
        "models_changed_after_initial": (non_na > 0).sum(),
        "models_only_initial_added": (non_na == 0).sum(),
        "models_category_not_available_NA": series.isna().sum(),
        "min_value": non_na.min() if len(non_na) else np.nan,
        "q1": non_na.quantile(0.25) if len(non_na) else np.nan,
        "median": non_na.quantile(0.50) if len(non_na) else np.nan,
        "q3": non_na.quantile(0.75) if len(non_na) else np.nan,
        "max_value": non_na.max() if len(non_na) else np.nan,
        "mean_value": non_na.mean() if len(non_na) else np.nan
    })

stats = pd.DataFrame(stats_rows)

stats = stats.sort_values(
    by=["total_changes_after_ignoring_initial", "models_changed_after_initial"],
    ascending=False
)

ensure_parent(STATS_OUT)
stats.to_csv(STATS_OUT, index=False)
print(f"Section taxonomy statistics saved to: {STATS_OUT}")

print("\nDone.")