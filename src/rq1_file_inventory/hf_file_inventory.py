from pathlib import Path
import sys
sys.path.append(str(Path(__file__).resolve().parents[1]))
from runtime_config import load_runtime_config, cfg_value, ensure_parent, ensure_parents
_RUNTIME_CONFIG = load_runtime_config()
import os
import pandas as pd
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed

HF_TOKEN = os.getenv("HF_TOKEN", "").strip()   # optional for public models
HF_HEADERS = {"Authorization": f"Bearer {HF_TOKEN}"} if HF_TOKEN else {}
HF_MODEL_API = "https://huggingface.co/api/models/{}"



def categorize_file(file_path: str) -> str:
    file_path_lower = file_path.lower().replace("\\", "/")
    file_name = os.path.basename(file_path_lower)
    path_parts = [p for p in file_path_lower.split("/") if p]

    # 0) SPECIAL EXACT MATCH OVERRIDES
    if (
        ".github/workflows/" in file_path_lower
        or ".circleci/" in file_path_lower
        or file_name in {
            ".gitlab-ci.yml",
            ".gitlab-ci.yaml",
            ".travis.yml",
            "azure-pipelines.yml",
            "azure-pipelines.yaml",
            "jenkinsfile"
        }
    ):
        return "CI/CD"

    if file_name in {
        "requirements.txt",
        "requirements-dev.txt",
        "pipfile",
        "pipfile.lock",
        "pyproject.toml",
        "poetry.lock",
        "package.json",
        "package-lock.json",
        "yarn.lock",
        "environment.yml",
        "environment.yaml",
        "conda.yml",
        "conda.yaml"
    }:
        return "Dependencies"

    if file_name in {"dockerfile", "makefile"}:
        return "Environment Setup"

    if file_name in {
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.txt",
        "merges.txt"
    }:
        return "Configuration & Metadata"

    # 1) EXTENSION-BASED RULES
    code_exts = (
        ".py", ".ipynb", ".cpp", ".c", ".cc", ".h", ".hpp", ".cu", ".cuh",
        ".java", ".js", ".ts", ".go", ".rs", ".rb", ".php", ".swift", ".kt",
        ".m", ".scala", ".pl", ".r"
    )

    doc_exts = (
        ".md", ".rst", ".txt"
    )

    config_exts = (
        ".json", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".xml"
    )

    weight_exts = (
        ".h5", ".bin", ".pt", ".pth", ".onnx", ".safetensors",
        ".pb", ".tflite", ".gguf", ".msgpack"
    )

    env_exts = (
        ".sh", ".ps1", ".bat", ".dockerfile"
    )

    dependency_exts = (
        ".lock", ".whl"
    )

    if file_path_lower.endswith(code_exts):
        return "Code & Headers"

    if file_path_lower.endswith(doc_exts):
        return "Documentation & Model Cards"

    if file_path_lower.endswith(config_exts):
        return "Configuration & Metadata"

    if file_path_lower.endswith(env_exts):
        return "Environment Setup"

    if (
        file_path_lower.endswith(weight_exts)
        or ".data-00000-of-" in file_path_lower
        or file_path_lower.endswith(".index")
        or file_path_lower.endswith(".meta")
        or file_path_lower.endswith(".meta.gz")
    ):
        return "Model Weights & Checkpoints"

    if file_path_lower.endswith(dependency_exts):
        return "Dependencies"

    # 2) REMAINING FILENAME-BASED RULES-
    if "readme" in file_name:
        return "Documentation & Model Cards"

    if "model_card" in file_name and file_path_lower.endswith((".md", ".rst", ".txt")):
        return "Documentation & Model Cards"

    # 3) FOLDER/PATH-BASED RULES
    if any(part in {"docker", ".devcontainer", "environment", "env", "install", "setup"} for part in path_parts):
        return "Environment Setup"

    if any(part in {"config", "configs", "settings"} for part in path_parts):
        return "Configuration & Metadata"

    if any(part in {"checkpoint", "checkpoints", "ckpt"} for part in path_parts):
        return "Model Weights & Checkpoints"

    if any(part in {"docs", "examples", "tutorials"} for part in path_parts):
        return "Documentation & Model Cards"

    return "Other"


def guess_extension(rel_path: str) -> str:
    base = os.path.basename(rel_path)

    # handle dotfiles like .gitignore
    if base.startswith(".") and "." not in base[1:]:
        return base.lower()

    _, ext = os.path.splitext(base)
    return ext.lower() if ext else "(no_ext)"

# Extract file inventory from Hugging Face model repo (API)
def analyze_hf_model_file_inventory(model_id: str) -> pd.DataFrame:
    url = HF_MODEL_API.format(model_id)

    try:
        r = requests.get(url, headers=HF_HEADERS, timeout=20)
        if r.status_code != 200:
            print(f"[HF] Failed {model_id}: HTTP {r.status_code}")
            return pd.DataFrame()

        data = r.json()
        siblings = data.get("siblings", [])

        if not siblings:
            return pd.DataFrame()

        rows = []
        for f in siblings:
            path = f.get("rfilename")
            if not path:
                continue

            rows.append({
                "model_id": model_id,
                "file_path": path,
                "category": categorize_file(path),
                "file_extension": guess_extension(path)
            })

        return pd.DataFrame(rows)

    except Exception as e:
        print(f"[HF] Error {model_id}: {e}")
        return pd.DataFrame()


if __name__ == "__main__":
    INPUT_CSV = cfg_value(_RUNTIME_CONFIG, "input_csv", "data/rq0_dataset_construction/selected_models_dataset.csv")
    OUT_CSV = cfg_value(_RUNTIME_CONFIG, "output_csv", "data/rq1_file_inventory/hf_file_inventory_long.csv")

    df_input = pd.read_csv(INPUT_CSV)
    model_ids = [m for m in df_input["model_id"].dropna().astype(str).tolist()]

    output_dfs = []

    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = {
            executor.submit(analyze_hf_model_file_inventory, mid): mid
            for mid in model_ids
        }

        for future in as_completed(futures):
            mid = futures[future]
            try:
                df_files = future.result()
                if not df_files.empty:
                    output_dfs.append(df_files)
                    print(f"✅ Processed HF model: {mid} ({len(df_files)} files)")
            except Exception as e:
                print(f"[HF] Error processing {mid}: {e}")

    if output_dfs:
        final_df = pd.concat(output_dfs, ignore_index=True)
    else:
        final_df = pd.DataFrame(columns=["model_id", "file_path", "category", "file_extension"])

    ensure_parent(OUT_CSV)
    final_df.to_csv(OUT_CSV, index=False)
    print(f"\n✅ Saved HF file inventory to: {OUT_CSV}")



# code to get count of categories per model from inventory 

import pandas as pd

INPUT_FILE = cfg_value(_RUNTIME_CONFIG, "inventory_input_csv", "data/rq1_file_inventory/hf_file_inventory_long.csv")
OUTPUT_FILE = cfg_value(_RUNTIME_CONFIG, "counts_output_csv", "results/rq1_file_inventory/hf_file_category_counts_per_model.csv")

df = pd.read_csv(INPUT_FILE)

# group and count
df_counts = (
    df.groupby(["model_id", "category"])
      .size()
      .unstack(fill_value=0)
      .reset_index()
)

# optional: reorder columns
columns_order = [
    "model_id",
    "CI/CD",
    "Code & Headers",
    "Configuration & Metadata",
    "Dependencies",
    "Documentation & Model Cards",
    "Environment Setup",
    "Model Weights & Checkpoints",
    "Other"
]

for col in columns_order:
    if col not in df_counts.columns:
        df_counts[col] = 0

df_counts = df_counts[columns_order]

ensure_parent(OUTPUT_FILE)
df_counts.to_csv(OUTPUT_FILE, index=False)
print("Saved:", OUTPUT_FILE)