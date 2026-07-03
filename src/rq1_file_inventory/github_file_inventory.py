#code to extract all github repos files and categorized them

from pathlib import Path
import sys
sys.path.append(str(Path(__file__).resolve().parents[1]))
from runtime_config import load_runtime_config, cfg_value, ensure_parent, ensure_parents
_RUNTIME_CONFIG = load_runtime_config()
import os
import subprocess
import tempfile
import shutil
import pandas as pd
import stat
from concurrent.futures import ThreadPoolExecutor, as_completed

GITHUB_TOKEN = os.getenv("GITHUB_TOKEN", "").strip()
MAX_WORKERS = int(cfg_value(_RUNTIME_CONFIG, "max_workers", 4))

INPUT_CSV = cfg_value(_RUNTIME_CONFIG, "input_csv", "data/rq1_file_inventory/github_repositories_selected.csv")
OUTPUT_CSV = cfg_value(_RUNTIME_CONFIG, "output_csv", "data/rq1_file_inventory/github_file_inventory_long.csv")
FAILED_CSV = cfg_value(_RUNTIME_CONFIG, "failed_csv", "results/rq1_file_inventory/github_file_inventory_failed.csv")


def handle_remove_readonly(func, path, exc):
    try:
        os.chmod(path, stat.S_IWRITE)
        func(path)
    except Exception:
        pass


def safe_rmtree(path):
    if os.path.exists(path):
        shutil.rmtree(path, onerror=handle_remove_readonly)


def run_cmd(cmd, cwd=None, timeout=None):
    result = subprocess.run(
        cmd,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        timeout=timeout
    )
    return result.returncode, result.stdout.strip(), result.stderr.strip()


def build_clone_url(repo_url: str) -> str:
    repo_url = repo_url.strip()
    if not GITHUB_TOKEN:
        return repo_url
    return repo_url.replace("https://", f"https://x-access-token:{GITHUB_TOKEN}@", 1)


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

    # 1) EXTENSION-BASED RULES-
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

    # 2) REMAINING FILENAME-BASED RULES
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

    if base.startswith(".") and "." not in base[1:]:
        return base.lower()

    _, ext = os.path.splitext(base)
    return ext.lower() if ext else "(no_ext)"


def clone_repo_no_checkout(repo_url, repo_path):
    clone_url = build_clone_url(repo_url)

    code, out, err = run_cmd(
        ["git", "-c", "http.version=HTTP/1.1", "clone", "--no-checkout", clone_url, repo_path],
        timeout=3600
    )
    if code != 0:
        raise RuntimeError(err if err else f"Failed to clone {repo_url}")


def get_repo_file_inventory(repo_path):
    code, out, err = run_cmd(
        ["git", "ls-tree", "-r", "--name-only", "HEAD"],
        cwd=repo_path,
        timeout=3600
    )
    if code != 0:
        raise RuntimeError(err if err else "Failed to list repo files")

    return [line.strip() for line in out.splitlines() if line.strip()]


def analyze_repo_file_inventory(model_id, repo_url):
    temp_dir = tempfile.mkdtemp(prefix="repo_inventory_")
    repo_name = repo_url.rstrip("/").split("/")[-1]
    repo_path = os.path.join(temp_dir, repo_name)

    try:
        clone_repo_no_checkout(repo_url, repo_path)
        file_paths = get_repo_file_inventory(repo_path)

        rows = []
        for rel_path in file_paths:
            rows.append({
                "model_id": model_id,
                "repo": repo_url,
                "file_path": rel_path,
                "category": categorize_file(rel_path),
                "file_extension": guess_extension(rel_path)
            })

        return pd.DataFrame(rows), None

    except Exception as e:
        return pd.DataFrame(), str(e)

    finally:
        safe_rmtree(temp_dir)


if __name__ == "__main__":
    df_input = pd.read_csv(INPUT_CSV)
    df_input.columns = df_input.columns.str.strip()

    required_cols = ["model_id", "github_repos"]
    for col in required_cols:
        if col not in df_input.columns:
            raise ValueError(f"Missing required column: {col}")

    repo_entries = []
    seen = set()

    for _, row in df_input.iterrows():
        model_id = str(row["model_id"]).strip()
        repo_url = str(row["github_repos"]).strip()

        if not repo_url or repo_url.lower() == "nan":
            continue

        key = (model_id, repo_url)
        if key not in seen:
            seen.add(key)
            repo_entries.append(key)

    output_dfs = []
    failed_rows = []

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {
            executor.submit(analyze_repo_file_inventory, model_id, url): (model_id, url)
            for model_id, url in repo_entries
        }

        for future in as_completed(futures):
            model_id, url = futures[future]
            try:
                df_stats, error = future.result()
                if error:
                    failed_rows.append({
                        "model_id": model_id,
                        "github_repos": url,
                        "error": error
                    })
                    print(f"[FAILED] {model_id} -> {url}\n{error}\n")
                else:
                    if not df_stats.empty:
                        output_dfs.append(df_stats)
                    print(f"[OK] {model_id} -> {url} ({len(df_stats)} files)")
            except Exception as e:
                failed_rows.append({
                    "model_id": model_id,
                    "github_repos": url,
                    "error": str(e)
                })
                print(f"[FAILED] {model_id} -> {url}\n{e}\n")

    if output_dfs:
        final_df = pd.concat(output_dfs, ignore_index=True)
    else:
        final_df = pd.DataFrame(columns=[
            "model_id", "repo", "file_path", "category", "file_extension"
        ])

    ensure_parent(OUTPUT_CSV)
    final_df.to_csv(OUTPUT_CSV, index=False)
    print(f"Saved repo file inventory to: {OUTPUT_CSV}")

    if failed_rows:
        failed_df = pd.DataFrame(failed_rows)
        ensure_parent(FAILED_CSV)
        failed_df.to_csv(FAILED_CSV, index=False)
        print(f"Saved failures to: {FAILED_CSV}")




# code to get count of categories per model from inventory 

import pandas as pd

INPUT_FILE = cfg_value(_RUNTIME_CONFIG, "inventory_input_csv", OUTPUT_CSV)
OUTPUT_FILE = cfg_value(_RUNTIME_CONFIG, "counts_output_csv", "results/rq1_file_inventory/github_file_category_counts_per_model.csv")

df = pd.read_csv(INPUT_FILE)

# group and count
df_counts = (
    df.groupby(["repo", "model_id", "category"])
      .size()
      .unstack(fill_value=0)
      .reset_index()
)

columns_order = [
    "repo", "model_id",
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