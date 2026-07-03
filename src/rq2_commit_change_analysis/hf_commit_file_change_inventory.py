#Code to extract HF commit Files changes for each model repo


from pathlib import Path
import sys
sys.path.append(str(Path(__file__).resolve().parents[1]))
from runtime_config import load_runtime_config, cfg_value, ensure_parent, ensure_parents
_RUNTIME_CONFIG = load_runtime_config()
import os
import stat
import shutil
import tempfile
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd

INPUT_CSV = cfg_value(_RUNTIME_CONFIG, "input_csv", "results/rq1_file_inventory/hf_file_category_counts_per_model.csv")

OUTPUT_CSV = cfg_value(_RUNTIME_CONFIG, "output_csv", "data/rq2_commit_change_analysis/hf_file_commit_history_until_2025_11_30.csv")
FAILED_CSV = cfg_value(_RUNTIME_CONFIG, "failed_csv", "results/rq2_commit_change_analysis/hf_file_commit_history_failures_until_2025_11_30.csv")
AUDIT_CSV = cfg_value(_RUNTIME_CONFIG, "audit_csv", "results/rq2_commit_change_analysis/hf_commit_collection_audit_until_2025_11_30.csv")

MAX_WORKERS = int(cfg_value(_RUNTIME_CONFIG, "max_workers", 2))
CUTOFF_DATE = cfg_value(_RUNTIME_CONFIG, "cutoff_date", "2025-11-30 23:59:59")
MISSING_HASH_SAMPLE_SIZE = 20
CLONE_RETRIES = 3

HF_TOKEN = os.getenv("HF_TOKEN", "").strip()


def handle_remove_readonly(func, path, exc):
    try:
        os.chmod(path, stat.S_IWRITE)
        func(path)
    except Exception:
        pass


def safe_rmtree(path):
    if os.path.exists(path):
        shutil.rmtree(path, onerror=handle_remove_readonly)


def run_cmd(cmd, cwd=None):
    result = subprocess.run(
        cmd,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False
    )
    return result.returncode, result.stdout.strip(), result.stderr.strip()


def normalize_model_id(model_id: str) -> str:
    if not isinstance(model_id, str):
        return ""
    return model_id.strip().strip("/")


def safe_repo_folder_name(model_id: str) -> str:
    return model_id.replace("/", "__").replace(".", "_")


def build_hf_clone_url(model_id: str) -> str:
    model_id = normalize_model_id(model_id)

    if not model_id:
        return ""

    if HF_TOKEN:
        return f"https://user:{HF_TOKEN}@huggingface.co/{model_id}"

    return f"https://huggingface.co/{model_id}"


def categorize_file(file_path: str) -> str:
    file_path_lower = file_path.lower().replace("\\", "/")
    file_name = os.path.basename(file_path_lower)
    path_parts = [p for p in file_path_lower.split("/") if p]


    # 0) SPECIAL EXACT/PATH OVERRIDES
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
        ".bin", ".pt", ".pth", ".ckpt", ".onnx", ".safetensors", ".h5",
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


def clone_repo(model_id, repo_path):
    clone_url = build_hf_clone_url(model_id)
    last_error = None

    for attempt in range(1, CLONE_RETRIES + 1):
        safe_rmtree(repo_path)

        cmd = [
            "git",
            "-c", "http.version=HTTP/1.1",
            "-c", "http.postBuffer=524288000",
            "-c", "core.compression=0",
            "clone",
            "--no-checkout",
            "--filter=blob:none",
            "--single-branch",
            clone_url,
            repo_path
        ]

        code, out, err = run_cmd(cmd)

        if code == 0:
            return

        last_error = err if err else out
        print(f"[Clone retry {attempt}/{CLONE_RETRIES}] {model_id}\n{last_error}\n")
        time.sleep(3 * attempt)

    raise RuntimeError(last_error if last_error else f"Failed to clone HF repo: {model_id}")


def list_tracked_files(repo_path):
    code, out, err = run_cmd(["git", "ls-tree", "-r", "--name-only", "HEAD"], cwd=repo_path)
    if code != 0:
        raise RuntimeError(err if err else "Failed to list tracked files")
    return [line.strip() for line in out.splitlines() if line.strip()]


def get_file_commit_hashes_and_dates(repo_path, file_path, cutoff_date=None):
    cmd = ["git", "log", "--follow", "--format=%H|%ad", "--date=short"]

    if cutoff_date:
        cmd.extend(["--before", cutoff_date])

    cmd.extend(["--", file_path])

    code, out, err = run_cmd(cmd, cwd=repo_path)

    if code != 0:
        return [], []

    seen_hashes = set()
    commit_hashes = []
    commit_dates = []

    for line in out.splitlines():
        line = line.strip()
        if not line or "|" not in line:
            continue

        commit_hash, commit_date = line.split("|", 1)
        commit_hash = commit_hash.strip()
        commit_date = commit_date.strip()

        if commit_hash not in seen_hashes:
            seen_hashes.add(commit_hash)
            commit_hashes.append(commit_hash)
            commit_dates.append(commit_date)

    return commit_hashes, commit_dates


def get_all_repo_commit_hashes(repo_path, cutoff_date=None):
    cmd = ["git", "rev-list", "--all"]
    if cutoff_date:
        cmd.extend(["--before", cutoff_date])

    code, out, err = run_cmd(cmd, cwd=repo_path)

    if code != 0:
        raise RuntimeError(err if err else "Failed to get full commit list")

    return [line.strip() for line in out.splitlines() if line.strip()]


def get_commit_datetime(repo_path, commit_hash):
    code, out, err = run_cmd(["git", "show", "-s", "--format=%ci", commit_hash], cwd=repo_path)
    return out.strip() if code == 0 else ""


def get_commit_subject(repo_path, commit_hash):
    code, out, err = run_cmd(["git", "show", "-s", "--format=%s", commit_hash], cwd=repo_path)
    return out.strip() if code == 0 else ""


def get_commit_changed_files(repo_path, commit_hash):
    code, out, err = run_cmd(
        ["git", "diff-tree", "--no-commit-id", "--name-only", "-r", commit_hash],
        cwd=repo_path
    )
    if code != 0:
        return []
    return [x.strip() for x in out.splitlines() if x.strip()]


def get_commit_parent_count(repo_path, commit_hash):
    code, out, err = run_cmd(
        ["git", "rev-list", "--parents", "-n", "1", commit_hash],
        cwd=repo_path
    )
    if code != 0 or not out.strip():
        return 0

    parts = out.strip().split()
    return max(0, len(parts) - 1)


def classify_missing_commit(repo_path, commit_hash, cutoff_date=None):
    commit_datetime = get_commit_datetime(repo_path, commit_hash)
    subject = get_commit_subject(repo_path, commit_hash)
    changed_files = get_commit_changed_files(repo_path, commit_hash)
    parent_count = get_commit_parent_count(repo_path, commit_hash)

    if cutoff_date and commit_datetime and commit_datetime > cutoff_date:
        return "After cutoff date"

    if parent_count > 1:
        return "Merge commit"

    if len(changed_files) == 0:
        return "No file-level changes"

    lowered = subject.lower()
    if lowered.startswith("merge ") or lowered.startswith("merge pull request"):
        return "Merge commit"

    return "Not captured by file-history extraction"



def extract_repo_file_commit_history(model_id, cutoff_date=None):
    temp_dir = tempfile.mkdtemp(prefix="hf_repo_hist_")
    repo_folder = safe_repo_folder_name(model_id)
    repo_path = os.path.join(temp_dir, repo_folder)

    try:
        clone_repo(model_id, repo_path)
        files = list_tracked_files(repo_path)

        rows = []
        temp_rows = []
        repo_total_file_commit_events = 0
        captured_hashes_set = set()

        for file_path in files:
            commit_hashes, commit_dates = get_file_commit_hashes_and_dates(
                repo_path, file_path, cutoff_date=cutoff_date
            )
            commits_changed = len(commit_hashes)

            if commits_changed == 0:
                continue

            captured_hashes_set.update(commit_hashes)

            temp_rows.append({
                "model_id": model_id,
                "file_path": file_path,
                "category": categorize_file(file_path),
                "commits_changed": commits_changed,
                "commit_hashes": ", ".join(commit_hashes),
                "commit_dates": ", ".join(commit_dates),
            })
            repo_total_file_commit_events += commits_changed

        for row in temp_rows:
            percent = 0.0
            if repo_total_file_commit_events > 0:
                percent = round((row["commits_changed"] / repo_total_file_commit_events) * 100, 2)

            rows.append({
                "model_id": model_id,
                "file_path": row["file_path"],
                "category": row["category"],
                "commits_changed": row["commits_changed"],
                "percent_commits_changed": percent,
                "commit_hashes": row["commit_hashes"],
                "commit_dates": row["commit_dates"],
            })

        all_repo_hashes = get_all_repo_commit_hashes(repo_path, cutoff_date=cutoff_date)
        all_repo_hashes_set = set(all_repo_hashes)

        missing_hashes = sorted(all_repo_hashes_set - captured_hashes_set)
        sample_missing_hashes = missing_hashes[:MISSING_HASH_SAMPLE_SIZE]
        sample_missing_reasons = [
            classify_missing_commit(repo_path, h, cutoff_date=cutoff_date)
            for h in sample_missing_hashes
        ]

        audit_row = {
            "model_id": model_id,
            "cutoff_date": cutoff_date if cutoff_date else "",
            "original_repo_commits": len(all_repo_hashes_set),
            "captured_unique_hashes": len(captured_hashes_set),
            "missing_commits_count": len(missing_hashes),
            "missing_commit_hashes_sample": ", ".join(sample_missing_hashes),
            "missing_commit_reasons_sample": " | ".join(
                [f"{h[:10]}...: {r}" for h, r in zip(sample_missing_hashes, sample_missing_reasons)]
            )
        }

        return rows, audit_row, None

    except Exception as e:
        return [], None, str(e)

    finally:
        safe_rmtree(temp_dir)



def main():
    df_input = pd.read_csv(INPUT_CSV)
    df_input.columns = df_input.columns.str.strip()

    if "model_id" not in df_input.columns:
        raise ValueError("Missing required column: model_id")

    model_ids = []
    seen = set()

    for _, row in df_input.iterrows():
        model_id = normalize_model_id(row["model_id"])
        if model_id and model_id not in seen:
            seen.add(model_id)
            model_ids.append(model_id)

    all_rows = []
    all_audit_rows = []
    failed_rows = []

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {
            executor.submit(extract_repo_file_commit_history, model_id, CUTOFF_DATE): model_id
            for model_id in model_ids
        }

        for future in as_completed(futures):
            model_id = futures[future]
            try:
                rows, audit_row, error = future.result()

                if error:
                    failed_rows.append({
                        "model_id": model_id,
                        "error": error
                    })
                    print(f"[FAILED] {model_id}\n{error}\n")
                else:
                    all_rows.extend(rows)
                    if audit_row is not None:
                        all_audit_rows.append(audit_row)
                    print(f"[OK] {model_id} ({len(rows)} files with history)")
            except Exception as e:
                failed_rows.append({
                    "model_id": model_id,
                    "error": str(e)
                })
                print(f"[FAILED] {model_id}\n{e}\n")

    out_df = pd.DataFrame(all_rows, columns=[
        "model_id",
        "file_path",
        "category",
        "commits_changed",
        "percent_commits_changed",
        "commit_hashes",
        "commit_dates"
    ])
    ensure_parent(OUTPUT_CSV)
    out_df.to_csv(OUTPUT_CSV, index=False)
    print(f"Saved detailed HF file history: {OUTPUT_CSV}")

    audit_df = pd.DataFrame(all_audit_rows, columns=[
        "model_id",
        "cutoff_date",
        "original_repo_commits",
        "captured_unique_hashes",
        "missing_commits_count",
        "missing_commit_hashes_sample",
        "missing_commit_reasons_sample"
    ])
    ensure_parent(AUDIT_CSV)
    audit_df.to_csv(AUDIT_CSV, index=False)
    print(f"Saved HF audit summary: {AUDIT_CSV}")

    if failed_rows:
        failed_df = pd.DataFrame(failed_rows)
        ensure_parent(FAILED_CSV)
        failed_df.to_csv(FAILED_CSV, index=False)
        print(f"Saved failures: {FAILED_CSV}")


if __name__ == "__main__":
    main()


# Code for commits original vs unique category commits stats HF 

import pandas as pd


DETAIL_CSV = cfg_value(_RUNTIME_CONFIG, "detail_csv", OUTPUT_CSV)
AUDIT_CSV = cfg_value(_RUNTIME_CONFIG, "audit_csv", "results/rq2_commit_change_analysis/hf_commit_collection_audit_until_2025_11_30.csv")


OUTPUT_CSV = cfg_value(_RUNTIME_CONFIG, "stats_vs_total_output_csv", "results/rq2_commit_change_analysis/hf_category_commit_stats_vs_total_commits.csv")


def split_hashes(hash_string):
    """Split comma-separated commit hashes safely."""
    if pd.isna(hash_string):
        return []
    return [h.strip() for h in str(hash_string).split(",") if h.strip()]


def main():
 
    df_detail = pd.read_csv(DETAIL_CSV)
    df_audit = pd.read_csv(AUDIT_CSV)

    # Clean columns
    df_detail.columns = df_detail.columns.str.strip()
    df_audit.columns = df_audit.columns.str.strip()

    # Check needed columns
    required_detail = ["model_id", "github_repos", "category", "commit_hashes"]
    required_audit = ["model_id", "github_repos", "original_repo_commits"]

    for col in required_detail:
        if col not in df_detail.columns:
            raise ValueError(f"Missing column '{col}' in detail file")

    for col in required_audit:
        if col not in df_audit.columns:
            raise ValueError(f"Missing column '{col}' in audit file")

    # Normalize repo URL
    df_detail["github_repos"] = df_detail["github_repos"].astype(str).str.strip().str.rstrip("/")
    df_audit["github_repos"] = df_audit["github_repos"].astype(str).str.strip().str.rstrip("/")

    # Ensure numeric
    df_audit["original_repo_commits"] = pd.to_numeric(
        df_audit["original_repo_commits"], errors="coerce"
    ).fillna(0).astype(int)


    expanded_rows = []

    for _, row in df_detail.iterrows():
        model_id = row["model_id"]
        repo = row["github_repos"]
        category = row["category"]
        hashes = split_hashes(row["commit_hashes"])

        for h in hashes:
            expanded_rows.append({
                "model_id": model_id,
                "github_repos": repo,
                "category": category,
                "commit_hash": h
            })

    df_expanded = pd.DataFrame(expanded_rows)

    if df_expanded.empty:
        print("No commit hashes found in detail file.")
        return

    df_unique = df_expanded.drop_duplicates(
        subset=["model_id", "github_repos", "category", "commit_hash"]
    )

    df_counts = (
        df_unique.groupby(["model_id", "github_repos", "category"], as_index=False)
        .agg(unique_category_commits=("commit_hash", "nunique"))
    )

    df_final = df_counts.merge(
        df_audit[["model_id", "github_repos", "original_repo_commits"]],
        on=["model_id", "github_repos"],
        how="left"
    )


    df_final["percentage_of_original_repo_commits"] = df_final.apply(
        lambda r: round(
            (r["unique_category_commits"] / r["original_repo_commits"]) * 100, 2
        ) if pd.notna(r["original_repo_commits"]) and r["original_repo_commits"] > 0 else 0.0,
        axis=1
    )

    # Keep only asked columns
    df_final = df_final[
        [
            "github_repos",
            "category",
            "unique_category_commits",
            "original_repo_commits",
            "percentage_of_original_repo_commits"
        ]
    ].sort_values(by=["github_repos", "category"])

    # Save
    ensure_parent(OUTPUT_CSV)
    df_final.to_csv(OUTPUT_CSV, index=False)

    print(f"Saved: {OUTPUT_CSV}")
    print(df_final.head(20))



# Code to save descriptive output data using metrics  

import pandas as pd

INPUT_CSV = cfg_value(_RUNTIME_CONFIG, "stats_vs_total_input_csv", cfg_value(_RUNTIME_CONFIG, "stats_vs_total_output_csv", "results/rq2_commit_change_analysis/hf_category_commit_stats_vs_total_commits.csv"))
OUTPUT_CSV = cfg_value(_RUNTIME_CONFIG, "descriptive_stats_output_csv", "results/rq2_commit_change_analysis/hf_category_commit_descriptive_stats.csv")

df = pd.read_csv(INPUT_CSV)
df.columns = df.columns.str.strip()

required_cols = [
    "model_id",   # or model_id if your file has model_id instead
    "category",
    "percentage_of_original_repo_commits"
]

for col in required_cols:
    if col not in df.columns:
        raise ValueError(f"Missing required column: {col}")

df["category"] = df["category"].astype(str).str.strip()
df["percentage_of_original_repo_commits"] = pd.to_numeric(
    df["percentage_of_original_repo_commits"], errors="coerce"
)

# keep only valid rows
df = df.dropna(subset=["percentage_of_original_repo_commits"])


category_map = {
    "Code & Headers": "Source Code",
    "Documentation & Model Cards": "Documentation",
    "Configuration & Metadata": "Configuration & Metadata",
    "Dependencies": "Dependencies",
    "Environment Setup": "Environment Setup",
    "Model Weights & Checkpoints": "Model Weights & Checkpoints",
    "CI/CD": "CI/CD",
    "Other": "Other"
}

df["Type"] = df["category"].map(category_map).fillna(df["category"])

# =========================================================
# COUNT = number of repos where category appears at least once
# Since your file is already category-per-repo, each row means
# that category touched that repo.
# =========================================================
summary = (
    df.groupby("Type")["percentage_of_original_repo_commits"]
      .agg(
          Count="count",
          Min="min",
          Q1=lambda x: x.quantile(0.25),
          Median="median",
          Q3=lambda x: x.quantile(0.75),
          Max="max"
      )
      .reset_index()
)

for col in ["Min", "Q1", "Median", "Q3", "Max"]:
    summary[col] = summary[col].round(2)


order = [
    "CI/CD",
    "Source Code",
    "Configuration & Metadata",
    "Dependencies",
    "Documentation",
    "Environment Setup",
    "Model Weights & Checkpoints",
    "Other"
]

summary["Type"] = pd.Categorical(summary["Type"], categories=order, ordered=True)
summary = summary.sort_values("Type").reset_index(drop=True)


ensure_parent(OUTPUT_CSV)
summary.to_csv(OUTPUT_CSV, index=False)

print("\nDescriptive statistics by category:\n")
print(summary.to_string(index=False))

print(f"\nSaved: {OUTPUT_CSV}")

