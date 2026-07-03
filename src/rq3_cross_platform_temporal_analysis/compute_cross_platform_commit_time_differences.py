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
import numpy as np
import stat


GITHUB_TOKEN = os.getenv("GITHUB_TOKEN", "").strip()   # replace with your token
HF_TOKEN = os.getenv("HF_TOKEN", "").strip()           # replace with your HF token

INPUT_CSV = cfg_value(_RUNTIME_CONFIG, "input_csv", "data/rq0_dataset_construction/hf_models_with_github_links.csv")
OUTPUT_CSV = cfg_value(_RUNTIME_CONFIG, "output_csv", "data/rq3_cross_platform_temporal_analysis/merged_hf_github_commit_timeline.csv")


def handle_remove_readonly(func, path, exc):
    try:
        os.chmod(path, stat.S_IWRITE)
        func(path)
    except Exception:
        pass


def categorize_file(file_path):
    file_path_lower = file_path.lower()
    file_name = os.path.basename(file_path_lower)
    if any(k in file_path_lower for k in ["config", "configs", "settings"]) or \
       file_name in ["tokenizer.json", "tokenizer_config.json", "vocab.txt", "merges.txt"]:
        return "Configuration & Metadata"
    if any(k in file_path_lower for k in ["checkpoint", "checkpoints", "ckpt"]) or \
       any(file_path_lower.endswith(ext) for ext in [".h5", ".bin", ".pt", ".pth", ".onnx", ".safetensors"]):
        return "Model Weights & Checkpoints"
    if file_name in ["requirements.txt", "Pipfile", "pyproject.toml", "poetry.lock", "package.json"]:
        return "Dependencies"
    if any(k in file_path_lower for k in ["docker", "env", "environment"]) or \
       any(file_path_lower.endswith(ext) for ext in [".sh", ".ps1", ".bat", ".dockerfile"]):
        return "Environment Setup"
    if any(k in file_path_lower for k in [".github/workflows", ".circleci", ".gitlab-ci.yml"]):
        return "CI/CD"
    if any(k in file_path_lower for k in ["docs", "readme"]) or \
       file_path_lower.endswith(".md"):
        return "Documentation & Model Cards"
    if any(file_path_lower.endswith(ext) for ext in [".py", ".cpp", ".c", ".cc", ".h", ".cu", ".cuh"]):
        return "Code & Headers"
    return "Other"


def analyze_git_repo(model_id, repo_url, source):
    temp_dir = tempfile.mkdtemp()
    repo_name = repo_url.rstrip("/").split("/")[-1] if source == "github" else model_id.replace("/", "_")
    repo_path = os.path.join(temp_dir, repo_name)

    try:
        print(f"Cloning {source} repo: {repo_url if source=='github' else model_id}")
        if source == "github":
            full_url = f"https://{GITHUB_TOKEN}@{repo_url.replace('https://', '')}"
        else:
            full_url = f"https://user:{HF_TOKEN}@huggingface.co/{model_id}"

        subprocess.run(
            ["git", "clone", "--filter=blob:none", "--no-checkout", full_url, repo_path],
            check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE
        )

        output = subprocess.check_output(
            ["git", "log", "--name-only", "--date=iso", "--pretty=format:%H|%an|%ad|%s"],
            cwd=repo_path, text=True, encoding="utf-8", errors="ignore"
        )

        lines = output.splitlines()
        commit_data, current_commit = [], None

        for line in lines:
            if "|" in line:
                parts = line.split("|", 3)
                if len(parts) == 4:
                    commit_hash, author_name, commit_date, commit_message = parts
                    current_commit = {
                        "model_id": model_id,
                        "source": source,
                        "commit_hash": commit_hash,
                        "author_name": author_name.strip(),
                        "commit_datetime": pd.to_datetime(commit_date.strip(), errors="coerce"),
                        "commit_message": commit_message.strip(),
                        "files_changed": []
                    }
                    commit_data.append(current_commit)
            elif line.strip() and current_commit:
                current_commit["files_changed"].append(line.strip())

        csv_data = []
        for c in commit_data:
            if c["files_changed"]:
                for fpath in c["files_changed"]:
                    csv_data.append({
                        "model_id": model_id,
                        "source": source,
                        "commit_hash": c["commit_hash"],
                        "author_name": c["author_name"],
                        "commit_message": c["commit_message"],
                        "commit_datetime": c["commit_datetime"],
                        "file_path": fpath,
                        "category": categorize_file(fpath)
                    })
            else:
                # Commits without file changes
                csv_data.append({
                    "model_id": model_id,
                    "source": source,
                    "commit_hash": c["commit_hash"],
                    "author_name": c["author_name"],
                    "commit_message": c["commit_message"],
                    "commit_datetime": c["commit_datetime"],
                    "file_path": "",
                    "category": ""
                })

        return pd.DataFrame(csv_data)

    except subprocess.CalledProcessError as e:
        print(f"[Error] {source} repo {repo_url if source=='github' else model_id}: {e}")
        return pd.DataFrame()
    finally:
        shutil.rmtree(temp_dir, onerror=handle_remove_readonly)




if __name__ == "__main__":
    df_input = pd.read_csv(INPUT_CSV)
    all_dfs = []

    for _, row in df_input.iterrows():
        model_id = row["model_id"]
        gh_url = row.get("github_repos", "")

        # Hugging Face
        hf_df = analyze_git_repo(model_id, None, "hf")
        all_dfs.append(hf_df)

        # GitHub
        if isinstance(gh_url, str) and gh_url.strip():
            gh_df = analyze_git_repo(model_id, gh_url, "github")
            all_dfs.append(gh_df)

    # Merge all commits
    combined_df = pd.concat(all_dfs, ignore_index=True)
    combined_df = combined_df.sort_values(["model_id", "commit_datetime"])
    combined_df["timestamp"] = combined_df["commit_datetime"].apply(lambda x: int(x.timestamp()) if pd.notnull(x) else np.nan)

    # Compute time differences
    results = []
    for model_id in combined_df["model_id"].unique():
        model_commits = combined_df[combined_df["model_id"] == model_id].copy()
        model_commits = model_commits.sort_values("commit_datetime").reset_index(drop=True)
        prev_time = None
        for idx, row in model_commits.iterrows():
            if prev_time is None:
                time_diff_seconds = "—"
            else:
                time_diff_seconds = int((row["commit_datetime"] - prev_time).total_seconds())
            results.append({
                "model_id": row["model_id"],
                "source": row["source"],
                "commit_hash": row["commit_hash"],
                "commit_message": row["commit_message"],
                "file_path": row["file_path"],
                "category": row["category"],
                "commit_datetime": row["commit_datetime"].strftime("%Y-%m-%d %H:%M:%S"),
                "timestamp": row["timestamp"],
                "time_diff_seconds": time_diff_seconds,
                "author_name": row["author_name"]
            })

    result_df = pd.DataFrame(results)
    ensure_parent(OUTPUT_CSV)
    result_df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")
    print(f"Saved merged HF + GitHub commit timeline to {OUTPUT_CSV}")



import pandas as pd

input_csv = cfg_value(_RUNTIME_CONFIG, "merged_input_csv", OUTPUT_CSV)
output_csv = cfg_value(_RUNTIME_CONFIG, "commit_level_output_csv", "data/rq3_cross_platform_temporal_analysis/merged_commit_level_timeline.csv")


df = pd.read_csv(input_csv)

# Ensure proper types
df["commit_datetime"] = pd.to_datetime(df["commit_datetime"], errors="coerce", utc=True)


# Group by commit identity (model_id + source + commit_hash + commit_message + timestamp)
group_cols = ["model_id", "source", "commit_hash", "commit_message", "author_name", "commit_datetime", "timestamp"]

merged = (
    df.groupby(group_cols, dropna=False)
      .agg({
          "file_path": lambda x: ", ".join(sorted(set(x.dropna().astype(str)))),
          "category": lambda x: ", ".join(sorted(set(x.dropna().astype(str)))),
          "time_diff_seconds": "first"
      })
      .reset_index()
)


merged = merged.sort_values(["model_id", "commit_datetime"]).reset_index(drop=True)


ensure_parent(output_csv)
merged.to_csv(output_csv, index=False, encoding="utf-8")
print(f"Commit-level data saved to {output_csv}")


import pandas as pd

# Load your data
df = pd.read_csv(output_csv)

# Ensure proper datetime format
df["commit_datetime"] = pd.to_datetime(df["commit_datetime"], errors="coerce")

# Sort by model_id and commit_datetime
df = df.sort_values(["model_id", "commit_datetime"]).reset_index(drop=True)

# Group by model_id and normalize timestamps
def normalize_model_timestamps(group):
    # Get first timestamp as reference (t0)
    t0 = group["commit_datetime"].iloc[0]
    
    # Calculate elapsed seconds and days from t0
    group["elapsed_seconds"] = (group["commit_datetime"] - t0).dt.total_seconds()
    group["elapsed_days"] = group["elapsed_seconds"] / 86400.0  # seconds → days
    
    # Calculate time difference wrt previous commit
    group["time_diff_seconds"] = group["elapsed_seconds"].diff().fillna(0)
    group["time_diff_days"] = group["elapsed_days"].diff().fillna(0)
    
    return group

# Apply normalization
df = df.groupby("model_id", group_keys=False).apply(normalize_model_timestamps)

# Save updated data
normalized_output_csv = cfg_value(_RUNTIME_CONFIG, "normalized_output_csv", "data/rq3_cross_platform_temporal_analysis/normalized_commit_times.csv")
ensure_parent(normalized_output_csv)
df.to_csv(normalized_output_csv, index=False)




import pandas as pd


input_csv = cfg_value(_RUNTIME_CONFIG, "delay_input_csv", cfg_value(_RUNTIME_CONFIG, "normalized_output_csv", "data/rq3_cross_platform_temporal_analysis/normalized_commit_times.csv"))
output_events_csv = cfg_value(_RUNTIME_CONFIG, "delay_events_output_csv", "data/rq3_cross_platform_temporal_analysis/cross_platform_delay_events.csv")
output_summary_csv = cfg_value(_RUNTIME_CONFIG, "delay_summary_output_csv", "results/rq3_cross_platform_temporal_analysis/cross_platform_delay_summary.csv")

#Load data
df = pd.read_csv(input_csv, parse_dates=["commit_datetime"])

#Sort by model and datetime
df = df.sort_values(["model_id", "commit_datetime"]).reset_index(drop=True)

#Previous commit info per model
df["prev_source"] = df.groupby("model_id")["source"].shift(1)
df["prev_commit_datetime"] = df.groupby("model_id")["commit_datetime"].shift(1)
df["prev_commit_hash"] = df.groupby("model_id")["commit_hash"].shift(1)
df["prev_commit_message"] = df.groupby("model_id")["commit_message"].shift(1)

#Compute delay from previous commit
df["delay_days"] = (
    df["commit_datetime"] - df["prev_commit_datetime"]
).dt.total_seconds() / 86400

#Keep only cross-platform transitions
cross = df[
    df["prev_source"].notna()
    & (df["source"] != df["prev_source"])
].copy()

#Direction labels
cross["transition"] = cross["prev_source"] + "→" + cross["source"]


cross["transition"] = cross["transition"].replace({
    "github→hf": "GitHub → HF",
    "hf→github": "HF → GitHub"
})

#Rename columns for clarity
cross = cross.rename(columns={
    "prev_source": "source_platform",
    "source": "target_platform",
    "prev_commit_datetime": "source_commit_datetime",
    "commit_datetime": "target_commit_datetime",
    "prev_commit_hash": "source_commit_hash",
    "commit_hash": "target_commit_hash",
    "prev_commit_message": "source_commit_message",
    "commit_message": "target_commit_message"
})

#Select useful columns
keep_cols = [
    "model_id",
    "transition",
    "source_platform",
    "target_platform",
    "source_commit_datetime",
    "target_commit_datetime",
    "delay_days",
    "source_commit_hash",
    "target_commit_hash",
    "source_commit_message",
    "target_commit_message"
]

cross = cross[keep_cols]

#Save detailed event file
ensure_parent(output_events_csv)
cross.to_csv(output_events_csv, index=False)

#Summary statistics
summary = (
    cross.groupby("transition")
    .agg(
        count=("model_id", "nunique"),   # number of models
        min=("delay_days", "min"),
        Q1=("delay_days", lambda x: x.quantile(0.25)),
        median=("delay_days", "median"),
        Q3=("delay_days", lambda x: x.quantile(0.75)),
        max=("delay_days", "max")
    )
    .reset_index()
)
ensure_parent(output_summary_csv)
summary.to_csv(output_summary_csv, index=False)

print(summary)
print(f"\nDetailed cross-platform events saved to: {output_events_csv}")
print(f"Summary saved to: {output_summary_csv}")
