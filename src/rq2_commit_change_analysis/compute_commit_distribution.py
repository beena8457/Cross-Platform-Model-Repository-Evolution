#Code for extracting number of commits from Github and HF

from pathlib import Path
import sys
sys.path.append(str(Path(__file__).resolve().parents[1]))
from runtime_config import load_runtime_config, cfg_value, ensure_parent, ensure_parents
_RUNTIME_CONFIG = load_runtime_config()
import os
import requests
import re
import pandas as pd
from huggingface_hub import HfApi


GITHUB_TOKEN = os.getenv("GITHUB_TOKEN")
HF_TOKEN = os.getenv("HF_TOKEN")

gh_headers = {"Authorization": f"token {GITHUB_TOKEN}"} if GITHUB_TOKEN else {}
api = HfApi(token=HF_TOKEN) if HF_TOKEN else HfApi()


def validate_hf_token():
    if not HF_TOKEN:
        print("No HF_TOKEN found. Public repos may fail.")
        return False
    try:
        whoami = api.whoami()
        print(f"Hugging Face token valid. Logged in as: {whoami['name']}")
        return True
    except Exception as e:
        print(f"Invalid Hugging Face token: {e}")
        return False


# Hugging Face commits
def get_hf_commits(model_id):
    try:
        commits = api.list_repo_commits(model_id, repo_type="model")
        return int(len(commits))
    except Exception as e:
        err = str(e)
        if "401" in err:
            print(f"[HF] Unauthorized for {model_id} (invalid token). Skipping.")
        elif "403" in err:
            print(f"[HF] Forbidden/gated for {model_id}. Skipping.")
        elif "404" in err:
            print(f"[HF] Repo not found for {model_id}. Skipping.")
        else:
            print(f"[HF] Error for {model_id}: {e}")
        return None


# GitHub commits
def get_github_commits(repo_url):
    if not isinstance(repo_url, str) or not repo_url.strip():
        return None

    try:
        parts = repo_url.rstrip("/").split("/")
        owner, repo = parts[-2], parts[-1]

        # 1) Get default branch (important!)
        repo_api = f"https://api.github.com/repos/{owner}/{repo}"
        rr = requests.get(repo_api, headers=gh_headers, timeout=20)
        if rr.status_code != 200:
            print(f"[GitHub] Repo error {rr.status_code} for {repo_url}: {rr.text[:200]}")
            return None
        default_branch = rr.json().get("default_branch", "main")

        # 2) Count commits by pagination on commits endpoint
        commits_api = f"https://api.github.com/repos/{owner}/{repo}/commits"
        params = {"per_page": 1, "sha": default_branch}

        r = requests.get(commits_api, headers=gh_headers, params=params, timeout=20)

        # Common: empty repo -> 409
        if r.status_code == 409:
            return 0

        if r.status_code != 200:
            print(f"[GitHub] Commits error {r.status_code} for {repo_url}: {r.text[:200]}")
            return None

        data = r.json()
        if not isinstance(data, list):
            # sometimes API returns dict with message
            msg = data.get("message") if isinstance(data, dict) else str(data)
            print(f"[GitHub] Unexpected commits payload for {repo_url}: {msg}")
            return None

        link = r.headers.get("Link", "")

        # If Link has last page, that's the commit count (because per_page=1)
        if 'rel="last"' in link:
            # find the part containing rel="last"
            last_part = [p for p in link.split(",") if 'rel="last"' in p]
            if last_part:
                last_url = last_part[0].split(";")[0].strip().strip("<>")
                # extract page=
                m = re.search(r"[?&]page=(\d+)", last_url)
                if m:
                    return int(m.group(1))

        # No Link header -> 0 or 1 commit only
        return len(data)

    except Exception as e:
        print(f"[GitHub] Error for {repo_url}: {e}")
        return None


if __name__ == "__main__":
    validate_hf_token()

    input_csv = cfg_value(_RUNTIME_CONFIG, "input_csv", "data/rq0_dataset_construction/selected_models_dataset.csv")
    output_models_csv = cfg_value(_RUNTIME_CONFIG, "models_output_csv", "data/rq2_commit_change_analysis/models_with_commit_counts.csv")
    df = pd.read_csv(input_csv)

    print("Fetching commit counts...")

    df["hf_commits"] = df["model_id"].apply(get_hf_commits)
    df["github_commits"] = df["github_repos"].apply(get_github_commits)

    out_path = output_models_csv
    ensure_parent(out_path)
    df.to_csv(out_path, index=False)
    print(f"Output saved to {out_path}")



#code to get summary of commits

INPUT_CSV = cfg_value(_RUNTIME_CONFIG, "models_input_csv", cfg_value(_RUNTIME_CONFIG, "input_csv", "data/rq2_commit_change_analysis/models_with_commit_counts.csv"))
OUT_CSV   = cfg_value(_RUNTIME_CONFIG, "output_csv", "results/rq2_commit_change_analysis/commit_distribution_summary.csv")

df = pd.read_csv(INPUT_CSV)

METRICS = ["hf_commits", "github_commits"]

summary_rows = []

for metric in METRICS:
    if metric not in df.columns:
        print(f"Missing column: {metric}")
        continue

    s = pd.to_numeric(df[metric], errors="coerce").dropna()

    summary_rows.append({
        "metric": metric,
        "count": int(s.count()),                 # number of models
        "min": int(s.min()),
        "q1": float(s.quantile(0.25)),
        "median": float(s.median()),
        "q3": float(s.quantile(0.75)),
        "max": int(s.max())
    })

summary = pd.DataFrame(summary_rows)

# Round quantiles for readability
for c in ["q1", "median", "q3"]:
    summary[c] = summary[c].round(2)

print(summary)
ensure_parent(OUT_CSV)
summary.to_csv(OUT_CSV, index=False)

print(f"\nCommit summary saved to: {OUT_CSV}")