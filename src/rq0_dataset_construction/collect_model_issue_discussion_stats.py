from pathlib import Path
import sys
sys.path.append(str(Path(__file__).resolve().parents[1]))
from runtime_config import load_runtime_config, cfg_value, ensure_parent, ensure_parents
_RUNTIME_CONFIG = load_runtime_config()
import os
import re
import time
import requests
import pandas as pd
from huggingface_hub import HfApi, get_repo_discussions

INPUT_CSV = cfg_value(_RUNTIME_CONFIG, "input_csv", "data/rq0_dataset_construction/hf_models_with_github_links.csv")
OUTPUT_CSV = cfg_value(_RUNTIME_CONFIG, "output_csv", "data/rq0_dataset_construction/model_issue_discussion_stats.csv")

GITHUB_TOKEN = os.getenv("GITHUB_TOKEN")
HF_TOKEN = os.getenv("HF_TOKEN")

print("Has GITHUB_TOKEN:", bool(GITHUB_TOKEN))
print("Has HF_TOKEN:", bool(HF_TOKEN))


def parse_github_repo(url: str):
    """
    Extract owner and repo name from a GitHub URL.
    Example: https://github.com/huggingface/pytorch-image-models
    -> ('huggingface', 'pytorch-image-models')
    """
    if not isinstance(url, str) or "github.com" not in url:
        return None, None
    m = re.search(r"github\.com/([^/]+)/([^/]+)", url)
    if not m:
        return None, None
    owner, repo = m.group(1), m.group(2)
    # Strip trailing .git or slashes if present
    repo = repo.replace(".git", "").strip("/")
    return owner, repo


def get_github_issue_count(owner: str, repo: str):
    """
    Get number of OPEN issues (and PRs) for a repo using /repos/{owner}/{repo}.

    This is much lighter than /search/issues and avoids 422 errors.
    If anything goes wrong, returns None instead of crashing.
    """
    if not owner or not repo:
        return None

    url = f"https://api.github.com/repos/{owner}/{repo}"
    headers = {"Accept": "application/vnd.github+json"}
    if GITHUB_TOKEN:
        headers["Authorization"] = f"Bearer {GITHUB_TOKEN}"

    resp = requests.get(url, headers=headers)

    if resp.status_code == 404:
        print(f"[GitHub] Repo not found: {owner}/{repo}")
        return None

    if resp.status_code == 422:
        print(f"[GitHub] 422 Validation Failed for {owner}/{repo}. Skipping.")
        return None

    if resp.status_code == 403:
        print(f"[GitHub] 403 Forbidden / rate limited for {owner}/{repo}: {resp.text[:200]}")
        return None

    if resp.status_code != 200:
        print(f"[GitHub] Error {resp.status_code} for {owner}/{repo}: {resp.text[:200]}")
        return None

    data = resp.json()
    # open_issues_count includes open issues + open PRs
    return data.get("open_issues_count", None)

hf_api = HfApi(token=HF_TOKEN)

def get_hf_discussion_count(model_id: str) -> int:
    """
    Count Discussions on a Hugging Face repo using huggingface_hub.get_repo_discussions.
    model_id should look like: 'timm/mobilenetv3_small_100.lamb_in1k'
    """
    if not isinstance(model_id, str) or not model_id.strip():
        return None

    count = 0
    try:
        # get_repo_discussions returns a generator
        for _ in get_repo_discussions(repo_id=model_id, token=HF_TOKEN):
            count += 1
    except Exception as e:
        print(f"[HF] Error for {model_id}: {e}")
        return None

    return count


def main():
    df = pd.read_csv(INPUT_CSV)


    df.columns = [c.strip() for c in df.columns]
    print("Columns in CSV:", df.columns.tolist())

    df["github_owner"] = None
    df["github_repo_name"] = None
    df["github_issue_count"] = None
    df["hf_discussion_count"] = None

    # Parse GitHub repos first so we can reuse
    for idx, row in df.iterrows():
        # If your column name is different, adjust here:
        gh_url = row.get("github_repos", None)
        owner, repo = parse_github_repo(gh_url)
        df.at[idx, "github_owner"] = owner
        df.at[idx, "github_repo_name"] = repo

    # Fetch GitHub issue counts (with basic caching per repo)
    issue_cache = {}
    for idx, row in df.iterrows():
        owner = row["github_owner"]
        repo = row["github_repo_name"]
        if not owner or not repo:
            continue

        key = f"{owner}/{repo}"
        if key not in issue_cache:
            issue_cache[key] = get_github_issue_count(owner, repo)
            time.sleep(0.2)
        df.at[idx, "github_issue_count"] = issue_cache[key]

    # Fetch Hugging Face discussion counts only when "mentioned in HF" says yes
    # Adjust the column name to exactly match your CSV
    hf_col = None
    for c in df.columns:
        if "mentioned" in c.lower() and "hf" in c.lower():
            hf_col = c
            break

    if hf_col is not None:
        discussion_cache = {}
        for idx, row in df.iterrows():
            mentioned = str(row[hf_col]).strip().lower()
            if mentioned not in ["yes", "true", "1"]:
                continue

            model_id = row.get("model_id", None)
            if not isinstance(model_id, str) or not model_id:
                continue

            if model_id not in discussion_cache:
                discussion_cache[model_id] = get_hf_discussion_count(model_id)
                # avoid hammering HF
                time.sleep(0.2)

            df.at[idx, "hf_discussion_count"] = discussion_cache[model_id]
    else:
        print("WARNING: couldn't find a 'mentioned in HF' column skipping HF discussions.")

    ensure_parent(OUTPUT_CSV)
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"Saved: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()