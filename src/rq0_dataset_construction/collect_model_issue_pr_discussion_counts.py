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

INPUT_CSV = cfg_value(_RUNTIME_CONFIG, "input_csv", "data/rq0_dataset_construction/model_issue_discussion_stats.csv")
OUTPUT_CSV = cfg_value(_RUNTIME_CONFIG, "output_csv", "data/rq0_dataset_construction/model_issue_pr_discussion_counts.csv")

GITHUB_TOKEN = os.getenv("GITHUB_TOKEN", "").strip()
HF_TOKEN = os.getenv("HF_TOKEN")

print("Has GITHUB_TOKEN:", bool(GITHUB_TOKEN))
print("Has HF_TOKEN:", bool(HF_TOKEN))


def parse_github_repo(url: str):
    """Extract owner/repo from GitHub URL, stripping /tree/... etc."""
    if not isinstance(url, str) or "github.com" not in url:
        return None, None
    m = re.search(r"github\.com/([^/]+)/([^/]+)", url)
    if not m:
        return None, None
    owner, repo = m.group(1), m.group(2)

    # remove suffixes like .git
    repo = repo.replace(".git", "")

    # strip URL tails like /tree/main/...
    repo = re.sub(r"(?:/tree/.*|/blob/.*)$", "", repo)

    repo = repo.strip("/")
    owner = owner.strip("/")

    return owner, repo


def github_search_count(query: str):
    """
    Returns total_count from GitHub Search API.
    Note: Search API is rate-limited (30/min for authenticated typically).
    """
    url = "https://api.github.com/search/issues"
    headers = {"Accept": "application/vnd.github+json"}
    if GITHUB_TOKEN:
        headers["Authorization"] = f"Bearer {GITHUB_TOKEN}"

    resp = requests.get(url, headers=headers, params={"q": query}, timeout=30)

    if resp.status_code == 403:
       
        print(f"[GitHub] 403 (rate limit?) for query: {query}\n{resp.text[:200]}")
        return None
    if resp.status_code != 200:
        print(f"[GitHub] Error {resp.status_code} for query: {query}\n{resp.text[:200]}")
        return None

    data = resp.json()
    return data.get("total_count")


def get_github_issue_pr_counts(owner: str, repo: str):
    """
    Returns:
      open_issues, closed_issues, open_prs, closed_prs
    (issues exclude PRs).
    """
    if not owner or not repo:
        return None, None, None, None

    base = f"repo:{owner}/{repo}"

    open_issues  = github_search_count(f"{base} is:issue is:open")
    closed_issues = github_search_count(f"{base} is:issue is:closed")

    open_prs = github_search_count(f"{base} is:pr is:open")
    closed_prs = github_search_count(f"{base} is:pr is:closed")

    return open_issues, closed_issues, open_prs, closed_prs


from huggingface_hub import get_repo_discussions

def get_hf_discussion_count(model_id: str):
    if not isinstance(model_id, str) or not model_id.strip():
        return None
    try:
        count = 0
        for _ in get_repo_discussions(repo_id=model_id, token=HF_TOKEN):
            count += 1
        return count
    except Exception as e:
        print(f"[HF] Error counting discussions for {model_id}: {e}")
        return None


def main():
    df = pd.read_csv(INPUT_CSV)
    df.columns = [c.strip() for c in df.columns]

    
    df["github_owner"] = None
    df["github_repo_name"] = None

    df["gh_open_issues"] = None
    df["gh_closed_issues"] = None
    df["gh_open_prs"] = None
    df["gh_closed_prs"] = None

    df["gh_total_issues"] = None
    df["gh_total_prs"] = None
    df["gh_total_issues_prs"] = None

    df["hf_discussion_count"] = None
    df["total_gh_plus_hf"] = None

    hf_col = None
    for c in df.columns:
        if "mentioned" in c.lower() and "hf" in c.lower():
            hf_col = c
            break


    for idx, row in df.iterrows():
        owner, repo = parse_github_repo(row.get("github_repos", None))
        df.at[idx, "github_owner"] = owner
        df.at[idx, "github_repo_name"] = repo

    repo_cache = {}

    for idx, row in df.iterrows():
        owner = row["github_owner"]
        repo = row["github_repo_name"]
        if not owner or not repo:
            continue

        key = f"{owner}/{repo}"
        if key not in repo_cache:
            print(f"GitHub counting (issues+prs open/closed): {key}")
            counts = get_github_issue_pr_counts(owner, repo)
            repo_cache[key] = counts
            time.sleep(1.5) 

        open_issues, closed_issues, open_prs, closed_prs = repo_cache[key]

        df.at[idx, "gh_open_issues"] = open_issues
        df.at[idx, "gh_closed_issues"] = closed_issues
        df.at[idx, "gh_open_prs"] = open_prs
        df.at[idx, "gh_closed_prs"] = closed_prs

        if None not in (open_issues, closed_issues):
            df.at[idx, "gh_total_issues"] = open_issues + closed_issues
        if None not in (open_prs, closed_prs):
            df.at[idx, "gh_total_prs"] = open_prs + closed_prs
        if None not in (open_issues, closed_issues, open_prs, closed_prs):
            df.at[idx, "gh_total_issues_prs"] = open_issues + closed_issues + open_prs + closed_prs

    # HF discussions (only if mentioned in HF == yes/true/1, otherwise skip)
    hf_cache = {}
    if hf_col is not None:
        for idx, row in df.iterrows():
            mentioned = str(row[hf_col]).strip().lower()
            if mentioned not in ["yes", "true", "1"]:
                continue
            model_id = row.get("model_id", None)
            if not isinstance(model_id, str) or not model_id.strip():
                continue

            if model_id not in hf_cache:
                print(f"HF discussions: {model_id}")
                hf_cache[model_id] = get_hf_discussion_count(model_id)
                time.sleep(1.3)

            df.at[idx, "hf_discussion_count"] = hf_cache[model_id]
    else:
        print("Could not find 'mentioned in HF' column; skipping HF discussions.")

    # Combine totals: GitHub total issues+prs + HF discussions
    for idx, row in df.iterrows():
        gh_total = row.get("gh_total_issues_prs")
        hf_disc = row.get("hf_discussion_count")
        if pd.notna(gh_total) and pd.notna(hf_disc):
            df.at[idx, "total_gh_plus_hf"] = int(gh_total) + int(hf_disc)
        elif pd.notna(gh_total):
            df.at[idx, "total_gh_plus_hf"] = int(gh_total)
        elif pd.notna(hf_disc):
            df.at[idx, "total_gh_plus_hf"] = int(hf_disc)

    ensure_parent(OUTPUT_CSV)
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"Saved: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()


