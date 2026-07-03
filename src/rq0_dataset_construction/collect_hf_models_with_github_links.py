from pathlib import Path
import sys
sys.path.append(str(Path(__file__).resolve().parents[1]))
from runtime_config import load_runtime_config, cfg_value, ensure_parent, ensure_parents
_RUNTIME_CONFIG = load_runtime_config()
from huggingface_hub import HfApi, hf_hub_download
import re
import csv
import os

OUTPUT_FILE = cfg_value(_RUNTIME_CONFIG, "output_csv", "data/rq0_dataset_construction/hf_models_with_github_links_unsorted.csv")
TOP_N = int(cfg_value(_RUNTIME_CONFIG, "top_n", 1000))   # fetch top N models by downloads

api = HfApi()

# Regex for GitHub repo URLs
GITHUB_REGEX = re.compile(r"(https?://github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)")

def extract_github_links(text):
    if not text:
        return []
    return list(set(GITHUB_REGEX.findall(text)))

print(f"Fetching top {TOP_N} models by downloads...")
models = api.list_models(sort="downloads", direction=-1, limit=TOP_N)

results = []
count = 0

for m in models:
    try:
        # Try to fetch README.md from the repo
        readme_path = hf_hub_download(repo_id=m.modelId, filename="README.md")
        with open(readme_path, "r", encoding="utf-8", errors="ignore") as f:
            readme_text = f.read()

        github_links = extract_github_links(readme_text)

        if github_links:
            results.append({
                "model_id": m.modelId,
                "downloads": m.downloads,
                "github_repos": "; ".join(github_links)
            })
            count += 1
            print(f"{m.modelId} -> {github_links}")

        

    except Exception as e:
        # Some models might not have a README or be gated/private
        print(f"Skipping {m.modelId}: {e}")

# Save results
ensure_parent(OUTPUT_FILE)
with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["model_id", "downloads", "github_repos"])
    writer.writeheader()
    writer.writerows(results)

print(f"\n Extracted {len(results)} models with GitHub repos.")
print(f"Saved results to {OUTPUT_FILE}")