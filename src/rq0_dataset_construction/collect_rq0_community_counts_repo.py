"""Collect issue, pull-request and discussion counts from GitHub and Hugging Face."""
import csv
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
import re
import time
from datetime import datetime, timedelta, timezone
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

import sys
sys.path.insert(0,str(ROOT / "src"))
from runtime_config import cfg_value, ensure_parent, load_runtime_config

UTC = timezone.utc
VERSION = '1.0'
TASKS_GH = ('issues', 'pullRequests', 'discussions')


def dt(value):
    if not isinstance(value, str) or not value:
        raise ValueError('Missing creation date')
    result = datetime.fromisoformat(value.replace('Z', '+00:00'))
    if result.tzinfo is None:
        raise ValueError('Timestamp has no timezone')
    return result.astimezone(UTC)


def gh_repo(value):
    match = re.match(r'^https?://github\.com/([^/\s]+)/([^/\s?#]+)', value.strip(), re.I)
    if not match:
        raise ValueError('Invalid GitHub URL in model mapping')
    owner, name = match.groups()
    name = re.sub(r'\.git$', '', name, flags=re.I)
    return f'{owner}/{name}'.lower()


def load_models(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        source = list(csv.DictReader(f))
    rows = []
    for r in source:
        model = r['model_id'].strip()
        if not re.fullmatch(r'[^/\s]+/[^/\s]+', model):
            raise ValueError('Invalid HF model ID')
        # The supplied mapping has exactly one GitHub URL per model.
        if len(re.findall(r'https?://', r['github_repos'])) != 1:
            raise ValueError('Multiple GitHub URLs require explicit mapping review')
        rows.append({'model_id': model, 'github_repository': gh_repo(r['github_repos']),
                     'original_github_url': r['github_repos'],
                     'mentioned_in_HF_original': r.get('mentioned in HF', '')})
    if len(rows) != 148 or len({r['model_id'] for r in rows}) != 148:
        raise ValueError('Expected exactly 148 distinct models; refusing a different cohort')
    return rows


class CollectionError(Exception):
    def __init__(self, code, message='', stop=False):
        self.code, self.stop = code, stop
        super().__init__(message or code)


class Client:
    def __init__(self, github_token='', hf_token='', retries=4, max_wait=3600):
        self.tokens = {'github': github_token, 'hf': hf_token}
        self.retries, self.max_wait = retries, max_wait

    def request(self, platform, url, body=None):
        headers = {'User-Agent':'RQ0-community-research/1.0', 'Accept':'application/json'}
        if self.tokens[platform]:
            headers['Authorization'] = 'Bearer ' + self.tokens[platform]
        data = None
        if body is not None:
            data = json.dumps(body).encode()
            headers['Content-Type'] = 'application/json'
        for attempt in range(self.retries + 1):
            wait = min(60, 2 ** (attempt + 1))
            try:
                with urlopen(Request(url, headers=headers, data=data), timeout=60) as response:
                    payload = json.load(response)
                if not isinstance(payload, dict):
                    raise CollectionError('INVALID_RESPONSE', 'Expected a JSON object')
                errors = payload.get('errors', [])
                if errors:
                    types = {e.get('type','') for e in errors}
                    message = ' '.join(str(e.get('message','')) for e in errors)
                    if 'RATE_LIMITED' in types or 'rate limit' in message.lower():
                        raise CollectionError('RATE_LIMIT', 'GraphQL rate limit; resume later', True)
                    raise CollectionError('GRAPHQL_ERROR', message[:500])
                return payload
            except HTTPError as e:
                if e.code == 401:
                    raise CollectionError('HTTP_401', 'Authentication/access rejected', platform=='github') from None
                if e.code in (403, 429):
                    remaining = e.headers.get('X-RateLimit-Remaining')
                    reset = e.headers.get('X-RateLimit-Reset')
                    retry = e.headers.get('Retry-After')
                    if retry:
                        try: wait = max(1, float(retry))
                        except ValueError: wait = 60
                    elif remaining == '0' and reset:
                        wait = max(1, float(reset) - time.time() + 2)
                    else:
                        # Do not call an arbitrary permission error an exhausted rate limit.
                        raw = e.read(16384).decode('utf-8', 'replace').lower()
                        if platform=='hf' and 'discussions are disabled' in raw:
                            raise CollectionError('FEATURE_DISABLED', 'HF reports: Discussions are disabled for this repo. Counts unavailable, not zero.') from None
                        if e.code == 403 and 'rate limit' not in raw and 'secondary rate' not in raw:
                            raise CollectionError('HTTP_403', 'Permission or feature access rejected') from None
                        wait = max(wait, 60)
                    if wait > self.max_wait or attempt == self.retries:
                        raise CollectionError('RATE_LIMIT', 'Retry wait exhausted; resume later', True) from None
                elif e.code not in (408, 500, 502, 503, 504):
                    raise CollectionError('HTTP_' + str(e.code), 'HTTP request failed') from None
                elif attempt == self.retries:
                    raise CollectionError('HTTP_' + str(e.code), 'Server retries exhausted') from None
            except (URLError, TimeoutError, OSError, json.JSONDecodeError) as e:
                if attempt == self.retries:
                    raise CollectionError('NETWORK_ERROR', 'Connection/JSON retries exhausted') from None
            print(f'  Retrying {platform}; waiting {int(wait)} seconds.', flush=True)
            # Ctrl+C is handled by main; each wait remains interruptible.
            end = time.monotonic() + wait
            while time.monotonic() < end:
                time.sleep(min(10, end-time.monotonic()))
        raise CollectionError('RETRY_EXHAUSTED')


def gh_query(kind):
    common = 'number title url createdAt updatedAt closedAt'
    extra = {'issues':'state', 'pullRequests':'state mergedAt isDraft',
             'discussions':'closed isAnswered category { name }'}[kind]
    return '''query($owner:String!,$name:String!,$cursor:String) {
      repository(owner:$owner,name:$name) {
        nameWithOwner isPrivate hasIssuesEnabled hasDiscussionsEnabled
        threads: KIND(first:100, after:$cursor, orderBy:{field:CREATED_AT,direction:ASC}) {
          totalCount pageInfo { hasNextPage endCursor }
          nodes { FIELDS }
        }
      }
    }'''.replace('KIND', kind).replace('FIELDS', common + ' ' + extra)



GH_METRICS = {
    'issues': 'gh_issues',
    'pullRequests': 'gh_prs',
    'discussions': 'gh_discussions',
}
HF_METRICS = ('hf_threads_including_prs', 'hf_discussions_without_prs', 'hf_prs')


def github_counts(client, repo, kind, end):
    owner, name = repo.split('/')
    cursor = None
    records = {}
    while True:
        payload = client.request('github', 'https://api.github.com/graphql', {
            'query': gh_query(kind),
            'variables': {'owner': owner, 'name': name, 'cursor': cursor},
        })
        meta = payload['data']['repository']
        if not meta or meta['isPrivate']:
            raise CollectionError('UNAVAILABLE_REPOSITORY')
        connection = meta['threads']
        for item in connection['nodes']:
            records[item['number']] = dt(item['createdAt'])
        page = connection['pageInfo']
        if not page['hasNextPage']:
            if len(records) != connection['totalCount']:
                raise CollectionError('COUNT_MISMATCH')
            status = 'COMPLETE'
            if kind == 'discussions' and not meta['hasDiscussionsEnabled']:
                status = 'COMPLETE_FEATURE_DISABLED_AT_COLLECTION'
            return sum(date < end for date in records.values()), len(records), status, meta['nameWithOwner']
        next_cursor = page['endCursor']
        if not next_cursor or next_cursor == cursor:
            raise CollectionError('PAGINATION_ERROR')
        cursor = next_cursor


def hf_counts(client, model_id, end):
    url = f'https://huggingface.co/api/models/{quote(model_id, safe="/")}/discussions'
    page = 0
    records = {}
    while True:
        payload = client.request('hf', f'{url}?{urlencode({"p": page})}')
        nodes, total = payload['discussions'], payload['count']
        for item in nodes:
            if type(item['isPullRequest']) is not bool:
                raise CollectionError('INVALID_PR_FLAG')
            records[item['num']] = (dt(item['createdAt']), item['isPullRequest'])
        if payload['start'] + len(nodes) >= total:
            if len(records) != total:
                raise CollectionError('COUNT_MISMATCH')
            break
        if not nodes:
            raise CollectionError('PAGINATION_ERROR')
        page += 1

    prs = sum(is_pr for _, is_pr in records.values())
    cutoff_prs = sum(is_pr and date < end for date, is_pr in records.values())
    cutoff_total = sum(date < end for date, _ in records.values())
    return (
        (cutoff_total, total),
        (cutoff_total - cutoff_prs, total - prs),
        (cutoff_prs, prs),
    )


def set_metric(row, metric, cutoff_count, total, status):
    row[metric + '_created_through_cutoff'] = cutoff_count
    row[metric + '_all_observed'] = total
    row[metric + '_collection_status'] = status


def status_for(error):
    return error.code if isinstance(error, CollectionError) else 'INVALID_RESPONSE'


def main():
    config = load_runtime_config()
    INPUT_CSV = Path(cfg_value(config, "input_csv",
        ROOT / "data/rq0_dataset_construction/selected_models_dataset.csv"))
    OUTPUT_CSV = Path(cfg_value(config, "output_csv",
        ROOT / "results/rq0_dataset_construction/model_counts_148.csv"))
    HISTORICAL_OUTPUT_CSV = Path(cfg_value(config, "historical_output_csv",
        ROOT / "results/rq0_dataset_construction/model_issue_pr_discussion_counts_refined.csv"))
    DETAIL_OUTPUT_CSV = Path(cfg_value(config, "detail_output_csv",
        ROOT / "results/rq0_dataset_construction/community_count_collection_details.csv"))
    cutoff = cfg_value(config, "cutoff_date", "2025-11-12")
    end = datetime.strptime(cutoff, "%Y-%m-%d").replace(tzinfo=UTC) + timedelta(days=1)
    models = load_models(INPUT_CSV)
    if len(models) != 148 or len({r["model_id"] for r in models}) != 148:
        raise SystemExit("Expected 148 distinct selected model IDs.")
    paths = [INPUT_CSV, OUTPUT_CSV, HISTORICAL_OUTPUT_CSV, DETAIL_OUTPUT_CSV]
    if len({p.resolve() for p in paths}) != len(paths):
        raise SystemExit("The input and three output paths must be different.")
    github_paths = len({r["github_repository"] for r in models})
    expected = cfg_value(config, "expected_github_repositories", None)
    if expected is not None and github_paths != int(expected):
        raise SystemExit(f"Expected {expected} GitHub input paths; found {github_paths}. Review the mapping.")
    print("Selected models:", len(models), "Distinct GitHub input paths:", github_paths)
    GITHUB_TOKEN = os.getenv("GITHUB_TOKEN", "").strip()
    HF_TOKEN = os.getenv("HF_TOKEN", "").strip()
    print("Has GITHUB_TOKEN:", bool(GITHUB_TOKEN))
    print("Has HF_TOKEN:", bool(HF_TOKEN))
    if not GITHUB_TOKEN:
        raise SystemExit("Set GITHUB_TOKEN before running the script.")
    client = Client(GITHUB_TOKEN, HF_TOKEN)
    base_fields = ["model_id", "github_repository", "original_github_url", "mentioned_in_HF_original"]
    metrics = [*GH_METRICS.values(), *HF_METRICS]
    current_fields = base_fields + [field for m in metrics
        for field in (m + "_all_observed", m + "_collection_status")]
    historical_fields = base_fields + [field for m in metrics
        for field in (m + "_created", m + "_collection_status")]
    detail_fields = base_fields + ["github_resolved_repository", "cutoff_inclusive_UTC"] + [field
        for m in metrics for field in (m + "_created_through_cutoff", m + "_all_observed", m + "_collection_status")]
    detail_fields += ["hf_issues_count", "hf_issues_status", "github_metrics_scope"]
    for path in paths[1:]:
        ensure_parent(path)
    errors = (CollectionError, ValueError, KeyError, TypeError)
    github_cache = {}
    with OUTPUT_CSV.open("w", encoding="utf-8-sig", newline="") as current_file, \
         HISTORICAL_OUTPUT_CSV.open("w", encoding="utf-8-sig", newline="") as historical_file, \
         DETAIL_OUTPUT_CSV.open("w", encoding="utf-8-sig", newline="") as detail_file:
        current_writer = csv.DictWriter(current_file, fieldnames=current_fields)
        historical_writer = csv.DictWriter(historical_file, fieldnames=historical_fields)
        detail_writer = csv.DictWriter(detail_file, fieldnames=detail_fields)
        for writer in (current_writer, historical_writer, detail_writer):
            writer.writeheader()
        for index, model in enumerate(models, 1):
            model_id, repo = model["model_id"], model["github_repository"]
            print(f"[{index}/{len(models)}] {model_id}", flush=True)
            if repo not in github_cache:
                gh = {"github_resolved_repository": ""}
                for kind, metric in GH_METRICS.items():
                    try:
                        count, total, status, resolved = github_counts(client, repo, kind, end)
                        gh["github_resolved_repository"] = resolved
                    except errors as error:
                        if isinstance(error, CollectionError) and error.stop:
                            raise SystemExit(f"GitHub collection paused: {error.code}") from None
                        count, total, status = "", "", status_for(error)
                    set_metric(gh, metric, count, total, status)
                github_cache[repo] = gh
            row = dict(model, cutoff_inclusive_UTC=cutoff, **github_cache[repo])
            try:
                counts = hf_counts(client, model_id, end)
                status = "COMPLETE"
            except errors as error:
                if isinstance(error, CollectionError) and error.stop:
                    raise SystemExit(f"HF collection paused: {error.code}") from None
                counts, status = (("", ""),) * len(HF_METRICS), status_for(error)
            for metric, (count, total) in zip(HF_METRICS, counts):
                set_metric(row, metric, count, total, status)
            row.update(hf_issues_count="", hf_issues_status="NOT_APPLICABLE_NO_SEPARATE_HF_ISSUE_TYPE",
                github_metrics_scope="Entire linked repository; shared repositories repeat across model rows")
            current_writer.writerow({field: row.get(field, "") for field in current_fields})
            historical = {field: row.get(field, "") for field in base_fields}
            for metric in metrics:
                historical[metric + "_created"] = row[metric + "_created_through_cutoff"]
                historical[metric + "_collection_status"] = row[metric + "_collection_status"]
            historical_writer.writerow(historical)
            detail_writer.writerow(row)
            for file in (current_file, historical_file, detail_file):
                file.flush()
    print("All-observed counts:", OUTPUT_CSV)
    print("Creation-cutoff counts:", HISTORICAL_OUTPUT_CSV)
    print("Collection details:", DETAIL_OUTPUT_CSV)
    print("Recollection observes current API-visible records; it cannot recover deleted records or the exact old collection snapshot.")


if __name__ == "__main__":
    main()
