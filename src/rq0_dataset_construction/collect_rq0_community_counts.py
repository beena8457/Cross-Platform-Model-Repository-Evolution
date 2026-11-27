"""Read-only, resumable GH/HF thread collection. Python 3.10+, no pip packages.

Run this file without arguments for the bundled 148-model mapping. Tokens are
read from GITHUB_TOKEN / HF_TOKEN or hidden prompts, never saved to disk.
Counts are numbers of threads, not comments or participants. See README.
"""
import argparse
import csv
import getpass
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import sys
import time
from datetime import datetime, timedelta, timezone
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

UTC = timezone.utc
VERSION = '1.0'
TASKS_GH = ('issues', 'pullRequests', 'discussions')


def now():
    return datetime.now(UTC).isoformat().replace('+00:00', 'Z')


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
        url = r.get('github_repos') or r.get('original_github_url', '')
        if len(re.findall(r'https?://', url)) != 1:
            raise ValueError('Multiple GitHub URLs require explicit mapping review')
        rows.append({'model_id': model, 'github_repository': gh_repo(url),
                     'original_github_url': url,
                     'mentioned_in_HF_original': r.get('mentioned in HF', r.get('mentioned_in_HF_original', ''))})
    if len(rows) != 148 or len({r['model_id'] for r in rows}) != 148:
        raise ValueError('Expected exactly 148 distinct models; refusing a different cohort')
    return rows


def open_db(path, models):
    db = sqlite3.connect(path)
    db.row_factory = sqlite3.Row
    db.execute('PRAGMA journal_mode=WAL')
    db.execute('PRAGMA synchronous=FULL')
    db.executescript('''
      CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
      CREATE TABLE IF NOT EXISTS tasks (
        platform TEXT, repository TEXT, kind TEXT, status TEXT DEFAULT 'PENDING',
        cursor TEXT, page INTEGER DEFAULT 0, error TEXT, started TEXT, finished TEXT,
        resolved_repository TEXT, feature_enabled INTEGER, expected_count INTEGER,
        PRIMARY KEY(platform,repository,kind));
      CREATE TABLE IF NOT EXISTS pages (
        platform TEXT, repository TEXT, kind TEXT, page INTEGER, fetched TEXT,
        payload TEXT, PRIMARY KEY(platform,repository,kind,page));
      CREATE TABLE IF NOT EXISTS items (
        platform TEXT, repository TEXT, kind TEXT, number INTEGER, created TEXT,
        title TEXT, url TEXT, state TEXT, closed TEXT, merged TEXT,
        is_pr INTEGER, draft INTEGER, category TEXT, answered INTEGER,
        fetched TEXT, PRIMARY KEY(platform,repository,kind,number));
    ''')
    fingerprint = hashlib.sha256(json.dumps(sorted(models, key=lambda x:x['model_id']),
                                             sort_keys=True).encode()).hexdigest()
    old = db.execute("SELECT value FROM settings WHERE key='mapping_sha256'").fetchone()
    if old and old[0] != fingerprint:
        raise ValueError('Mapping differs from saved run. Use a new output directory.')
    with db:
        db.execute('INSERT OR IGNORE INTO settings VALUES (?,?)', ('mapping_sha256', fingerprint))
        db.execute('INSERT OR IGNORE INTO settings VALUES (?,?)', ('started_UTC', now()))
        for repo in sorted({r['github_repository'] for r in models}):
            for kind in TASKS_GH:
                db.execute('INSERT OR IGNORE INTO tasks(platform,repository,kind) VALUES (?,?,?)',
                           ('github', repo, kind))
        for repo in sorted({r['model_id'] for r in models}):
            db.execute('INSERT OR IGNORE INTO tasks(platform,repository,kind) VALUES (?,?,?)',
                       ('hf', repo, 'threads'))
    return db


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


def normalize(platform, repo, kind, item, fetched):
    if platform == 'github':
        number, created = item['number'], dt(item['createdAt'])
        is_pr = kind == 'pullRequests'
        state = ('CLOSED' if item['closed'] else 'OPEN') if kind=='discussions' else item['state']
        category = (item.get('category') or {}).get('name','')
        result = (platform,repo,kind,number,created.isoformat(),item.get('title',''),item['url'],
                  state.lower(),item.get('closedAt'),item.get('mergedAt'),int(is_pr),
                  int(item.get('isDraft',False)),category,
                  None if item.get('isAnswered') is None else int(item['isAnswered']),fetched)
    else:
        number, created = item['num'], dt(item['createdAt'])
        if type(item.get('isPullRequest')) is not bool:
            raise ValueError('Missing/invalid HF isPullRequest')
        if not isinstance(item.get('status'), str):
            raise ValueError('Missing HF status')
        result = (platform,repo,kind,number,created.isoformat(),item.get('title',''),
                  f'https://huggingface.co/{repo}/discussions/{number}',item['status'].lower(),
                  None,None,int(item['isPullRequest']),int(item['status']=='draft'),'',None,fetched)
    if type(number) is not int or number < 1:
        raise ValueError('Invalid thread number')
    return result


def collect_task(db, task, client, pause=0.25):
    platform, repo, kind = task['platform'], task['repository'], task['kind']
    key = (platform,repo,kind)
    page, cursor = task['page'], task['cursor']
    while True:
        if platform == 'github':
            owner, name = repo.split('/')
            payload = client.request('github', 'https://api.github.com/graphql',
                                     {'query':gh_query(kind), 'variables':{'owner':owner,'name':name,'cursor':cursor}})
            meta = payload.get('data',{}).get('repository')
            if not meta:
                raise CollectionError('NOT_FOUND', 'Repository unavailable')
            if meta['isPrivate']:
                raise CollectionError('PRIVATE_REPOSITORY', 'Only public study repositories are collected')
            connection = meta['threads']
            nodes = connection['nodes']
            total = connection['totalCount']
            more = connection['pageInfo']['hasNextPage']
            next_cursor = connection['pageInfo']['endCursor']
            resolved = meta['nameWithOwner']
            enabled = meta['hasDiscussionsEnabled'] if kind=='discussions' else meta['hasIssuesEnabled'] if kind=='issues' else None
            if more and (not next_cursor or next_cursor == cursor):
                raise CollectionError('PAGINATION_ERROR', 'GitHub cursor did not advance')
        else:
            url = f'https://huggingface.co/api/models/{quote(repo,safe="/")}/discussions?' + urlencode({'p':page})
            payload = client.request('hf', url)
            nodes, total, start = payload['discussions'], payload['count'], payload['start']
            more = start + len(nodes) < total
            next_cursor = None
            resolved = (nodes[0].get('repo') or {}).get('name',repo) if nodes else repo
            enabled = True
        if type(total) is not int or total < 0 or not isinstance(nodes, list):
            raise CollectionError('SCHEMA_ERROR', 'Invalid pagination response')
        if more and not nodes:
            raise CollectionError('PAGINATION_ERROR', 'Empty page before end')
        fetched = now()
        normalized = [normalize(platform,repo,kind,n,fetched) for n in nodes]
        # The page, its items and the next cursor are committed together.
        with db:
            db.execute('INSERT OR REPLACE INTO pages VALUES (?,?,?,?,?,?)',
                       (*key,page,fetched,json.dumps(payload,ensure_ascii=True)))
            db.executemany('INSERT OR REPLACE INTO items VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)', normalized)
            count = db.execute('SELECT COUNT(*) FROM items WHERE platform=? AND repository=? AND kind=?',key).fetchone()[0]
            state = 'RUNNING' if more else ('COMPLETE' if count==total else 'COUNT_MISMATCH')
            db.execute('''UPDATE tasks SET status=?,cursor=?,page=?,error=?,
                          started=COALESCE(started,?),finished=?,resolved_repository=?,
                          feature_enabled=?,expected_count=?
                          WHERE platform=? AND repository=? AND kind=?''',
                       (state,next_cursor,page+1,'' if state!='COUNT_MISMATCH' else
                        'Distinct observed count differs from API total; repository changed during paging. Retry this task.',
                        fetched,None if more else fetched,resolved,enabled,total,*key))
        print(f'  {kind}: saved page {page+1}, {count}/{total} threads' + (f' [{state}]' if not more else ''), flush=True)
        if not more:
            return
        cursor, page = next_cursor, page+1
        time.sleep(pause)


def write_csv(path, fields, rows):
    temp = path.with_name(path.name+'.tmp')
    with temp.open('w',encoding='utf-8-sig',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=fields,extrasaction='ignore')
        writer.writeheader()
        for row in rows:
            # Prevent downloaded titles from being interpreted as spreadsheet formulas.
            safe = {k: ("'"+v if isinstance(v,str) and v.startswith(('=','+','-','@','\t','\r')) else v)
                    for k,v in row.items()}
            writer.writerow(safe)
        f.flush(); os.fsync(f.fileno())
    os.replace(temp,path)


def export(db, models, out, cutoff):
    end = datetime.strptime(cutoff,'%Y-%m-%d').replace(tzinfo=UTC)+timedelta(days=1)
    tasks = [dict(x) for x in db.execute('SELECT * FROM tasks ORDER BY platform,repository,kind')]
    per_repo, summary_lookup = [], {}
    task_lookup = {(t['platform'],t['repository'],t['kind']):t for t in tasks}
    for t in tasks:
        key = (t['platform'],t['repository'],t['kind'])
        rows = [dict(x) for x in db.execute('SELECT * FROM items WHERE platform=? AND repository=? AND kind=?',key)]
        groups = [('gh_'+{'issues':'issues','pullRequests':'prs','discussions':'discussions'}[t['kind']],rows)] if t['platform']=='github' else [
            ('hf_threads_including_prs',rows),('hf_discussions_without_prs',[x for x in rows if not x['is_pr']]),
            ('hf_prs',[x for x in rows if x['is_pr']])]
        for metric, group in groups:
            before = [x for x in group if dt(x['created']) < end]
            complete = t['status']=='COMPLETE'
            r = {'platform':t['platform'],'repository':t['repository'],'resolved_repository':t['resolved_repository'],
                 'metric':metric,'collection_status':t['status'],'feature_enabled_now':t['feature_enabled'],
                 'created_through_cutoff_count':len(before) if complete else '',
                 'all_observed_count':len(group) if complete else '',
                 'partial_observed_count':len(group), 'cutoff_inclusive_UTC':cutoff,
                 'collection_started_UTC':t['started'],'collection_finished_UTC':t['finished'],
                 'error':t['error'] or ''}
            for state in ('open','closed','merged','draft'):
                r[f'all_observed_{state}_at_collection'] = sum(
                    bool(x['draft']) if state=='draft' else x['state']==state for x in group) if complete else ''
            r['draft_count_note'] = 'GitHub draft PRs are also in open PRs; do not sum draft with open.'
            per_repo.append(r)
            summary_lookup[(t['platform'],t['repository'],metric)] = r
    hf_metrics = ['hf_threads_including_prs','hf_discussions_without_prs','hf_prs']
    gh_metrics = ['gh_issues','gh_prs','gh_discussions']
    metric_names = gh_metrics + hf_metrics
    counts_fields = ['model_id','github_repository','original_github_url','mentioned_in_HF_original','cutoff_inclusive_UTC']
    for m in metric_names:
        counts_fields += [m+'_created_through_cutoff',m+'_all_observed',m+'_collection_status']
    counts_fields += ['hf_issues_count','hf_issues_status','github_metrics_scope']
    model_rows=[]
    for model in models:
        r = dict(model,cutoff_inclusive_UTC=cutoff)
        for m in metric_names:
            platform = 'github' if m.startswith('gh_') else 'hf'
            repo = model['github_repository'] if platform=='github' else model['model_id']
            a = summary_lookup[(platform,repo,m)]
            r[m+'_created_through_cutoff'] = a['created_through_cutoff_count']
            r[m+'_all_observed'] = a['all_observed_count']
            r[m+'_collection_status'] = a['collection_status']
        r.update(hf_issues_count='',hf_issues_status='NOT_APPLICABLE_NO_SEPARATE_HF_ISSUE_TYPE',
                 github_metrics_scope='Entire linked repository; shared repositories repeat across model rows')
        model_rows.append(r)
    write_csv(out/'model_counts_148.csv', counts_fields, model_rows)
    write_csv(out/'repository_counts.csv', list(per_repo[0]), per_repo)
    write_csv(out/'collection_audit.csv',list(tasks[0]),tasks)
    write_csv(out/'model_repository_mapping.csv',list(models[0]),models)
    def all_threads():
        for x in db.execute('SELECT * FROM items ORDER BY platform,repository,kind,number'):
            r=dict(x)
            r['created_through_cutoff'] = int(dt(r['created']) < end)
            r['task_status'] = task_lookup[(r['platform'],r['repository'],r['kind'])]['status']
            yield r
    fields=['platform','repository','kind','number','created','title','url','state','closed','merged',
            'is_pr','draft','category','answered','fetched','created_through_cutoff','task_status']
    write_csv(out/'thread_records.csv',fields,all_threads())
    # Reconcile disjoint HF partitions only after successful full collection.
    for repo in {x['model_id'] for x in models}:
        a=[summary_lookup[('hf',repo,m)] for m in hf_metrics]
        if all(x['collection_status']=='COMPLETE' for x in a):
            for f in ('created_through_cutoff_count','all_observed_count'):
                assert a[0][f] == a[1][f]+a[2][f], (repo,f)
    states={r[0]:r[1] for r in db.execute('SELECT status,COUNT(*) FROM tasks GROUP BY status')}
    result={'models':len(models),'unique_github_repositories':len({x['github_repository'] for x in models}),
            'hf_repositories':len({x['model_id'] for x in models}),'cutoff_inclusive_UTC':cutoff,
            'task_status_counts':states,'complete_model_rows':sum(all(r[m+'_collection_status']=='COMPLETE' for m in metric_names) for r in model_rows),
            'exported_UTC':now(),'status_note':'Missing/failed counts remain blank, never zero. Current states are not historical cutoff states.',
            'output_dir':str(out),'collector_version':VERSION}
    tmp=out/'summary.json.tmp'; tmp.write_text(json.dumps(result,indent=2),encoding='utf8');os.replace(tmp,out/'summary.json')
    print(json.dumps(result,indent=2),flush=True)
    return result


def main():
    here=Path(__file__).resolve().parents[2]
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models',type=Path,default=here/'data/rq0_dataset_construction/community_collection/model_repository_mapping.csv')
    p.add_argument('--output-dir',type=Path,default=here/'results/rq0_dataset_construction/community_collection_recollected')
    p.add_argument('--cutoff',default='2025-11-30',help='Inclusive UTC creation date, YYYY-MM-DD')
    p.add_argument('--platform',choices=['both','github','hf'],default='both')
    p.add_argument('--prepare-only',action='store_true',help='Create mapping/database/blank outputs without network')
    p.add_argument('--export-only',action='store_true',help='Rebuild CSVs from saved data without network')
    p.add_argument('--retry-failed',action='store_true',help='Restart failed tasks from page 1; retain completed tasks')
    p.add_argument('--no-prompt',action='store_true',help='Use environment tokens only; public HF otherwise')
    p.add_argument('--max-tasks',type=int,default=0,help='Optional pilot task limit; 0=all')
    p.add_argument('--pause',type=float,default=0.25)
    p.add_argument('--max-rate-wait',type=int,default=3600,help='Maximum wait in seconds before saving/stopping')
    args=p.parse_args()
    datetime.strptime(args.cutoff,'%Y-%m-%d')
    models=load_models(args.models)
    args.output_dir=args.output_dir.resolve();args.output_dir.mkdir(parents=True,exist_ok=True)
    db=open_db(args.output_dir/'community_collection.sqlite',models)
    try:
        if args.prepare_only or args.export_only:
            export(db,models,args.output_dir,args.cutoff);return
        platforms=['github','hf'] if args.platform=='both' else [args.platform]
        if args.retry_failed:
            with db:
                for platform in platforms:
                    failed=db.execute("SELECT repository,kind FROM tasks WHERE platform=? AND status NOT IN ('COMPLETE','PENDING','RUNNING')",(platform,)).fetchall()
                    for t in failed:
                        key=(platform,t['repository'],t['kind'])
                        db.execute('DELETE FROM items WHERE platform=? AND repository=? AND kind=?',key)
                        db.execute('DELETE FROM pages WHERE platform=? AND repository=? AND kind=?',key)
                        db.execute("UPDATE tasks SET status='PENDING',page=0,cursor=NULL,error=NULL,started=NULL,finished=NULL WHERE platform=? AND repository=? AND kind=?",key)
        placeholders=','.join('?' for _ in platforms)
        todo=db.execute(f"SELECT * FROM tasks WHERE platform IN ({placeholders}) AND status IN ('PENDING','RUNNING') ORDER BY platform,repository,kind",platforms).fetchall()
        if args.max_tasks:todo=todo[:args.max_tasks]
        needed={x['platform'] for x in todo}
        gh=os.environ.get('GITHUB_TOKEN','').strip() if 'github' in needed else ''
        hf=os.environ.get('HF_TOKEN','').strip() if 'hf' in needed else ''
        if not args.no_prompt:
            if 'github' in needed and not gh:
                gh=getpass.getpass('GitHub token (hidden; required for Discussions GraphQL): ').strip()
            if 'hf' in needed and not hf:
                hf=getpass.getpass('HF token (hidden; Enter for public unauthenticated access): ').strip()
        client=Client(gh,hf,max_wait=args.max_rate_wait)
        blocked=set()
        if 'github' in needed and not gh:
            print('GitHub skipped: token required. No GitHub failures/zeros are invented. Resume with a token.',flush=True)
            blocked.add('github')
        for i,t in enumerate(todo,1):
            if t['platform'] in blocked:continue
            print(f"[{i}/{len(todo)}] {t['platform']} {t['repository']} {t['kind']}",flush=True)
            key=(t['platform'],t['repository'],t['kind'])
            try:
                collect_task(db,t,client,pause=args.pause)
            except (CollectionError,KeyError,ValueError,TypeError) as e:
                code=e.code if isinstance(e,CollectionError) else 'SCHEMA_ERROR'
                # Error messages can originate remotely. Remove token values defensively.
                message=str(e)
                for token in (gh,hf):
                    if token:message=message.replace(token,'[REDACTED]')
                with db:db.execute('UPDATE tasks SET status=?,error=?,finished=? WHERE platform=? AND repository=? AND kind=?',
                                   (code,message[:500],now(),*key))
                print(f'  {code}: {message[:180]}',flush=True)
                if isinstance(e,CollectionError) and e.stop:
                    blocked.add(t['platform'])
                    print('  Saved progress; this platform paused. Use --retry-failed after fixing/waiting.',flush=True)
            if i%10==0:export(db,models,args.output_dir,args.cutoff)
            time.sleep(args.pause)
    except KeyboardInterrupt:
        print('\nInterrupted. Every completed page is saved; rerun the same command to resume.',flush=True)
    finally:
        # A completed network request is committed before proceeding to the next page.
        try:export(db,models,args.output_dir,args.cutoff)
        finally:db.close()


if __name__=='__main__':
    main()
