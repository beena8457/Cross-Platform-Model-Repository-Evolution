from pathlib import Path
from collections import Counter
import ast,json,itertools,hashlib
import pandas as pd
import argparse
parser=argparse.ArgumentParser()
parser.add_argument('--archive-root',type=Path,required=True)
parser.add_argument('--out',type=Path,default=Path('rq3_reproduced_results'))
args=parser.parse_args()
ROOT=args.archive_root;OUT=args.out;OUT.mkdir(parents=True,exist_ok=True)
def baskets_from_timeline(frame, field, ties=False):
    d = frame.copy()
    d['analysis_datetime'] = pd.to_datetime(d[field], unit='s', utc=True) if field == 'timestamp' else pd.to_datetime(d[field], utc=True)
    order = ['model_id', 'analysis_datetime'] + (['source', 'commit_hash'] if ties else [])
    d = d.sort_values(order).reset_index(drop=True)
    rows = []
    members = []
    for model, g in d.groupby('model_id', sort=True):
        g = g.sort_values(['analysis_datetime', 'source', 'commit_hash'] if ties else ['analysis_datetime']).reset_index(drop=True)
        ts = g.analysis_datetime.to_list()
        n = len(g)
        end = 0
        last = -1
        gid = 0
        for start in range(n):
            end = max(start, end)
            while end < n and ts[end] - ts[start] <= pd.Timedelta(hours=24):
                end += 1
            current = end - 1
            if current <= last:
                continue
            last = current
            w = g.iloc[start:end]
            if not {'github', 'hf'} <= set(w.source):
                continue
            items = set()
            for platform, cats in zip(w.source, w.category.fillna('')):
                for cat in str(cats).split(','):
                    cat = cat.strip()
                    if cat and cat.lower() not in ['nan', 'none', 'null']:
                        items.add(platform + '_' + cat)
            if not any((x.startswith('github_') for x in items)) or not any((x.startswith('hf_') for x in items)):
                continue
            bid = len(rows)
            rows.append({'basket_id': bid, 'model_id': model, 'group_id': gid, 'window_start': str(w.analysis_datetime.min()), 'window_end': str(w.analysis_datetime.max()), 'basket_items': '; '.join(sorted(items))})
            gid += 1
            for row in w.itertuples():
                members.append({'basket_id': bid, 'model_id': model, 'source': row.source, 'commit_hash': row.commit_hash, 'datetime_UTC': str(row.analysis_datetime), 'commit_message': row.commit_message, 'file_path': row.file_path, 'category': row.category})
    return (pd.DataFrame(rows), pd.DataFrame(members))
raw=ROOT/'data/rq3_cross_platform_temporal_analysis/normalized_commit_times.csv'
df=pd.read_csv(raw);sel=pd.read_csv(ROOT/'data/rq0_dataset_construction/selected_models_dataset.csv');mapping=dict(zip(sel.model_id,sel.github_repos))
df['UTC']=pd.to_datetime(df.timestamp,unit='s',utc=True)
df=df[df.model_id.isin(set(sel.model_id))&df.UTC.lt(pd.Timestamp('2025-11-13T00:00:00Z'))].copy()
assert not df.duplicated(['model_id','source','commit_hash']).any()
baskets,details=baskets_from_timeline(df,'timestamp',ties=True)
baskets.to_csv(OUT/'analysis_24h_baskets.csv',index=False);details.to_csv(OUT/'analysis_window_commit_details.csv',index=False)
sets=[set(s.split('; ')) for s in baskets.basket_items];vocab=sorted(set().union(*sets));bits={v:1<<i for i,v in enumerate(vocab)}
patterns=Counter(sum(bits[v] for v in ss) for ss in sets);counts=Counter()
for mask,weight in patterns.items():
 sub=mask
 while sub:counts[sub]+=weight;sub=(sub-1)&mask
N=len(sets)
def names(mask):return [v for v in vocab if bits[v]&mask]
rows=[]
for union,cnt in counts.items():
 if cnt/N<.01:continue
 a=(union-1)&union
 while a:
  c=union^a
  if c:
   av,cv=names(a),names(c)
   orig=(any(v.startswith('github_') for v in av) and any(v.startswith('hf_') for v in cv)) or (any(v.startswith('hf_') for v in av) and any(v.startswith('github_') for v in cv))
   if orig:
    pure=(all(v.startswith('github_') for v in av) and all(v.startswith('hf_') for v in cv)) or (all(v.startswith('hf_') for v in av) and all(v.startswith('github_') for v in cv))
    rows.append(dict(antecedents='; '.join(av),consequents='; '.join(cv),joint_count=cnt,antecedent_count=counts[a],consequent_count=counts[c],transactions=N,support=cnt/N,confidence=cnt/counts[a],lift=cnt*N/(counts[a]*counts[c]),platform_separated=pure))
  a=(a-1)&union
rules=pd.DataFrame(rows).sort_values(['antecedents','consequents']).reset_index(drop=True);rules.insert(0,'rule_id',[f'AR{i+1:04d}' for i in range(len(rules))])
rules.to_csv(OUT/'all_candidate_rules_support_at_least_001.csv',index=False)
def filt(s,c,l):return rules[rules.support.ge(s-1e-12)&rules.confidence.ge(c-1e-12)&rules.lift.ge(l-1e-12)]
base=filt(.08,.8,1.5).copy();assert len(base)==4
supports=[.01,.02,.04,.06,.08,.10,.15,.20];confs=[.50,.60,.70,.80,.90,.95];lifts=[1,1.25,1.5,1.75,2,2.5,3];baseline_ids=set(base.rule_id);grid=[]
for s,c,l in itertools.product(supports,confs,lifts):
 rr=filt(s,c,l);ids=set(rr.rule_id)
 grid.append(dict(min_support=s,min_confidence=c,min_lift=l,rule_count=len(rr),baseline_rules_retained=len(ids&baseline_ids),jaccard_with_baseline=len(ids&baseline_ids)/len(ids|baseline_ids) if ids|baseline_ids else 1,platform_separated_rule_count=int(rr.platform_separated.sum())))
pd.DataFrame(grid).to_csv(OUT/'threshold_sensitivity_grid.csv',index=False)
wr=[]
for br,ss in zip(baskets.itertuples(),sets):
 hits=[r.rule_id for r in base.itertuples() if (set(r.antecedents.split('; '))|set(r.consequents.split('; ')))<=ss]
 if hits:wr.append(dict(basket_id=br.basket_id,model_id=br.model_id,github_repository=mapping[br.model_id],rule_ids='; '.join(hits),window_start=br.window_start,window_end=br.window_end))
wr=pd.DataFrame(wr);assert len(wr)==142;wr.to_csv(OUT/'baseline_supporting_windows.csv',index=False)
project=wr.groupby('github_repository').agg(supporting_windows=('basket_id','size'),model_count=('model_id','nunique'),models=('model_id',lambda ss:'; '.join(sorted(set(ss))))).reset_index()
all_counts=baskets.assign(github_repository=baskets.model_id.map(mapping)).groupby('github_repository').size();project['all_eligible_windows']=project.github_repository.map(all_counts)
project=project.sort_values(['supporting_windows','github_repository'],ascending=[False,True]);project['ranking_basis']='Baseline-supporting windows; not semantic validity or model importance';project.to_csv(OUT/'project_ranking_by_rule_support.csv',index=False)
for idx,r in base.iterrows():
 sub=wr[wr.rule_ids.str.split('; ').map(lambda z:r.rule_id in z)];base.loc[idx,'supporting_model_count']=sub.model_id.nunique();base.loc[idx,'supporting_github_repositories']=sub.github_repository.str.lower().str.rstrip('/').nunique()
base.to_csv(OUT/'baseline_rules.csv',index=False)
summary=dict(analysis='New exploratory analysis requested 2026-10-28; not integrated into manuscript',source_archive='Zenodo V1 DOI 10.5281/zenodo.21157962',input_sha256=hashlib.sha256(raw.read_bytes()).hexdigest(),models=148,commit_rows=len(df),cutoff='2025-11-12 inclusive UTC',time_basis='Unix author timestamps; not deployment time',transactions=N,transaction_models=int(baskets.model_id.nunique()),window_definition='Original advancing-right-end overlapping event-anchored <=24h windows; both platforms required',rule_definition='Original any-prefix filter; mixed-platform sides allowed; arrow has no temporal direction',thresholds=dict(support=.08,confidence=.8,lift=1.5),baseline_rule_count=len(base),baseline_unique_supporting_windows=len(wr),baseline_supporting_models=int(wr.model_id.nunique()),baseline_supporting_github_urls=int(wr.github_repository.str.lower().str.rstrip('/').nunique()),grid_settings=len(grid),baseline_rules=base.to_dict('records'))
(OUT/'analysis_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in summary.items() if k!='baseline_rules'},indent=2));print(project.head(10)[['github_repository','supporting_windows','model_count']].to_string(index=False))
