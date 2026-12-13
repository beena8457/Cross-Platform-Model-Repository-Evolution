"""Rebuild descriptive RQ0 tables from the saved selected-model records."""
from pathlib import Path
import csv
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
Q0="rq0_dataset_construction"

def read(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def save(p,rows):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def summary(values):
    x=np.asarray(values,dtype=float)
    if not len(x):return dict(n=0,min='',q1='',median='',q3='',max='',mean='')
    return dict(n=len(x),min=float(x.min()),q1=float(np.quantile(x,.25)),median=float(np.median(x)),
                q3=float(np.quantile(x,.75)),max=float(x.max()),mean=float(x.mean()))

def rq0():
    out=ROOT/'results'/Q0
    # The manuscript table uses the supplied reviewed summary, including its
    # activity-specific denominators. It is a separate input from model-level pairs.
    channel=read(ROOT/'data'/Q0/'community_descriptive_statistics_manuscript.csv')
    assert [(r['metric'],int(r['n'])) for r in channel]==[
        ('gh_prs_created',74),('hf_prs_created',142),('gh_discussions_created',74),
        ('hf_discussions_without_prs_created',142),('gh_issues_created',77)]
    save(out/'community_descriptive_statistics_snapshot.csv',channel)
    metrics=read(out/'contributor_overlap_per_model_metrics.csv')
    cover=read(out/'contributor_model_coverage_148.csv')
    save(out/'contributor_counts_per_association.csv',[dict(model_id=r['model_id'],HF=r['HF'],GH=r['GH']) for r in metrics])
    # Preserve the supplied 77-entry working GH counts as an explicit, separate unit.
    gh77=read(ROOT/'data'/Q0/'working_mapping_audit/RQ0_Refined77_Contributor_Counts_Working.csv')
    hf_models={r['model_id'] for r in read(ROOT/'data'/Q0/'hf_contributors_deduplicated.csv')}
    hf=[int(r['HF']) for r in metrics if r['model_id'] in hf_models]
    gh=[int(r['contributors']) for r in gh77]
    stats=[dict(platform='HF',unit='model repository with supplied contributor records',**summary(hf)),
           dict(platform='GH',unit='supplied 77-entry working repository list; mapping unresolved',**summary(gh))]
    save(out/'contributor_count_descriptives_working_77.csv',stats)

if __name__=="__main__":
    rq0()
