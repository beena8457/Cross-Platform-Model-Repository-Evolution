"""Independently check saved input unions, four BH families, F tails and reuse."""
from pathlib import Path
from collections import defaultdict
from datetime import datetime,timezone,timedelta
import csv,json,math,gzip,shutil
import numpy as np
from scipy.stats import f as f_distribution
from run_macro_granger import GROUPS,PERIODS,read,save,digest

BASE=Path(__file__).resolve().parents[2]

def main():
    out=BASE/'results/rq3_cross_platform_analysis';rows=read(out/'All_10064_Tests.csv')
    assert len(rows)==10064
    assert len({(r['model_id'],r['period'],r['GH_category'],r['HF_category'],r['direction']) for r in rows})==10064
    assert {r['model_id'] for r in rows}=={r['model_id'] for r in read(BASE/'data/rq3_cross_platform_analysis/Model_Cohort_148.csv')}
    for period in PERIODS:
        for analysis,n in [('Total commits',296),('Macro categories',4736)]:
            family=[r for r in rows if r['period']==period and r['analysis']==analysis];assert len(family)==n
            p=np.array([float(r['raw_p']) if r['status']=='COMPUTED' else 1 for r in family])
            order=np.argsort(p,kind='stable');adjusted=np.minimum.accumulate((p[order]*n/np.arange(1,n+1))[::-1])[::-1].clip(0,1)
            for rank,i in enumerate(order):
                r=family[i]
                if r['status']=='COMPUTED':
                    assert math.isclose(float(r['BH_q']),float(adjusted[rank]),rel_tol=1e-12,abs_tol=1e-14)
                    actual=float(f_distribution.sf(float(r['F']),int(r['df_numerator']),int(r['df_denominator'])))
                    assert math.isclose(float(r['raw_p']),actual,rel_tol=1e-6,abs_tol=1e-12)
                else:assert not r['F'] and not r['raw_p'] and not r['BH_q']
    # Count sets of commit identifiers independently of the main counter-based union.
    sets=defaultdict(set);model_ids={r['model_id'] for r in rows}
    for r in read(BASE/'data/rq3_cross_platform_analysis/Final_Unique_Commit_Labels_53792.csv'):
        day=datetime.fromtimestamp(float(r['author_unix_timestamp']),timezone.utc).date()
        week=(day-timedelta(days=(day.weekday()-4)%7)).isoformat()
        cats={c.strip() for c in r['categories'].split(';') if c.strip()}
        groups=['Total commits']+[g for g,children in GROUPS.items() if cats.intersection(children)]
        for model in {s.strip() for s in r['linked_model_ids'].split(';')} & model_ids:
            for group in groups:sets[model,('GH' if r['platform']=='github' else 'HF'),week,group].add((r['repository'].lower(),r['commit_hash']))
    weekly=read(out/'Weekly_Macro_Counts.csv');values=defaultdict(dict)
    for r in weekly:
        key=(r['model_id'],r['platform'],r['week_start_UTC'],r['category'])
        assert int(r['commits'])==len(sets[key])
        values[r['model_id'],r['period'],r['platform'],r['category']][r['week_start_UTC']]=int(r['commits'])
    # Reproduce the original activity-only window ranking without changing dates.
    selected={r['model_id']:r for r in read(BASE/'data/rq3_cross_platform_analysis/Selected_Window_Dates_148.csv')}
    regenerated=[]
    for m in read(BASE/'data/rq3_cross_platform_analysis/Model_Cohort_148.csv'):
        model=m['model_id'];gh=values[model,PERIODS[0],'GH','Total commits'];hf=values[model,PERIODS[0],'HF','Total commits']
        dates=sorted(gh);candidates=[]
        for i in range(max(0,len(dates)-25)):
            days=dates[i:i+26];a=np.array([gh[d]>0 for d in days]);b=np.array([hf[d]>0 for d in days])
            minimum=int(min(a.sum(),b.sum()));both=int(np.count_nonzero(a&b));adjacent=int(np.count_nonzero(a[:-1]&b[1:])+np.count_nonzero(b[:-1]&a[1:]))
            candidates.append(((-minimum,-both,-adjacent,days[0]),days[0],(datetime.fromisoformat(days[-1])+timedelta(days=6)).date().isoformat()))
        best=min(candidates) if candidates else None
        status=('MISSING_SAVED_PLATFORM_HISTORY' if not m['first_github_commit_UTC'] or not m['first_hf_commit_UTC'] else
                'SHARED_HISTORY_SHORTER_THAN_WINDOW' if best is None else
                'NO_WINDOW_WITH_BOTH_PLATFORMS_ACTIVE' if best[0][0]==0 else
                'ACTIVITY_TOO_CONCENTRATED_FOR_MINIMAL_FILTER' if best[0][0]>-2 else 'DESCRIPTIVE_ACTIVITY_CANDIDATE')
        eligible=status=='DESCRIPTIVE_ACTIVITY_CANDIDATE';start=best[1] if eligible else '';end=best[2] if eligible else ''
        assert (status,start,end)==(selected[model]['window_selection_status'],selected[model]['selected_start_UTC'],selected[model]['selected_end_UTC'])
        regenerated.append(dict(model_id=model,status=status,start_UTC=start,end_UTC=end,windows_evaluated=len(candidates)))
    save(out/'Reproduced_Window_Selection_148.csv',regenerated)
    checked=0
    for r in rows:
        if r['status']!='COMPUTED':continue
        s=values[r['model_id'],r['period'],r['source_platform'],r['source_category']]
        t=values[r['model_id'],r['period'],r['target_platform'],r['target_category']]
        days=sorted(s);assert days==sorted(t)
        x=np.array([s[d] for d in days],dtype=float);y=np.array([t[d] for d in days],dtype=float)
        d0=np.column_stack([np.ones(len(y)-1),y[:-1]])
        d1=np.column_stack([np.ones(len(y)-1),y[:-1],x[:-1]])
        b0=np.linalg.lstsq(d0,y[1:],rcond=None)[0];b1=np.linalg.lstsq(d1,y[1:],rcond=None)[0]
        ss0=np.sum((y[1:]-d0@b0)**2);ss1=np.sum((y[1:]-d1@b1)**2)
        f=(ss0-ss1)/(ss1/(len(y)-4))
        assert np.isclose(f,float(r['F']),rtol=1e-7,atol=1e-8)
        assert np.isclose(b1[-1],float(r['source_lag_coefficient']),rtol=1e-7,atol=1e-8)
        checked+=1
    old=read(BASE/'data/rq3_cross_platform_analysis/Existing_Total_Commit_Tests_592.csv')
    lookup={(r['model_id'],r['period'],r['direction']):r for r in rows if r['analysis']=='Total commits'}
    for r in old:
        new=lookup[r['model_id'],r['period'],r['direction']];assert r['status']==new['status']
        if r['status']=='COMPUTED':
            assert float(r['F_statistic'])==float(new['F']) and float(r['nominal_p'])==float(new['raw_p'])
    verification=dict(planned_tests=10064,independently_verified_estimable_tests=checked,
                      BH_families_verified=4,macro_test_count=9472,total_test_count=592,
                      distinct_commit_union_weekly_rows_verified=len(weekly),all_existing_total_F_and_p_preserved=True,
                      source_labels_changed=False,selected_windows_changed=False,original_window_selection_reproduced_for_models=148,
                      results_SHA256=digest(out/'All_10064_Tests.csv'))
    (out/'Verification.json').write_text(json.dumps(verification,indent=2)+'\n')
    # A compact copy is useful for the replication package.
    with (out/'Weekly_Macro_Counts.csv').open('rb') as src,gzip.open(out/'Weekly_Macro_Counts.csv.gz','wb') as dst:shutil.copyfileobj(src,dst)
    print(json.dumps(verification,indent=2))

if __name__=='__main__':main()
