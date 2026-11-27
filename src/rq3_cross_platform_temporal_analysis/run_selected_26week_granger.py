"""Repeat the fixed lag-one tests within the previously selected 26-week windows."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import csv,json,re,hashlib,sys
from pathlib import Path
from collections import Counter
from concurrent.futures import ProcessPoolExecutor,as_completed
import run_all_projects_total_granger as base
from statsmodels.stats.multitest import multipletests

ROOT=Path(__file__).resolve().parents[2]
NUM=ROOT/'data/rq3_cross_platform_temporal_analysis/weekly_core_inputs'
SELECTION=ROOT/'data/rq3_cross_platform_temporal_analysis/weekly_core_inputs/Selected_Window_Dates_148.csv'
OUT=ROOT/'results/rq3_cross_platform_temporal_analysis/recomputed/granger_six_months'
base.SPECS=[('weekly',1,'Selected-window exploratory one-week lag')]
base.WINDOWS=['Previously selected 26-week window']
def slug(s):return re.sub(r'[^a-zA-Z0-9_.-]','_',s)[:95]+'_'+hashlib.sha256(s.encode()).hexdigest()[:8]
def run(job):
    outcome=job.pop('outcome');selection=job.pop('selection');result=base.worker(job)
    for section in ['results','diagnostics','stationarity']:
        for r in result[section]:
            r['outcome']=outcome;r['window_selection_status']=selection['status']
            r['selected_start_UTC']=selection['selected_start_UTC'];r['selected_end_UTC']=selection['selected_end_UTC']
            if section=='results' and not selection['selected_start_UTC']:
                r['reason']='No previously selected window: '+selection['status']
                for field in ['github_commits','hf_commits','github_active_intervals','hf_active_intervals','target_nonzero_effective_responses']:r[field]=''
    return result
def main():
    OUT.mkdir(parents=True,exist_ok=True)
    selection=base.read(SELECTION);assert len(selection)==148
    outcomes=['Total']+[x for x in json.loads((ROOT/'data/rq3_cross_platform_temporal_analysis/classification/codebook.json').read_text()) if x!='Unclear']
    plan={'models':148,'models_with_selected_windows':sum(bool(x['selected_start_UTC']) for x in selection),'outcomes':outcomes,
          'frequency':'weekly','lag':1,'window_weeks':26,'window_days':182,'planned_primary_family':4144,
          'selection_file':SELECTION.name,'selection_sha256':base.digest(SELECTION),
          'window_selection':'Reuse previously selected dates without changing or optimizing them. Dates differ by model. No fallback to best-available windows.',
          'selection_limit':'Windows were selected for favorable total-activity patterns, not by p-values. All tests are conditional exploratory analyses. BH does not remove selection bias.',
          'worker_sha256':hashlib.sha256(Path(base.__file__).read_bytes()).hexdigest()}
    (OUT/'Analysis_Plan.json').write_text(json.dumps(plan,indent=2),encoding='utf-8')
    jobs=[]
    for m in selection:
        path=NUM/f'{slug(m["model_id"])}_shared_weekly.csv'
        rows=base.read(path)
        selected=[r for r in rows if m['selected_start_UTC'] and m['selected_start_UTC']<=r['period_start_UTC'] and r['period_end_UTC']<=m['selected_end_UTC']]
        if m['selected_start_UTC']:
            assert len(selected)==26 and selected[0]['period_start_UTC']==m['selected_start_UTC'] and selected[-1]['period_end_UTC']==m['selected_end_UTC']
            assert sum(int(r['github__Total']) for r in selected)==int(m['best_github_commits'])
            assert sum(int(r['hf__Total']) for r in selected)==int(m['best_hf_commits'])
        for outcome in outcomes:
            cache=ROOT/'cache/rq3_selected'/hashlib.sha256(outcome.encode()).hexdigest()[:8];cache.mkdir(parents=True,exist_ok=True)
            jobs.append({'model_id':m['model_id'],'repository':m['github_repository'],'cache':str(cache),
                         'plan_hash':hashlib.sha256((json.dumps(plan,sort_keys=True)+base.digest(path)+outcome).encode()).hexdigest(),
                         'daily_dates':[],'daily_counts':[],'weekly_dates':[r['period_start_UTC'] for r in selected],
                         'weekly_counts':[[int(r['github__'+outcome]),int(r['hf__'+outcome])] for r in selected],
                         'split':'','both_platforms':bool(m['selected_start_UTC']),'outcome':outcome,'selection':m})
    results=[];stationarity=[];diagnostics=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        futures=[pool.submit(run,j) for j in jobs]
        for i,f in enumerate(as_completed(futures),1):
            r=f.result();results.extend(r['results']);diagnostics.extend(r['diagnostics'])
            stationarity.extend(x for x in r['stationarity'] if x['frequency']=='weekly')
            if i%200==0:print(f'Completed {i}/{len(jobs)} model/outcome analyses',flush=True)
    results.sort(key=lambda r:(r['model_id'],r['outcome'],r['direction']))
    assert len(results)==4144 and len({(r['model_id'],r['outcome'],r['direction']) for r in results})==4144
    for method,key in [('fdr_bh','BH_q_primary_4144'),('fdr_by','BY_q_primary_4144')]:
        adjusted=multipletests([r.get('nominal_p',1) for r in results],method=method)[1]
        for r,q in zip(results,adjusted):r[key]=float(q) if r['status']=='COMPUTED' else ''
    for r in results:
        r['primary_BH_below_0_05']=bool(r['status']=='COMPUTED' and r['BH_q_primary_4144']<.05)
        r['activity_screen_passed']=bool(r['observations']==26 and min(int(r['github_active_intervals'] or 0),int(r['hf_active_intervals'] or 0))>=8)
        r['stationarity_stability_whiteness_screen_passed']=bool(r['stationarity_screen_passed'] and r['VAR_stable'] is True and r['residual_whiteness_p']!='' and r['residual_whiteness_p']>=.05)
        r['diagnostic_supported_primary_signal']=bool(r['primary_BH_below_0_05'] and r['activity_screen_passed'] and r['stationarity_stability_whiteness_screen_passed'])
        r['interpretation']='Conditional exploratory analysis within a previously selected activity-rich window; BH correction does not remove selection effects; no causal-propagation claim.'
    base.save(OUT/'Primary_With_Half_Period_Checks.csv',results) # Common input name for the figure builder; no halves are tested here.
    base.save(OUT/'Selected_26Week_Granger_Results.csv',results)
    base.save(OUT/'Stationarity_Checks.csv',stationarity)
    base.save(OUT/'VAR_Diagnostics.csv',diagnostics)
    base.save(OUT/'Selected_Window_Dates_148.csv',selection)
    summary={'models':148,'selected_windows':plan['models_with_selected_windows'],'planned_tests':4144,
             'estimable_tests':sum(r['status']=='COMPUTED' for r in results),'BH_signals':sum(r['primary_BH_below_0_05'] for r in results),
             'models_with_BH_signals':len({r['model_id'] for r in results if r['primary_BH_below_0_05']}),
             'signals_passing_combined_screen':sum(r['diagnostic_supported_primary_signal'] for r in results),
             'nonestimable_reasons':dict(Counter(r.get('reason') for r in results if r['status']!='COMPUTED'))}
    (OUT/'Summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':main()
