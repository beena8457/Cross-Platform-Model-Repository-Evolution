"""Fixed weekly lag-one exploratory tests, all 148 models and 14 outcomes."""
import os
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[key]='1'
import sys, csv, json, re, hashlib, inspect, html, zipfile
from pathlib import Path
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import run_all_projects_total_granger as base
import numpy as np
from statsmodels.stats.multitest import multipletests

ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'data/rq3_cross_platform_temporal_analysis/weekly_core_inputs'
OUT=ROOT/'results/rq3_cross_platform_temporal_analysis/recomputed/granger_full'
base.SPECS=[('weekly',1,'Fixed one-week lag exploratory specification')]

def slug(model):
    return re.sub(r'[^a-zA-Z0-9_.-]', '_', model)[:95]+'_'+hashlib.sha256(model.encode()).hexdigest()[:8]

def calculate(job):
    outcome=job.pop('outcome')
    result=base.worker(job)
    for section in ['results','stationarity','diagnostics','scopes']:
        for row in result[section]: row['outcome']=outcome
    return result

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    models=base.read(SOURCE/'Model_Analysis_And_Ranking_148.csv')
    outcomes=['Total']+[c for c in json.loads((ROOT/'data/rq3_cross_platform_temporal_analysis/classification/codebook.json').read_text()) if c!='Unclear']
    plan={'models':148,'outcomes':outcomes,'frequency':'weekly','lag':1,'windows':base.WINDOWS,'directions':[x[0] for x in base.DIRECTIONS],
          'cutoff':'2025-11-30','weeks':'Complete Friday-Thursday weeks','method':'Raw-count intercept SSR F test; shared period only',
          'primary_family':4144,'all_windows_family':12432,'adjustment':'BH primary family, BH all windows, BY all windows sensitivity',
          'worker_sha256':hashlib.sha256(inspect.getsource(base.worker).encode()).hexdigest()}
    jobs=[]
    for m in models:
        path=SOURCE/f'{slug(m["model_id"])}_shared_weekly.csv'
        rows=base.read(path); dates=[r['period_start_UTC'] for r in rows]
        assert len(rows)==int(m['shared_complete_weeks'])
        split=dates[len(dates)//2] if dates else ''
        for outcome in outcomes:
            cache=ROOT/'cache/rq3_full'/hashlib.sha256(outcome.encode()).hexdigest()[:8];cache.mkdir(parents=True,exist_ok=True)
            fingerprint=hashlib.sha256((json.dumps(plan,sort_keys=True)+base.digest(path)+outcome).encode()).hexdigest()
            jobs.append({'model_id':m['model_id'],'repository':m['github_repository'],'cache':str(cache),'plan_hash':fingerprint,
                         'daily_dates':[],'daily_counts':[],'weekly_dates':dates,
                         'weekly_counts':[[int(r['github__'+outcome]),int(r['hf__'+outcome])] for r in rows],
                         'split':split,'both_platforms':bool(m['first_hf_commit_UTC'] and m['first_github_commit_UTC']),'outcome':outcome})
    (OUT/'Analysis_Plan.json').write_text(json.dumps(plan,indent=2),encoding='utf-8')
    results=[];stationarity=[];diagnostics=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        futures=[pool.submit(calculate,j) for j in jobs]
        for i,future in enumerate(as_completed(futures),1):
            r=future.result();results.extend(r['results'])
            stationarity.extend(x for x in r['stationarity'] if x['frequency']=='weekly')
            diagnostics.extend(r['diagnostics'])
            if i%100==0: print(f'Completed {i}/{len(jobs)} model/outcome series',flush=True)
    results.sort(key=lambda r:(r['model_id'],r['outcome'],r['window'],r['direction']))
    assert len(results)==12432
    primary=[r for r in results if r['window']=='Full common period']
    assert len(primary)==4144
    for family,name,method in [(primary,'BH_q_primary_4144','fdr_bh'),(results,'BH_q_all_windows_12432','fdr_bh'),(results,'BY_q_all_windows_12432','fdr_by')]:
        adjusted=multipletests([r.get('nominal_p',1) for r in family],method=method)[1]
        for r,q in zip(family,adjusted):
            r[name]=float(q) if r['status']=='COMPUTED' else ''
    for r in results:
        r['primary_BH_below_0_05']=bool(r.get('BH_q_primary_4144','')!='' and r['BH_q_primary_4144']<.05)
        r['all_windows_BH_below_0_05']=bool(r.get('BH_q_all_windows_12432','')!='' and r['BH_q_all_windows_12432']<.05)
        r['activity_screen_passed']=r['observations']>=26 and min(r['github_active_intervals'],r['hf_active_intervals'])>=8
        r['stationarity_stability_whiteness_screen_passed']=bool(r['stationarity_screen_passed'] and r['VAR_stable'] is True and r['residual_whiteness_p']!='' and r['residual_whiteness_p']>=.05)
        r['diagnostic_supported_primary_signal']=bool(r['primary_BH_below_0_05'] and r['activity_screen_passed'] and r['stationarity_stability_whiteness_screen_passed'])
        if r['observations']==0:
            for field in ['github_commits','hf_commits','github_active_intervals','hf_active_intervals','target_nonzero_effective_responses']:
                r[field]=''
    base.save(OUT/'All_Weekly_Granger_Results.csv',results)
    base.save(OUT/'Primary_Weekly_Granger_Results.csv',primary)
    base.save(OUT/'Stationarity_Checks.csv',stationarity)
    base.save(OUT/'VAR_Diagnostics.csv',diagnostics)
    primary_hits=[r for r in primary if r['primary_BH_below_0_05']]
    base.save(OUT/'Primary_BH_Signals_For_Review.csv',primary_hits, list(primary[0]))
    index={(r['model_id'],r['outcome'],r['direction'],r['window']):r for r in results}
    for r in primary:
        halves=[index[r['model_id'],r['outcome'],r['direction'],w] for w in base.WINDOWS[1:]]
        r['halves_computed']=sum(h['status']=='COMPUTED' for h in halves)
        r['halves_nominal_below_0_05']=sum(h.get('nominal_p',1)<.05 for h in halves)
        r['halves_all_windows_BH_below_0_05']=sum(h['all_windows_BH_below_0_05'] for h in halves)
    base.save(OUT/'Primary_With_Half_Period_Checks.csv',primary)
    summaries=[]
    for outcome in outcomes:
        subset=[r for r in primary if r['outcome']==outcome]
        summaries.append({'outcome':outcome,'planned_tests':len(subset),'computed_tests':sum(r['status']=='COMPUTED' for r in subset),
                          'primary_BH_signals':sum(r['primary_BH_below_0_05'] for r in subset),
                          'models_with_primary_BH_signals':len({r['model_id'] for r in subset if r['primary_BH_below_0_05']}),
                          'activity_and_diagnostic_supported_signals':sum(r['diagnostic_supported_primary_signal'] for r in subset),
                          'signals_repeated_in_both_halves_nominal':sum(r['primary_BH_below_0_05'] and r['halves_nominal_below_0_05']==2 for r in subset),
                          'signals_repeated_in_both_halves_BH':sum(r['primary_BH_below_0_05'] and r['halves_all_windows_BH_below_0_05']==2 for r in subset)})
    base.save(OUT/'Outcome_Summary.csv',summaries)
    model_summary=[]
    for m in models:
        subset=[r for r in primary if r['model_id']==m['model_id']]
        model_summary.append({'model_id':m['model_id'],'github_repository':m['github_repository'],
                              'primary_tests_computed':sum(r['status']=='COMPUTED' for r in subset),
                              'primary_BH_signals':sum(r['primary_BH_below_0_05'] for r in subset),
                              'activity_and_diagnostic_supported_signals':sum(r['diagnostic_supported_primary_signal'] for r in subset),
                              'signals_repeated_in_both_halves_BH':sum(r['primary_BH_below_0_05'] and r['halves_all_windows_BH_below_0_05']==2 for r in subset)})
    base.save(OUT/'Model_Summary_148.csv',model_summary)
    summary={'models':148,'outcomes':14,'planned_primary_tests':4144,'planned_all_window_tests':len(results),
             'computed_all_window_tests':sum(r['status']=='COMPUTED' for r in results),'computed_primary_tests':sum(r['status']=='COMPUTED' for r in primary),
             'primary_BH_signals':len(primary_hits),'models_with_primary_BH_signals':len({r['model_id'] for r in primary_hits}),
             'activity_and_diagnostic_supported_primary_signals':sum(r['diagnostic_supported_primary_signal'] for r in primary),
             'primary_signals_repeated_in_both_halves_BH':sum(r['halves_all_windows_BH_below_0_05']==2 for r in primary_hits),
             'nonestimable_reasons':dict(Counter(r.get('reason') for r in results if r['status']!='COMPUTED'))}
    (OUT/'Summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2),flush=True)
    make_report(summary,summaries,primary_hits)

def make_report(summary,summaries,hits):
    methods='''# Exploratory weekly Granger analysis

We tested total commits and each of 13 substantive categories for all 148 model-linked platform pairs. Unclear and Unresolved are excluded as category outcomes; Total includes every recorded commit. Categories can overlap. Each pair uses its shared observed period through 30 November 2025, complete Friday–Thursday weeks, raw counts, an intercept and one weekly lag. Zeros after first observed platform activity are retained. No search for the best lag or favorable window was performed.

The primary family comprises 4,144 planned tests (148 models × 14 outcomes × two directions). First- and second-half checks split at the middle complete week, giving 12,432 tests across all windows. BH is reported separately for the primary family and for all windows. An additional BY all-window adjustment addresses arbitrary dependence more conservatively. Undefined tests have blank reported p/q values and enter the adjustment as 1 to retain the planned family size. Shared GitHub histories, overlapping windows and overlapping categories create dependence; ordinary BH's assumptions are not guaranteed here.

The SSR F test checks whether the source's lagged count improves a target equation already containing the target's own lag. Every computed F/p was independently recomputed from restricted and unrestricted regression residual sums of squares and checked against the corresponding VAR equation. The lag coefficient can be positive or negative. In-sample change in R-squared is descriptive and is not out-of-sample forecasting validation.

Diagnostics include ADF with intercept/AIC lag selection, KPSS with intercept/automatic lags, VAR stability, adjusted residual whiteness at eight lags, residual normality and ARCH checks. A supplementary descriptive screen requires both ADF/KPSS screens to pass, stable VAR and whiteness p≥0.05, at least 26 weeks and at least eight active weeks on each platform. Passing this screen does not certify model validity; normality and ARCH results remain separately visible. It does not alter any multiple-testing family.

Half-period tests assess whether a full-period signal repeats. A nonsignificant half is not proof of absence, especially with fewer observations. All results remain exploratory. Sparse and bursty counts, initialization imports, nonstationarity, residual dependence, incomplete histories and proposed rather than fully validated category labels limit inference. A shared GitHub codebase may serve several HF models. Predictive association does not establish causal influence, semantic correspondence, copying, or update propagation.

Source numeric tables are the shared weekly CSVs in RQ3_All_148_Classified_Timelines/Numbers. Mapping is the original RQ3 148-model mapping used by those graphs, not the separate RQ0 77-repository mapping. Full-history plots are context; time before a platform's observed history is not imputed as zero. Per-series input fingerprints and test settings are retained in Cache and Analysis_Plan.json.

Documentation: https://www.statsmodels.org/stable/generated/statsmodels.tsa.stattools.grangercausalitytests.html
Multiple testing: https://www.statsmodels.org/stable/generated/statsmodels.stats.multitest.multipletests.html
'''
    (OUT/'Methods_And_Limitations.md').write_text(methods,encoding='utf-8')
    def table(rows,cols):
        return '<table><thead><tr>'+''.join('<th>'+html.escape(c.replace('_',' '))+'</th>' for c in cols)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+html.escape(f'{r.get(c):.5g}' if isinstance(r.get(c),float) else str(r.get(c,'')))+'</td>' for c in cols)+'</tr>' for r in rows)+'</tbody></table>'
    page='<!doctype html><meta charset="utf-8"><title>Weekly Granger results</title><style>body{font:16px Segoe UI,sans-serif;margin:35px;color:#183248}table{border-collapse:collapse;font-size:13px}td,th{padding:8px;border:1px solid #d1dce5;text-align:left}th{background:#e7f0f6}p{max-width:1000px;line-height:1.55}</style><h1>Exploratory weekly Granger results</h1>'
    page+=f'<p>148 models · total activity and 13 substantive categories · one-week lag · shared observed periods through 30 November 2025.</p><p>{summary["computed_primary_tests"]:,} of 4,144 primary tests were estimable. {summary["primary_BH_signals"]} passed primary BH q&lt;0.05 across {summary["models_with_primary_BH_signals"]} models. {summary["activity_and_diagnostic_supported_primary_signals"]} also passed the supplementary activity and stationarity/stability/whiteness screen. {summary["primary_signals_repeated_in_both_halves_BH"]} repeated in both halves using all-window BH. These are exploratory predictive associations; diagnostic failures and sparse counts limit inference.</p>'
    page+='<p><a href="Primary_With_Half_Period_Checks.csv">All primary results and half checks</a> · <a href="All_Weekly_Granger_Results.csv">All window results</a> · <a href="Model_Summary_148.csv">148-model summary</a> · <a href="Methods_And_Limitations.md">Methods and limitations</a></p>'
    page+='<h2>Outcomes</h2>'+table(summaries,list(summaries[0]))
    page+='<h2>Primary BH signals for review</h2>'+table(sorted(hits,key=lambda r:r['BH_q_primary_4144']),['model_id','outcome','direction','observations','github_active_intervals','hf_active_intervals','nominal_p','BH_q_primary_4144','source_lag_coefficients','stationarity_stability_whiteness_screen_passed','activity_screen_passed','halves_all_windows_BH_below_0_05'])
    (OUT/'Results.html').write_text(page,encoding='utf-8')
    with zipfile.ZipFile(OUT.with_suffix('.zip'),'w',zipfile.ZIP_DEFLATED) as z:
        for p in OUT.glob('*'):
            if p.is_file():z.write(p,p.name)

if __name__=='__main__':main()
