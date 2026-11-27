"""148-model total-count Granger analysis; no category labels or diff downloads.

Fixed shared-period tests: daily lags 1/7, weekly lags 1/2, both directions,
full common period and chronological halves. Full-history context is graphed
separately; unavailable pre-platform intervals are not assigned zero counts.
Resumable per-model JSON caches are tied to the plan and input hashes.
"""
import os
for name in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[name]='1'
import sys,csv,json,hashlib,collections,warnings,contextlib,io,html,re,math,argparse
from pathlib import Path
from datetime import datetime,timedelta,timezone,date
from concurrent.futures import ProcessPoolExecutor,as_completed
ROOT=Path(__file__).resolve().parents[2]
if (ROOT/'work/python_packages').is_dir():sys.path.insert(0,str(ROOT/'work/python_packages'))
import numpy as np
from scipy.stats import f as f_distribution
from statsmodels.tsa.stattools import grangercausalitytests,adfuller,kpss
from statsmodels.tsa.api import VAR
from statsmodels.stats.diagnostic import het_arch
from statsmodels.stats.multitest import multipletests
SPECS=[('weekly',1,'Primary exploratory specification'),('daily',7,'Seven-day lag sensitivity'),('daily',1,'One-day lag sensitivity'),('weekly',2,'Two-week lag sensitivity')]
WINDOWS=['Full common period','First half','Second half']
DIRECTIONS=[('GitHub -> Hugging Face',0,1),('Hugging Face -> GitHub',1,0)]
VERSION='step2-total-granger-v1'
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def save(p,rows,fields=None):
    p.parent.mkdir(parents=True,exist_ok=True)
    fields=fields or list(dict.fromkeys(k for r in rows for k in r))
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return h.hexdigest()
def slug(model):return re.sub(r'[^A-Za-z0-9_.-]+','_',model)[:100]+'_'+hashlib.sha256(model.encode()).hexdigest()[:8]
def clean_nonfinite(value,path='',found=None):
    if found is None:found=[]
    if isinstance(value,float) and not math.isfinite(value):found.append(path);return ''
    if isinstance(value,dict):return {k:clean_nonfinite(v,path+'.'+k,found) for k,v in value.items()}
    if isinstance(value,list):return [clean_nonfinite(v,path+f'[{i}]',found) for i,v in enumerate(value)]
    return value
def call(fn):
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always');value=fn()
        return value,' | '.join(str(w.message) for w in caught),''
    except Exception as exc:return None,'',type(exc).__name__+': '+str(exc)
def worker(job):
    model=job['model_id'];out=Path(job['cache']);cache=out/(slug(model)+'.json')
    if cache.exists():
        existing=json.loads(cache.read_text(encoding='utf-8'))
        if existing.get('plan_hash')==job['plan_hash']:return existing
    inputs={}
    for frequency in ['daily','weekly']:
        dates=job[frequency+'_dates'];x=np.asarray(job[frequency+'_counts'],dtype=float).reshape((-1,2))
        inputs[frequency]=dates,x
    split=job['split'];data={};stationarity=[];screen={};scopes=[]
    for frequency,(days,x) in inputs.items():
        for window in WINDOWS:
            indices=list(range(len(days))) if window==WINDOWS[0] else [i for i,d in enumerate(days) if split and ((d<split) if window=='First half' else (d>=split))]
            dates=[days[i] for i in indices];values=x[indices,:]
            data[frequency,window]=(dates,values)
            scope={'model_id':model,'frequency':frequency,'window':window,'observations':len(dates),'split_boundary_UTC':split,
                'start_UTC':dates[0] if dates else '', 'end_UTC':str(date.fromisoformat(dates[-1])+timedelta(days=6 if frequency=='weekly' else 0)) if dates else ''}
            for j,platform in enumerate(['github','hf']):
                scope[platform+'_commits']=int(values[:,j].sum())
                scope[platform+'_active_intervals']=int(np.count_nonzero(values[:,j]))
                row={'model_id':model,'frequency':frequency,'window':window,'platform':platform,'observations':len(values)}
                if len(values)<4 or not len(values) or np.ptp(values[:,j])==0:
                    row.update({'ADF_status':'NOT_ESTIMABLE','KPSS_status':'NOT_ESTIMABLE','reason':'Too few observations or a constant series'})
                else:
                    for name,fn in [('ADF',lambda v:adfuller(v,regression='c',autolag='AIC')),('KPSS',lambda v:kpss(v,regression='c',nlags='auto'))]:
                        result,warn,error=call(lambda:fn(values[:,j]))
                        row[name+'_status']='COMPUTED' if result is not None else 'NOT_ESTIMABLE'
                        row[name+'_warnings']=warn;row[name+'_error']=error
                        if result is not None:row.update({name+'_p':float(result[1]),name+'_statistic':float(result[0]),name+'_lags':int(result[2])})
                passed=row.get('ADF_p',1)<.05 and row.get('KPSS_p',0)>=.05
                row['joint_ADF_KPSS_screen_passed']=passed;screen[frequency,window,platform]=passed;stationarity.append(row)
            scopes.append(scope)
    results=[];diagnostics=[];checks=0
    for frequency,lag,role in SPECS:
        for window in WINDOWS:
            dates,x=data[frequency,window];n=len(x)
            joint=all(screen[frequency,window,p] for p in ['github','hf'])
            reason=('Missing saved platform history' if not job['both_platforms'] else
                    'No complete weekly split boundary for chronological halves' if window!=WINDOWS[0] and not split else
                    'Insufficient observations for lag order' if n<=3*lag+1 else
                    'At least one platform series is constant' if np.any(np.ptp(x,axis=0)==0) else '')
            diag={'model_id':model,'frequency':frequency,'window':window,'lag_order':lag,'observations':n,'stationarity_screen_passed':joint}
            fit=None
            if not reason:
                fit,warn,error=call(lambda:VAR(x).fit(lag,trend='c'))
                diag['VAR_fit_status']='COMPUTED' if fit is not None else 'FAILURE';diag['VAR_fit_error']=error
                if fit is not None:
                    tasks=[('VAR_stable',lambda:bool(fit.is_stable())),
                        ('residual_whiteness_p',lambda:float(fit.test_whiteness(nlags=14 if frequency=='daily' else 8,adjusted=True).pvalue)),
                        ('residual_normality_p',lambda:float(fit.test_normality().pvalue)),
                        ('github_ARCH_p',lambda:float(het_arch(fit.resid[:,0],nlags=7 if frequency=='daily' else 2,ddof=2*lag+1)[1])),
                        ('hf_ARCH_p',lambda:float(het_arch(fit.resid[:,1],nlags=7 if frequency=='daily' else 2,ddof=2*lag+1)[1]))]
                    for name,fn in tasks:
                        value,warn,error=call(fn);diag[name]=value if value is not None and (isinstance(value,bool) or np.isfinite(value)) else ''
                        diag[name+'_status']='COMPUTED' if diag[name]!='' else 'FAILURE';diag[name+'_error']=error;diag[name+'_warnings']=warn
            else:diag['VAR_fit_status']='NOT_ESTIMABLE';diag['reason']=reason
            diagnostics.append(diag)
            for direction,cause,target in DIRECTIONS:
                row={'model_id':model,'github_repository':job['repository'],'analysis_period':'Shared observed period',
                    'frequency':frequency,'window':window,'lag_order':lag,'role':role,'direction':direction,
                    'start_UTC':dates[0] if dates else '', 'end_UTC':str(date.fromisoformat(dates[-1])+timedelta(days=6 if frequency=='weekly' else 0)) if dates else '',
                    'observations':n,'github_commits':int(x[:,0].sum()),'hf_commits':int(x[:,1].sum()),
                    'github_active_intervals':int(np.count_nonzero(x[:,0])),'hf_active_intervals':int(np.count_nonzero(x[:,1])),
                    'target_nonzero_effective_responses':int(np.count_nonzero(x[lag:,target])),
                    'stationarity_screen_passed':joint,'split_boundary_UTC':split,
                    **{k:diag.get(k,'') for k in ['VAR_stable','residual_whiteness_p','residual_normality_p','github_ARCH_p','hf_ARCH_p']}}
                if reason:row.update({'status':'NOT_ESTIMABLE','reason':reason})
                else:
                    def test():
                        with contextlib.redirect_stdout(io.StringIO()):return grangercausalitytests(x[:,[target,cause]],maxlag=[lag],addconst=True)
                    tested,warn,error=call(test)
                    if tested is None:row.update({'status':'NOT_ESTIMABLE','reason':error})
                    else:
                        stats,models=tested[lag];f,p,dfden,dfnum=stats['ssr_ftest'];restricted,expanded,R=models
                        if expanded.model.rank<2*lag+1:
                            row.update({'status':'NOT_ESTIMABLE','reason':'Rank-deficient unrestricted design'})
                        elif not all(np.isfinite(v) for v in [f,p,dfden,dfnum]) or not 0<=p<=1:
                            row.update({'status':'NOT_ESTIMABLE','reason':'Nonfinite or invalid test statistic'})
                        else:
                            manual=((restricted.ssr-expanded.ssr)/lag)/(expanded.ssr/expanded.df_resid)
                            independent_p=float(f_distribution.sf(manual,lag,expanded.df_resid))
                            assert np.isclose(f,manual,rtol=1e-8,atol=1e-8)
                            assert np.isclose(p,independent_p,rtol=1e-7,atol=1e-12)
                            if fit is not None:assert np.allclose(expanded.resid,fit.resid[:,target],rtol=1e-7,atol=1e-7)
                            checks+=1
                            row.update({'status':'COMPUTED','reason':'','effective_observations':int(expanded.nobs),
                                'F_statistic':float(f),'nominal_p':float(p),'df_numerator':int(dfnum),'df_denominator':int(dfden),
                                'baseline_R_squared':float(restricted.rsquared),'expanded_R_squared':float(expanded.rsquared),
                                'in_sample_delta_R_squared':float(expanded.rsquared-restricted.rsquared),
                                'source_lag_coefficients':'; '.join(str(v) for v in expanded.params[lag:2*lag]),
                                'independent_F_p_and_direction_check':'PASSED','warnings':warn})
                row['interpretation']='Exploratory predictive restriction test; diagnostic and sparse-response limits apply; no semantic or causal propagation claim.'
                results.append(row)
    assert len(results)==len(SPECS)*len(WINDOWS)*len(DIRECTIONS)
    result={'model_id':model,'plan_hash':job['plan_hash'],'split':split,'results':results,'diagnostics':diagnostics,'stationarity':stationarity,'scopes':scopes,'verified_computed_tests':checks}
    nonfinite=[];result=clean_nonfinite(result,found=nonfinite)
    result['nonfinite_fields_replaced_by_blank']=nonfinite
    temp=cache.with_suffix('.tmp');temp.write_text(json.dumps(result,allow_nan=False),encoding='utf-8');os.replace(temp,cache)
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',type=Path,required=True);p.add_argument('--models',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--workers',type=int,default=4);p.add_argument('--cutoff',default='2025-11-30');args=p.parse_args()
    csv.field_size_limit(100000000);out=args.output_dir;out.mkdir(exist_ok=True,parents=True);cache=out/'Per_Project_Cache';cache.mkdir(exist_ok=True)
    models=read(args.models);assert len(models)==148
    timeline=read(args.input);grouped=collections.defaultdict(lambda:collections.defaultdict(collections.Counter));repo={}
    unique=set();allkeys=set();cut=date.fromisoformat(args.cutoff)
    for r in timeline:
        day=datetime.fromtimestamp(float(r['timestamp']),timezone.utc).date();assert day<=cut
        key=(r['model_id'],r['source'],r['repository'].lower(),r['commit_hash']);assert key not in allkeys;allkeys.add(key)
        unique.add(key[1:]);grouped[r['model_id']][r['source']][day]+=1
        if r['source']=='github':repo[r['model_id']]=r['repository']
    plan={'version':VERSION,'input_SHA256':digest(args.input),'models_SHA256':digest(args.models),'selected_models':148,
        'cutoff_inclusive_UTC':args.cutoff,'specifications':SPECS,'windows':WINDOWS,'directions':[r[0] for r in DIRECTIONS],
        'global_planned_tests':3552,'BH_primary_family':'All 148 * 24 planned total-activity tests; undefined tests p=1 inside adjustment only, reported p blank.',
        'BH_secondary_family':'24 tests within each project; not experiment-wide FDR control.',
        'full_history_context':'Unobserved pre-platform intervals remain blank. Paired tests use observed overlap, not zero imputation. Full-common-period window means the entire overlap, not the entire repository lifetime.',
        'shared_weeks':'Complete Friday-Thursday intervals only; initial/final partial weeks omitted.',
        'split':'Start of middle complete shared weekly interval, applied to both resolutions; odd weekly lengths give unequal halves.',
        'transformation':'Raw counts with intercept. Retain zero intervals and initialization bursts; no data-driven lag/window selection.',
        'category_analysis':False,'dependence_limit':'BH needs valid p-values and appropriate dependence conditions. Shared repositories, overlapping windows and repeated tests may be dependent; these conditions are not established here.',
        'interpretation':'Exploratory in-sample linear predictive restriction tests; no synchronization rate, deployment lag, causal propagation, or out-of-sample validation.'}
    plan_hash=hashlib.sha256(json.dumps(plan,sort_keys=True).encode()).hexdigest();plan['plan_hash']=plan_hash
    (out/'Analysis_Plan.json').write_text(json.dumps(plan,indent=2),encoding='utf-8')
    jobs=[];coverage=[]
    for selected in models:
        model=selected['model_id'];counts=grouped[model];both=bool(counts['github'] and counts['hf'])
        start=max(min(counts['github']),min(counts['hf'])) if both else None
        days=[];values=[];weeks=[];weekly=[]
        if start:
            d=start
            while d<=cut:days.append(str(d));values.append([counts['github'][d],counts['hf'][d]]);d+=timedelta(days=1)
            d=start+timedelta(days=(4-start.weekday())%7)
            while d+timedelta(days=6)<=cut:
                weeks.append(str(d));weekly.append([sum(counts[platform][d+timedelta(days=i)] for i in range(7)) for platform in ['github','hf']]);d+=timedelta(days=7)
        split=weeks[len(weeks)//2] if len(weeks)>=2 else ''
        job={'model_id':model,'repository':repo.get(model,''),'both_platforms':both,'daily_dates':days,'daily_counts':values,'weekly_dates':weeks,'weekly_counts':weekly,
            'split':split,'cache':str(cache),'plan_hash':plan_hash};jobs.append(job)
        coverage.append({'model_id':model,'github_repository':repo.get(model,''),'github_full_commits':sum(counts['github'].values()),'hf_full_commits':sum(counts['hf'].values()),
            'shared_start_UTC':str(start) if start else '', 'daily_observations':len(days),'weekly_observations':len(weeks),'split_boundary_UTC':split,
            'coverage_status':'BOTH_PLATFORMS_RECORDED' if both else 'MISSING_PLATFORM_HISTORY'})
    save(out/'Project_Coverage.csv',coverage)
    completed={}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures={pool.submit(worker,job):job['model_id'] for job in jobs}
        for future in as_completed(futures):
            result=future.result();completed[result['model_id']]=result
            print(f'[{len(completed)}/148] {result["model_id"]}: {sum(r["status"]=="COMPUTED" for r in result["results"])}/24 tests computed',flush=True)
    results=sum([completed[r['model_id']]['results'] for r in models],[])
    raw_ps=[r.get('nominal_p',1.) if r['status']=='COMPUTED' else 1. for r in results]
    bh=list(map(float,multipletests(raw_ps,method='fdr_bh')[1]))
    order=sorted(range(len(raw_ps)),key=lambda i:raw_ps[i]);running=1.
    for rank in range(len(raw_ps),0,-1):
        i=order[rank-1];running=min(running,len(raw_ps)*raw_ps[i]/rank);assert np.isclose(running,bh[i],rtol=1e-10,atol=1e-12)
    for r,value in zip(results,bh):
        r['BH_p_all_3552_tests']=value if r['status']=='COMPUTED' else ''
        r['BH_global_below_0_05']=value<.05 if r['status']=='COMPUTED' else ''
    for selected in models:
        subset=[r for r in results if r['model_id']==selected['model_id']]
        adj=multipletests([r.get('nominal_p',1.) if r['status']=='COMPUTED' else 1. for r in subset],method='fdr_bh')[1]
        for r,value in zip(subset,adj):r['BH_p_within_project_24_exploratory']=float(value) if r['status']=='COMPUTED' else ''
    save(out/'All_3552_Planned_Tests.csv',results)
    save(out/'Weekly_Lag1_Full_And_Halves.csv',[r for r in results if r['frequency']=='weekly' and r['lag_order']==1])
    save(out/'Daily_Lag1_Full_And_Halves.csv',[r for r in results if r['frequency']=='daily' and r['lag_order']==1])
    significant=[r for r in results if r['BH_global_below_0_05'] is True]
    save(out/'Below_0_05_Global_BH_Exploratory.csv',significant,list(results[0]))
    diagnostics=sum([completed[r['model_id']]['diagnostics'] for r in models],[]);stationarity=sum([completed[r['model_id']]['stationarity'] for r in models],[])
    save(out/'Model_Diagnostics.csv',diagnostics);save(out/'Stationarity_Diagnostics.csv',stationarity)
    save(out/'Window_Counts.csv',sum([completed[r['model_id']]['scopes'] for r in models],[]))
    summaries=[]
    (out/'Project_Tables').mkdir(exist_ok=True)
    for c in coverage:
        subset=[r for r in results if r['model_id']==c['model_id']];computed=[r for r in subset if r['status']=='COMPUTED']
        save(out/'Project_Tables'/(slug(c['model_id'])+'.csv'),subset)
        summaries.append({**c,'computed_tests':len(computed),'not_estimable_tests':24-len(computed),
            'BH_global_below_0_05_tests':sum(r['BH_global_below_0_05'] is True for r in subset),
            'BH_within_project_below_0_05_tests':sum(r['BH_p_within_project_24_exploratory']!='' and r['BH_p_within_project_24_exploratory']<.05 for r in subset),
            'nominal_below_0_05_tests':sum(r['nominal_p']<.05 for r in computed),
            'table_csv':'Project_Tables/'+slug(c['model_id'])+'.csv'})
    save(out/'Project_Summary_148.csv',summaries)
    # Replicate all 24 earlier BiRefNet nominal p-values on the reconciled input.
    reference=ROOT/'outputs/RQ3_BiRefNet_Granger_Full_And_Halves/Granger_Results_All_24_Tests.csv'
    matched=0
    if reference.exists():
        for old in read(reference):
            new=next(r for r in results if r['model_id'].lower()=='zhengpeng7/birefnet' and r['frequency']==old['frequency'] and r['window']==('Full common period' if old['window']=='Full' else old['window']) and r['lag_order']==int(old['lag_order']) and r['direction']==old['direction'])
            assert new['status']=='COMPUTED' and np.isclose(new['nominal_p'],float(old['nominal_p']),rtol=1e-7,atol=1e-10);matched+=1
    proof={'planned_tests':len(results),'computed_tests':sum(r['status']=='COMPUTED' for r in results),'not_estimable_tests':sum(r['status']!='COMPUTED' for r in results),
        'global_BH_below_0_05_tests':len(significant),'models_with_global_BH_below_0_05_tests':len({r['model_id'] for r in significant}),
        'manual_F_p_and_direction_checks':sum(v['verified_computed_tests'] for v in completed.values()),
        'manual_BH_verification':True,'BiRefNet_previous_24_nominal_results_replicated':matched,
        'models':148,'model_linked_rows':len(timeline),'unique_repository_commits':len(unique),'input_SHA256_unchanged':digest(args.input)==plan['input_SHA256'],
        'source_incomplete_histories_not_recollected':True,'category_labels_not_used':True}
    assert proof['planned_tests']==3552 and proof['computed_tests']==proof['manual_F_p_and_direction_checks']
    (out/'Run_Verification.json').write_text(json.dumps(proof,indent=2),encoding='utf-8')
    print(json.dumps(proof,indent=2),flush=True)

if __name__=='__main__':main()
