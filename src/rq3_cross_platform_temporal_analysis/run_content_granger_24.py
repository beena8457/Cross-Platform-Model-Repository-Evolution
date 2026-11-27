import os,sys,csv,json,re,hashlib
from pathlib import Path
from datetime import date,timedelta
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'outputs'));sys.path.insert(0,str(ROOT/'work/python_packages'))
import run_all_projects_total_granger as base
import numpy as np
from statsmodels.stats.multitest import multipletests
base.SPECS=[('weekly',1,'Post-hoc content-informed one-week lag')]
base.WINDOWS=['Full common period']
OUT=ROOT/'results/rq3_cross_platform_temporal_analysis/recomputed/granger_content_pairs'
OUT.mkdir(parents=True,exist_ok=True)
(ROOT/'cache/rq3_content').mkdir(parents=True,exist_ok=True)
def read(p):return list(csv.DictReader(Path(p).open(encoding='utf-8-sig')))
def slug(m):return re.sub(r'[^a-zA-Z0-9_.-]','_',m)[:95]+'_'+hashlib.sha256(m.encode()).hexdigest()[:8]
specs=[('T1','coqui/XTTS-v2','Model architecture','Configuration','GitHub -> Hugging Face'),('T2','coqui/XTTS-v2','Configuration','Weights and checkpoints','Hugging Face -> GitHub'),('R1','stabilityai/sd-turbo','Inference and deployment','Weights and checkpoints','GitHub -> Hugging Face'),('D1','hexgrad/Kokoro-82M','Documentation and model cards','Documentation and model cards','Hugging Face -> GitHub'),('C1','lpiccinelli/unidepth-v2-vitl14','Configuration','Configuration','Hugging Face -> GitHub'),('C2','nvidia/bigvgan_v2_22khz_80band_256x','Model architecture','Model architecture','Hugging Face -> GitHub')]
plan={'design':'Post-hoc content-informed category pairs; selected using inspected content, not confirmatory or independently preregistered','specifications':[dict(case_id=a,model_id=b,github_category=c,hf_category=d,content_author_time_order=e) for a,b,c,d,e in specs],'periods':['Full shared period','Previously selected 26 weeks'],'lag_weeks':1,'directions_per_pair':2,'planned_tests':24,'multiple_testing':'BH and BY across all 24 planned tests, nonestimable tests retain p=1 for adjustment; adjusted values blank for nonestimable rows','activity_screen':'At least 26 observations and at least 8 active weeks on each side','diagnostic_screen':'Both series ADF p<.05 and KPSS p>=.05; stable VAR(1); adjusted residual whiteness at 8 lags p>=.05','limits':'Category-count correspondence is not a test of whether an individual commit caused another. Selected windows and semantic cases are data-dependent. No lag/window search.'}
(OUT/'Content_Informed_Analysis_Plan.json').write_text(json.dumps(plan,indent=2),encoding='utf-8')
windows={r['model_id']:r for r in read(ROOT/'data/rq3_cross_platform_temporal_analysis/weekly_core_inputs/Selected_Window_Dates_148.csv')}
cases={r['case_id']:r for r in read(ROOT/'data/rq3_cross_platform_temporal_analysis/weekly_core_inputs/Content_Linked_Cases.csv')}
results=[];station=[];diagnostics=[]
for ident,model,ghcat,hfcat,order in specs:
 p=ROOT/'data/rq3_cross_platform_temporal_analysis/weekly_core_inputs'/f'{slug(model)}_shared_weekly.csv'
 allrows=read(p);w=windows[model]
 for period in plan['periods']:
  rows=allrows if period=='Full shared period' else [r for r in allrows if w['selected_start_UTC'] and r['period_start_UTC']>=w['selected_start_UTC'] and r['period_end_UTC']<=w['selected_end_UTC']]
  dates=[r['period_start_UTC'] for r in rows]
  counts=[[int(r['github__'+ghcat]),int(r['hf__'+hfcat])] for r in rows]
  job={'model_id':model,'repository':getattr(w,'repository',''),'cache':str(ROOT/'cache/rq3_content'), 'plan_hash':hashlib.sha256((json.dumps(plan,sort_keys=True)+ident+period+base.digest(p)).encode()).hexdigest(),'daily_dates':[],'daily_counts':[],'weekly_dates':dates,'weekly_counts':counts,'split':'','both_platforms':True}
  res=base.worker(job)
  for r in res['results']:
   if r['frequency']!='weekly':continue
   r.update(case_id=ident,period=period,github_category=ghcat,hf_category=hfcat,content_author_time_order=order,model_id=model,github_repository=w['github_repository'])
   r['same_direction_as_content_order']=r['direction']==order
   r['activity_screen_passed']=r['observations']>=26 and min(r['github_active_intervals'],r['hf_active_intervals'])>=8
   r['diagnostic_screen_passed']=r['stationarity_screen_passed'] and r['VAR_stable'] is True and r['residual_whiteness_p']!='' and r['residual_whiteness_p']>=.05
   c=cases[ident]
   r['both_evidence_commits_inside_period']=bool(rows and r['start_UTC']<=c['earlier_UTC'][:10]<=r['end_UTC'] and r['start_UTC']<=c['later_UTC'][:10]<=r['end_UTC'])
   results.append(r)
  station.extend(dict(r,case_id=ident,period=period,github_category=ghcat,hf_category=hfcat) for r in res['stationarity'] if r['frequency']=='weekly')
  diagnostics.extend(dict(r,case_id=ident,period=period) for r in res['diagnostics'])
assert len(results)==24
for meth,name in [('fdr_bh','BH_q_content_family_24'),('fdr_by','BY_q_content_family_24')]:
 q=multipletests([r.get('nominal_p',1) for r in results],method=meth)[1]
 for r,value in zip(results,q):r[name]=float(value) if r['status']=='COMPUTED' else ''
for r in results:r['supported_exploratory_signal']=bool(r['status']=='COMPUTED' and r['BH_q_content_family_24']<.05 and r['activity_screen_passed'] and r['diagnostic_screen_passed'])
base.save(OUT/'Content_Informed_Tests_24.csv',results)
base.save(OUT/'Content_Informed_Stationarity.csv',station)
base.save(OUT/'Content_Informed_VAR_Diagnostics.csv',diagnostics)
for r in results:
 if r['same_direction_as_content_order']:
  print(r['case_id'],r['period'],r['status'],'F',r.get('F_statistic'),'p',r.get('nominal_p'),'q',r['BH_q_content_family_24'],'active',r['github_active_intervals'],r['hf_active_intervals'],'screen',r['diagnostic_screen_passed'],'in period',r['both_evidence_commits_inside_period'])
print('All BH significant',sum(r['status']=='COMPUTED' and r['BH_q_content_family_24']<.05 for r in results),'supported',sum(r['supported_exploratory_signal'] for r in results))
