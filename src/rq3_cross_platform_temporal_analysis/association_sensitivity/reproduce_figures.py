from pathlib import Path
import sys,os,json
import argparse
parser=argparse.ArgumentParser();parser.add_argument('--results-dir',type=Path,required=True);args=parser.parse_args()
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as colors
import numpy as np,pandas as pd
OUT=args.results_dir;P=OUT/'figures';P.mkdir(exist_ok=True)
g=pd.read_csv(OUT/'threshold_sensitivity_grid.csv');r=pd.read_csv(OUT/'baseline_rules.csv');allr=pd.read_csv(OUT/'all_candidate_rules_support_at_least_001.csv')
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':160,'savefig.dpi':300,'svg.fonttype':'none','pdf.fonttype':42})
blue='#2166ac';orange='#b35806'
def save(fig,name):
 for ext in ['png','svg','pdf']:fig.savefig(P/(name+'.'+ext),bbox_inches='tight')
 plt.close(fig)
fig,axs=plt.subplots(1,3,figsize=(12.8,4.3))
for ax,var,label,baseline in zip(axs,['min_support','min_confidence','min_lift'],['Minimum support','Minimum confidence','Minimum lift'],[.08,.8,1.5]):
 sub=g.copy()
 for other,value in [('min_support',.08),('min_confidence',.8),('min_lift',1.5)]:
  if other!=var:sub=sub[np.isclose(sub[other],value)]
 sub=sub.sort_values(var);ax.plot(sub[var],sub.rule_count,'o-',color=blue,lw=1.8);ax.axvline(baseline,color=orange,ls='--',lw=1.2)
 for x,y in zip(sub[var],sub.rule_count):ax.annotate(str(int(y)),(x,y),xytext=(0,7),textcoords='offset points',ha='center',fontsize=9)
 ax.set_xlabel(label);ax.set_ylabel('Retained cross-platform rules');ax.set_ylim(-max(1,sub.rule_count.max()*.03),max(5,sub.rule_count.max()*1.17));ax.grid(axis='y',alpha=.2)
fig.suptitle('RQ3 threshold sensitivity: vary one threshold at a time',fontsize=14,y=1.02)
fig.text(.5,-.03,'Other thresholds fixed at support 0.08, confidence 0.80, lift 1.50. Dashed lines mark the original settings.\n1,030 eligible overlapping 24h windows; original mixed-platform rule definition. Rule counts do not measure propagation.',ha='center',fontsize=9)
fig.tight_layout();save(fig,'01_threshold_sensitivity')
fig,axs=plt.subplots(1,3,figsize=(14.2,4.8));mats=[]
for s in [.04,.08,.10]:mats.append(g[np.isclose(g.min_support,s)].pivot(index='min_confidence',columns='min_lift',values='rule_count').sort_index(ascending=False))
mx=max(m.values.max() for m in mats)
for ax,s,m in zip(axs,[.04,.08,.10],mats):
 im=ax.imshow(m.values,cmap='Blues',vmin=0,vmax=mx,aspect='auto')
 ax.set_xticks(range(len(m.columns)),[f'{x:g}' for x in m.columns]);ax.set_yticks(range(len(m.index)),[f'{x:.2f}' for x in m.index]);ax.set_xlabel('Minimum lift');ax.set_ylabel('Minimum confidence');ax.set_title(f'Minimum support = {s:.2f}')
 for i in range(m.shape[0]):
  for j in range(m.shape[1]):ax.text(j,i,str(m.iloc[i,j]),ha='center',va='center',color='white' if m.iloc[i,j]>mx*.55 else 'black',fontsize=9)
fig.suptitle('Rules retained across combined threshold settings',fontsize=14);fig.subplots_adjust(wspace=.32,bottom=.20,top=.84,right=.92)
cax=fig.add_axes([.94,.25,.012,.55]);fig.colorbar(im,cax=cax,label='Rule count')
fig.text(.5,.035,'Same transaction population and rule definition in every cell. All 336 settings are supplied in the data table.\nThese are exploratory sensitivity results, not a procedure for choosing thresholds to obtain a preferred finding.',ha='center',fontsize=9);save(fig,'02_threshold_heatmaps')
fig,ax=plt.subplots(figsize=(8.5,5.5));sub=allr[allr.support.ge(.04)&allr.confidence.ge(.5)]
sc=ax.scatter(sub.support,sub.confidence,c=sub.lift,cmap='viridis',s=26,alpha=.6,vmin=sub.lift.min(),vmax=sub.lift.max())
ax.scatter(r.support,r.confidence,facecolors='none',edgecolors=orange,s=145,lw=1.6,label='Four baseline rules')
ax.axvline(.08,color='grey',ls='--',lw=1);ax.axhline(.8,color='grey',ls='--',lw=1);ax.set_xlabel('Support: fraction of eligible windows');ax.set_ylabel('Confidence: P(consequent | antecedent)');ax.set_title('Candidate rule metrics');fig.colorbar(sc,ax=ax,label='Lift');ax.legend(loc='lower right');ax.grid(alpha=.15)
fig.text(.5,.01,'Display includes rules with support ≥ 0.04 and confidence ≥ 0.50; lift is not filtered.\nOverlapping windows and shared GitHub histories are not independent observations.',ha='center',fontsize=9);fig.tight_layout(rect=[0,.08,1,1]);save(fig,'03_rule_metrics')
cases=pd.read_csv(OUT/'inspected_commit_pairs.csv');show=cases[cases.case_id.isin(['E01','E02','E03','E04','E05','E06'])].copy().sort_values('gap_author_hours')
fig,ax=plt.subplots(figsize=(10,5));labels=[]
for y,row in enumerate(show.itertuples()):
 color=blue if row.direction=='github -> hf' else orange;ax.barh(y,row.gap_author_hours,color=color,height=.6);ax.text(row.gap_author_hours+.16,y,f'{row.gap_author_hours:.2f} h',va='center',fontsize=10);labels.append(row.case_id+' '+row.model_id+'\n'+row.direction.replace('github','GH').replace('hf','HF'))
ax.set_yticks(range(len(show)),labels,fontsize=9);ax.set_xlim(0,max(show.gap_author_hours)*1.18);ax.set_xlabel('Elapsed hours between selected commit author timestamps');ax.set_title('Inspected corresponding changes: illustrative cases');ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True)
fig.text(.5,.01,'Purposively selected examples; evidence strengths differ. Gaps are not a population estimate of propagation delay.\nSelected changes occur in baseline-supporting windows; this does not validate every item of each complete rule.',ha='center',fontsize=9);fig.tight_layout(rect=[0,.08,1,1]);save(fig,'04_inspected_change_gaps')
print('Saved four figures in PNG, SVG and PDF.')
