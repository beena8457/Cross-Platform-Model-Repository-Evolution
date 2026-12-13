from pathlib import Path
import os
os.environ.setdefault('MPLCONFIGDIR',str(Path(__file__).resolve().parents[2]/'results/rq3_cross_platform_analysis/.matplotlib'))
from collections import Counter,defaultdict
import csv,json,html,textwrap,math,shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor,white
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,LongTable,TableStyle,PageBreak
from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
from reportlab.lib.pagesizes import A4,landscape
from run_macro_granger import GROUPS,PERIODS,read,save

BASE=Path(__file__).resolve().parents[2];ROOT=BASE.parents[1]
OUT=BASE/'results/rq3_cross_platform_analysis';FIG=OUT/'figures';TABLE=OUT/'paper_tables';PAPER=OUT/'paper_text'

def plot_frequencies(frequencies):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42})
    names=list(GROUPS);ticks=['\n'.join(textwrap.wrap(g,21)) for g in names]
    x_ticks=['\n'.join(textwrap.wrap(g,17)) for g in names]
    fig,axes=plt.subplots(2,2,figsize=(14,11),layout='constrained')
    for pi,period in enumerate(PERIODS):
        for di,(source,target) in enumerate([('GH','HF'),('HF','GH')]):
            ax=axes[pi,di];matrix=np.zeros((4,4));den=np.zeros((4,4),dtype=int)
            for r in frequencies:
                if r['analysis']=='Macro categories' and r['period']==period and r['source_platform']==source:
                    a=names.index(r['source_category']);b=names.index(r['target_category']);matrix[a,b]=int(r['significant_tests']);den[a,b]=int(r['estimable_tests'])
            im=ax.imshow(matrix,cmap='Blues',vmin=0,vmax=16)
            for i in range(4):
                for j in range(4):ax.text(j,i,f'{int(matrix[i,j])} / {den[i,j]}',ha='center',va='center',color='white' if matrix[i,j]>9 else '#26394C',fontsize=10)
            ax.set_xticks(range(4),x_ticks,fontsize=8);ax.set_yticks(range(4),ticks,fontsize=8)
            ax.set_xlabel(f'Target: {target}',fontweight='bold');ax.set_ylabel(f'Source: {source}',fontweight='bold')
            ax.set_title(('Full shared history' if pi==0 else 'Selected six-month window')+f': {source} → {target}',fontsize=11,pad=13)
    fig.colorbar(im,ax=axes.ravel().tolist(),shrink=.65,label='BH-significant tests (cell text: significant / estimable)')
    fig.savefig(FIG/'RQ3_Macro_Category_Frequencies.pdf',bbox_inches='tight');plt.close(fig)

def plot_cases():
    counts=read(OUT/'Weekly_Macro_Counts.csv')
    for model,filename,gh,hf in [('hexgrad/Kokoro-82M','Kokoro_Macro_Activity.pdf','Documentation and governance','Documentation and governance'),
                                 ('coqui/XTTS-v2','XTTS_Macro_Activity.pdf','Model implementation code','Model artifacts and settings')]:
        fig,axes=plt.subplots(2,1,figsize=(11,6),layout='constrained')
        for ax,period in zip(axes,PERIODS):
            for platform,category,color in [('GH',gh,'#7250B8'),('HF',hf,'#008676')]:
                selected=[r for r in counts if r['model_id']==model and r['period']==period and r['platform']==platform and r['category']==category]
                selected.sort(key=lambda r:r['week_start_UTC'])
                ax.plot([__import__('datetime').datetime.fromisoformat(r['week_start_UTC']) for r in selected],[int(r['commits']) for r in selected],marker='o',ms=2,lw=1.1,color=color,label=platform+': '+category)
            ax.set_title(period,loc='left',fontsize=11);ax.set_ylabel('Commits / week');ax.grid(axis='y',alpha=.2)
            ax.legend(loc='upper right',fontsize=8,frameon=False);ax.spines[['top','right']].set_visible(False)
        axes[-1].set_xlabel('Week start (UTC; Friday–Thursday intervals)')
        fig.savefig(FIG/filename,bbox_inches='tight');plt.close(fig)

def plot_five_project_support():

    import re
    counts=read(OUT/'Weekly_Macro_Counts.csv')
    cases=read(BASE/'results/rq3_cross_platform_analysis/Five_Project_Illustrative_Tests.csv')
    selected={r['model_id']:r for r in cases}
    folder=FIG/'Five_Illustrative_Projects';folder.mkdir(exist_ok=True)
    for model,case in selected.items():
        fig,axes=plt.subplots(2,1,figsize=(11,6),layout='constrained')
        for ax,period in zip(axes,PERIODS):
            for platform,category,color in [('GH',case['GH_category'],'#7250B8'),('HF',case['HF_category'],'#008676')]:
                rr=sorted([r for r in counts if r['model_id']==model and r['period']==period and r['platform']==platform and r['category']==category],key=lambda r:r['week_start_UTC'])
                ax.plot([__import__('datetime').datetime.fromisoformat(r['week_start_UTC']) for r in rr],[int(r['commits']) for r in rr],marker='o',ms=2,lw=1.1,color=color,label=platform+': '+category)
            ax.set_title(period,loc='left',fontsize=11);ax.set_ylabel('Commits / week');ax.grid(axis='y',alpha=.2)
            ax.legend(loc='upper right',fontsize=8,frameon=False);ax.spines[['top','right']].set_visible(False)
        axes[-1].set_xlabel('Week start (UTC; Friday-Thursday intervals)')
        fig.savefig(folder/(re.sub(r'[^A-Za-z0-9._-]+','_',model)+'.pdf'),bbox_inches='tight');plt.close(fig)

if __name__ == '__main__':
    FIG.mkdir(parents=True,exist_ok=True)
    plot_cases()
    plot_frequencies(read(OUT/'Category_Combination_Frequencies.csv'))
    plot_five_project_support()
    print(' macro-activity plots and frequency heatmap.')
