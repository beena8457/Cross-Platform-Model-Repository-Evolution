import csv
import json
import os
from pathlib import Path

PACKAGE=Path(__file__).resolve().parents[2]
HERE=PACKAGE/'data/rq3_cross_platform_analysis/examples/weekly_content'
OUT=PACKAGE/'results/rq3_cross_platform_analysis/figures'
OUT.mkdir(exist_ok=True)
os.environ['MPLCONFIGDIR']=str(OUT/'.matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from PIL import Image
from pypdf import PdfReader

ROOT=PACKAGE
ASSETS=ROOT/'data/rq3_cross_platform_analysis/brand_assets'
plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'svg.fonttype':'none','font.size':9})


def main():
    cases={r['model_id']:r for r in json.loads((HERE/'Verified_Content_Cases.json').read_text(encoding='utf-8'))}
    with (HERE/'Five_Adjacent_Week_Examples.csv').open(encoding='utf-8-sig',newline='') as f:
        counts={r['model_id']:r for r in csv.DictReader(f)}
    panels=[
        dict(model='coqui/XTTS-v2',label='(a)',y=46,
             source_week='3-9 Nov 2023',target_week='10-16 Nov 2023',
             source_category='Mod-Art.',target_category='Mod-Impl.',
             source_date='7 Nov',target_date='16 Nov',
             source_file='config.json',target_file='xtts.py: inference defaults',
             source_lines=['temperature: 0.65 → 0.75','repetition_penalty: 2.0 → 10.0'],
             target_lines=['temperature: 0.65 → 0.75','repetition_penalty: 2.0 → 10.0']),
        dict(model='hexgrad/Kokoro-82M',label='(b)',y=6,
             source_week='24-30 Jan 2025',target_week='31 Jan-6 Feb 2025',
             source_category='Doc-Gov',target_category='Doc-Gov',
             source_date='29 Jan',target_date='1 Feb',
             source_file='README: pip installation',target_file='README: Conda environment',
             source_lines=['kokoro ≥ 0.2.3 → ≥ 0.3.1','soundfile'],
             target_lines=['kokoro ≥ 0.3.1','soundfile']),
    ]
    fig,ax=plt.subplots(figsize=(7.5,5.8))
    fig.subplots_adjust(left=.012,right=.988,bottom=.008,top=.99)
    ax.set(xlim=(0,100),ylim=(0,84));ax.axis('off')
    ink='#1E2C38';gray='#526371';logos={
        'HF':Image.open(ASSETS/'hf-logo.png').convert('RGBA'),
        'GitHub':Image.open(ASSETS/'github-mark.png').convert('RGBA')}
    for p in panels:
        y=p['y'];case=cases[p['model']];number=counts[p['model']]
        assert number['source_week_start']==case['source_week'] and number['target_week_start']==case['target_week']
        assert all(case['checks'].values())
        ax.text(1,y+35,p['label']+' '+p['model'],fontweight='bold',fontsize=11,color=ink)
        for x,platform,role,color,fill in [(1,'HF','source','#A17717','#FFF8E5'),(59,'GitHub','target','#276C91','#EEF6FB')]:
            center=x+20
            week=p[role+'_week'];cat=p[role+'_category']
            count=number['source_count_t_minus_1'] if role=='source' else number['target_count_t']
            week_math=r'$t-1$' if role=='source' else r'$t$'
            ax.text(center,y+30.7,week+'  |  '+week_math,ha='center',fontsize=9,color=ink)
            ax.text(center,y+27.4,count+' '+cat+' commits',ha='center',fontsize=8.2,color=gray)
            ax.add_patch(FancyBboxPatch((x,y),40,24.8,boxstyle='round,pad=.15,rounding_size=1.1',facecolor=fill,edgecolor=color,linewidth=1.1))
            im=logos[platform];iw,ih=im.size;scale=4/max(iw,ih)
            cx,cy=x+4,y+21.1
            ax.imshow(im,extent=(cx-iw*scale/2,cx+iw*scale/2,cy-ih*scale/2,cy+ih*scale/2),aspect='auto',zorder=5)
            ax.text(x+7.4,y+21.1,platform,va='center',fontweight='bold',fontsize=10,color=ink)
            ax.text(x+37.6,y+21.1,p[role+'_date'],ha='right',va='center',fontsize=8.4,color=gray)
            ax.plot([x+2,x+38],[y+17.6,y+17.6],color=color,lw=.5,alpha=.55)
            ax.text(center,y+14.6,p[role+'_file'],ha='center',fontsize=8.4,color=ink,fontweight='bold')
            for j,line in enumerate(p[role+'_lines']):
                ax.text(center,y+10.2-j*4.0,line,ha='center',fontsize=8.2,color=ink)
            ax.text(center,y+2.0,case[role+'_commit'][:12],ha='center',fontsize=7.8,color=gray,fontfamily='DejaVu Sans Mono')
        ax.add_patch(FancyArrowPatch((43,y+12),(57,y+12),arrowstyle='-|>',mutation_scale=13,lw=1.35,color='#465867',linestyle=(0,(3,2))))
        ax.text(50,y+17.3,'Adjacent',ha='center',fontsize=8.0,color=gray)
        ax.text(50,y+14.5,'weekly bins',ha='center',fontsize=8.0,color=gray)
    for ext in ['pdf','svg','png']:
        fig.savefig(OUT/('Figure_5_Weekly_Content_Examples.'+ext),dpi=300,facecolor='white')
    plt.close(fig)
    reader=PdfReader(OUT/'Figure_5_Weekly_Content_Examples.pdf')
    assert len(reader.pages)==1
    text=reader.pages[0].extract_text()
    for token in ['coqui/XTTS-v2','hexgrad/Kokoro-82M','865bf5bf3b75','675f98355077','e2b4e502a4d6','87766f8d580f','repetition_penalty']:
        assert token in text,token
    (OUT/'Figure_5_Insert.tex').write_text(r'''\begin{figure}[t]
\centering
\includegraphics[width=\linewidth]{Images/Figure_5_Weekly_Content_Examples.pdf}
\caption{Inspected changes in consecutive Friday--Thursday weekly
bins for (a) \textsc{coqui/XTTS-v2} and
(b) \textsc{hexgrad/Kokoro-82M}.
XTTS-v2 shows matching generation-parameter changes from HF
configuration to GitHub inference defaults. Kokoro shows related
installation guidance with the same package requirement.
Counts refer to all commits in the indicated category and week;
each card describes one inspected commit.
Dashed arrows indicate the temporal ordering of the weekly bins,
not established causal propagation or proof that the commit pairs
explain the Granger results.}
\label{fig:rq3-weekly-content-examples}
\end{figure}
''',encoding='utf-8')
    print(OUT/'Figure_5_Weekly_Content_Examples.pdf')


if __name__=='__main__':main()
