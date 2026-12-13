"""Build paper-facing tables and PDF charts from the frozen revision results."""
from pathlib import Path
from collections import Counter
import csv,json,html,os,math
import numpy as np
os.environ.setdefault('MPLCONFIGDIR',str(Path(__file__).resolve().parents[1]/'results/.matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,LongTable,TableStyle
from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
from reportlab.lib.pagesizes import A4,landscape
from reportlab.lib import colors

ROOT=Path(__file__).resolve().parents[1]
Q0='rq0_dataset_construction';Q1='rq1_file_inventory';Q2='rq2_commit_change_analysis';Q3='rq3_cross_platform_analysis'
MACROS={'Mod_Impl':'Model implementation code','Mod_Art':'Model artifacts and settings',
        'Devel':'Development infrastructure and repository maintenance','Doc_Gov':'Documentation and governance'}
ABBREV=dict(zip(MACROS.values(),['Mod-Impl','Mod-Art.','Devel.','Doc-Gov']))

def read(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def save(p,rows):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def esc(x):
    return str(x).replace('\\',r'\textbackslash{}').replace('_',r'\_').replace('&',r'\&').replace('%',r'\%').replace('#',r'\#')

def table(folder,name,title,headers,rows,note='',latex_rows=None):
    folder.mkdir(parents=True,exist_ok=True)
    styles=getSampleStyleSheet()
    styles.add(ParagraphStyle(name='SmallCell',fontName='Helvetica',fontSize=7.5,leading=10))
    def p(x):return Paragraph(html.escape(str(x)),styles['SmallCell'])
    width=landscape(A4)[0]-52
    weights=[2.7]+[1]*(len(headers)-1);widths=[width*w/sum(weights) for w in weights]
    tab=LongTable([[p(x) for x in headers]]+[[p(x) for x in r] for r in rows],colWidths=widths,repeatRows=1)
    tab.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#E9EEF4')),('VALIGN',(0,0),(-1,-1),'TOP'),('LINEBELOW',(0,0),(-1,0),.6,colors.HexColor('#63758A')),('BOTTOMPADDING',(0,0),(-1,-1),5)]))
    SimpleDocTemplate(str(folder/(name+'.pdf')),pagesize=landscape(A4),leftMargin=26,rightMargin=26,topMargin=24,bottomMargin=24).build([
        Paragraph(title,styles['Heading2']),Paragraph(html.escape(note),styles['BodyText']),Spacer(1,10),tab])
    spec=('Xlrrrr' if name=='Category_Combination_Frequencies' else
          r'>{\raggedright\arraybackslash}p{0.26\linewidth}Xllrrr' if name=='Illustrative_Project_Granger_Results'
          else 'X'+'r'*(len(headers)-1))
    lines=[r'\begin{table}[t]',r'\centering',r'\caption{'+esc(title)+'}',r'\scriptsize',r'\begin{tabularx}{\linewidth}{'+spec+'}',r'\toprule',
           ' & '.join(esc(h) for h in headers)+r' \\',r'\midrule']
    lines.extend((' & '.join(esc(x) for x in r)+r' \\') for r in rows) if latex_rows is None else lines.extend(latex_rows)
    lines.extend([r'\bottomrule',r'\end{tabularx}',r'\par\smallskip\footnotesize '+esc(note),r'\end{table}'])
    (folder/(name+'.tex')).write_text('\n'.join(lines)+'\n',encoding='utf-8')

def macro_outputs():
    out=ROOT/'results'/Q3
    labels=read(ROOT/'data'/Q3/'classification/all_commits_macro_labels.csv')
    denominators=Counter(r['platform'] for r in labels)
    distribution=[]
    for code,full in MACROS.items():
        gh=sum(int(r['final_'+code]) for r in labels if r['platform']=='github')
        hf=sum(int(r['final_'+code]) for r in labels if r['platform']=='hf')
        distribution.append(dict(category=full,GH_commits=gh,GH_percent=100*gh/denominators['github'],HF_commits=hf,HF_percent=100*hf/denominators['hf']))
    save(out/'Overall_Macro_Category_Distribution.csv',distribution)
    table(out/'tables','Commit_Classification_Overall','Overall macro-category distribution',
          ['Macro category','GH commits','GH %','HF commits','HF %'],
          [[r['category'],r['GH_commits'],f"{r['GH_percent']:.1f}",r['HF_commits'],f"{r['HF_percent']:.1f}"] for r in distribution],
          'Human-reference and automated-origin records combined. Denominators: 50,865 GH and 2,927 HF commits. A commit counts once per assigned macro category; percentages overlap.')
    agreement=read(out/'classification/macro_category_agreement.csv')
    sums={r['sample']:r for r in read(out/'classification/macro_agreement_summary.csv')}
    values={(r['sample'],r['category']):r for r in agreement}
    ar=[[name,f"{float(values['BiRefNet_441',name]['binary_kappa']):.3f}",f"{float(values['Cross_Project_400',name]['binary_kappa']):.3f}"] for name in MACROS.values()]
    for title,key,fmt in [('Mean binary kappa','mean_binary_kappa','.3f'),('Reference-support-weighted mean kappa','human_support_weighted_mean_kappa','.3f'),('Exact label-set agreement','exact_macro_agreement','.1%')]:
        ar.append([title,*[format(float(sums[sample][key]),fmt) for sample in ['BiRefNet_441','Cross_Project_400']]])
    ar.append(['Exact matches','290/441','295/400'])
    table(out/'tables','Macro_Label_Agreement','Macro-category label agreement',['Measure','BiRefNet (441)','Human-labeled set (400)'],ar,
          'BiRefNet is the development-project comparison. The 400-commit comparison set was human analyzed and labeled. Weighted mean uses human-label positive supports; Unclear is included in exact matching but excluded from the four-category averages.')
    overview=read(out/'Analysis_Overview.csv')
    order=[next(r for r in overview if r['analysis']==a and r['period']==p) for a in ['Total commits','Macro categories'] for p in ['Full shared history','Selected six-month window']]
    measures=[('Planned tests','planned_tests'),('Estimable tests','estimable_tests'),('Models with estimable tests','models_with_estimable_tests'),('BH-significant tests','BH_significant_tests'),('Significant GH to HF','significant_GH_to_HF'),('Significant HF to GH','significant_HF_to_GH'),('Models with significant tests','models_with_significant_tests'),('Models with both directions','models_with_both_directions')]
    table(out/'tables','Granger_Overview','Coverage and results of weekly one-lag Granger tests',
          ['Measure','Total/full','Total/six months','Macro/full','Macro/six months'],[[label]+[r[key] for r in order] for label,key in measures],
          '148 model-repository associations. Four separate BH families: 296 total and 4,736 macro tests per period. Unavailable tests enter correction with p=1 only. None of the significant tests passes all activity and diagnostic screens.')
    frequencies=[r for r in read(out/'Category_Combination_Frequencies.csv') if r['analysis']=='Macro categories']
    periods=['Full shared history','Selected six-month window']
    columns=[(p,s) for p in periods for s in ['GH','HF']]
    lookup={(r['period'],r['source_platform'],r['source_category'],r['target_category']):r for r in frequencies}
    ranked={}
    for period,source in columns:
        subset=[r for r in frequencies if r['period']==period and r['source_platform']==source]
        ranked[period,source]={ (r['source_category'],r['target_category']) for r in sorted(subset,key=lambda r:float(r['significant_fraction_of_estimable'] or -1),reverse=True)[:3]}
    cell_rows=[];flat=[];latex=[]
    for gh in MACROS.values():
        for hf in MACROS.values():
            cells=[];lcells=[]
            for period,source in columns:
                sc,tc=(gh,hf) if source=='GH' else (hf,gh)
                r=lookup[period,source,sc,tc];n=int(r['significant_tests']);d=int(r['estimable_tests']);pct=100*n/d if d else None
                text=f'{n}/{d} ({pct:.1f}%)' if d else 'unavailable'
                bold=(sc,tc) in ranked[period,source]
                cells.append(text);lcells.append((r'\textbf{'+esc(text)+'}') if bold else esc(text))
                flat.append(dict(GH_category=gh,HF_category=hf,period=period,direction=source+' to '+('HF' if source=='GH' else 'GH'),significant=n,estimable=d,percentage=pct,top_three_in_column=bold))
            cell_rows.append([ABBREV[gh],ABBREV[hf],*cells])
            latex.append(' & '.join([esc(ABBREV[gh]),esc(ABBREV[hf]),*lcells])+r' \\')
    save(out/'Category_Combination_Percentages.csv',flat)
    table(out/'tables','Category_Combination_Frequencies','Frequency of adjusted-significant macro-category tests',
          ['GH category','HF category','Full/GH to HF','Full/HF to GH','Six months/GH to HF','Six months/HF to GH'],cell_rows,
          'Cells: significant/estimable tests (percentage). Bold LaTeX entries identify the top three unrounded proportions within each column. HF is the source in reverse-direction columns. These are test frequencies, not propagation rates.',latex)
    all_tests=read(out/'All_10064_Tests.csv')
    lookup_tests={(r['model_id'],r['period'],r['analysis'],r['source_category'],r['target_category'],r['direction']):r for r in all_tests}
    cases=read(ROOT/'data'/Q3/'examples/Four_Project_Main_Tests.csv')
    current=[]
    for c in cases:
        r=lookup_tests[c['model_id'],c['period'],c['analysis'],c['source_category'],c['target_category'],c['direction']]
        assert math.isclose(float(c['BH_q']),float(r['BH_q']),rel_tol=1e-10)
        current.append(r)
    save(out/'Four_Project_Main_Tests.csv',current)
    temporal=read(out/'temporal_gaps/Temporal_Gap_Descriptive_Statistics.csv')
    table(out/'tables','Temporal_Gap_Distribution','Distribution of temporal gaps between platforms (days)',
          ['Direction','Models','Min','Q1','Median','Q3','Max'],
          [[r['direction'],r['models'],*[f'{float(r[k]):.2f}' for k in ['min','q1','median','q3','max']]] for r in temporal],
          'Event-level summaries of saved cross-platform transitions. Temporal gaps do not establish corresponding content or propagation.')
    table(out/'tables','Illustrative_Project_Granger_Results','Illustrative one-week-lag Granger results for four projects',
          ['Model','Source / target','Direction','Period','F','Raw p','BH q'],
          [[r['model_id'],('Total / Total' if r['analysis']=='Total commits' else ABBREV[r['source_category']]+' / '+ABBREV[r['target_category']]),r['direction'],('Full' if r['period'].startswith('Full') else 'Six months'),f"{float(r['F']):.2f}",f"{float(r['raw_p']):.3g}",f"{float(r['BH_q']):.3g}"] for r in current],
          'One specified directional comparison per model, both periods. Cohort-wide BH values are used. XTTS-v2 selected-window result is not adjusted-significant. No displayed comparison passes every diagnostic screen.')

def community_table():
    out=ROOT/'results'/Q0
    rows=read(out/'community_descriptive_statistics_snapshot.csv')
    labels={'gh_prs_created':'GitHub PRs','hf_prs_created':'HF PRs',
            'gh_discussions_created':'GitHub Discussions',
            'hf_discussions_without_prs_created':'HF Discussions',
            'gh_issues_created':'GitHub Issues'}
    display=[]
    for r in rows:
        display.append([labels[r['metric']],r['n'],
                        *[f"{float(r[k]):,.0f}" for k in ['min','q1','median','q3','max']],
                        f"{float(r['mean']):.2f}"])
    title='Descriptive statistics for number of PRs, discussions, and issues across forges'
    table(out/'tables','community_descriptive_statistics_snapshot',title,
          ['Activity','# Repos','Min','Q1','Median','Q3','Max','Mean'],display)
    lines=[r'\begin{table}[t]',r'\centering',r'\small',r'\caption{'+title+'}',
           r'\label{tab:hf_github_dis_issue}',r'\begin{tabular}{lrrrrrrr}',r'\toprule',
           r'Activity & \# Repos & Min & Q1 & Median & Q3 & Max & Mean \\',r'\midrule']
    for i,row in enumerate(display):
        lines.append(' & '.join(row)+r' \\')
        if i in {1,3}:lines.append(r'\hline')
    lines.extend([r'\bottomrule',r'\end{tabular}',r'\end{table}'])
    (out/'tables/community_descriptive_statistics_snapshot.tex').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def saved_tables():
    community_table()
    for rq in [Q0]:
        out=ROOT/'results'/rq
        names=({'community_descriptive_statistics_snapshot.csv','contributor_counts_per_association.csv','contributor_count_descriptives_working_77.csv','contributor_overlap_both_platforms_descriptive_stats.csv'} if rq==Q0 else
               {'documentation_presence_revision.csv','github_file_proportion_statistics_recomputed.csv','hf_file_proportion_statistics_recomputed.csv'} if rq==Q1 else
               {'commit_distribution_summary.csv','section_taxonomy_change_statistics_ignore_initial.csv','ui_metadata_change_statistics_ignore_initial.csv','github_category_commit_descriptive_stats.csv','hf_category_commit_descriptive_stats.csv'})
        for name in names:
            p=out/name
            if not p.exists() or name=='community_descriptive_statistics_snapshot.csv':continue
            rows=read(p)
            # Large raw model tables remain CSV rather than repeated PDF pages.
            if len(rows)>40:continue
            headers=list(rows[0]);display=[]
            for r in rows:
                vals=[]
                for k in headers:
                    v=r[k]
                    try:v=f'{float(v):.4g}' if v.strip() else ''
                    except (ValueError,AttributeError):pass
                    vals.append(v)
                display.append(vals)
            table(out/'tables',p.stem,p.stem.replace('_',' '),headers,display,'Derived from the saved snapshot; see the CSV and README for units and coverage.')

def paired_test_outputs():
    folder=ROOT/'results'/Q0
    community=read(folder/'paired_community_tests/Community_Paired_Tests.csv')
    contributors=read(folder/'paired_contributor_test/Paired_Contributor_Test.csv')[0]
    rows=[[r['metric'],r['eligible_pairs'],r['Wilcoxon_W'],f"{float(r['raw_p']):.4g}",f"{float(r['paired_rank_biserial_GH_minus_HF']):.3f}"] for r in community]
    rows.append(['Contributors',contributors['eligible_pairs'],contributors['Wilcoxon_W'],f"{float(contributors['raw_p']):.4g}",f"{float(contributors['matched_pairs_rank_biserial_GH_minus_HF']):.3f}"])
    table(folder/'tables','Paired_Community_Contributor_Tests','Paired Wilcoxon signed-rank comparisons',
          ['Metric','Eligible pairs','W','Raw p','Paired rank-biserial'],rows,
          'GH minus HF within model associations. Zero differences excluded. Effects are matched-pairs rank-biserial correlations. P-values are unadjusted; shared GH repositories create dependence between some pairs. Cliff\'s delta for the marginal PR/discussion distributions is retained separately in the result CSV.')


def index():
    lines=['<!doctype html><meta charset="utf-8"><title>Revision replication outputs</title>',
           '<h1>Revision replication outputs</h1><p>See the repository README.md for reproduction commands and file information.</p>']
    for rq in [Q0,Q1,Q2,Q3]:
        lines.append('<h2>'+rq+'</h2><ul>')
        for p in sorted((ROOT/'results'/rq).rglob('*')):
            if p.suffix.lower() in {'.pdf','.csv','.xlsx','.tex'}:
                rel=p.relative_to(ROOT/'results').as_posix();lines.append(f'<li><a href="{html.escape(rel)}">{html.escape(rel)}</a></li>')
        lines.append('</ul>')
    (ROOT/'results/INDEX.html').write_text('\n'.join(lines),encoding='utf-8')

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rq',choices=['rq0','rq3','all'],default='all')
    args=parser.parse_args()
    if args.rq in {'rq3','all'}:macro_outputs()
    if args.rq in {'rq0','all'}:saved_tables();paired_test_outputs()
    index()
    print('Built the requested revision tables and results index.')
