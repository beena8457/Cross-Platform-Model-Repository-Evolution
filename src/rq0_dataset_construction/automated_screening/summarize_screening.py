"""Summarize the supplied automated screening versus appended manual decisions."""
import csv
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
SOURCE=ROOT/'data/rq0_dataset_construction/automated_screening/Comparison.csv'
OUT=ROOT/'results/rq0_dataset_construction/automated_screening'


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    with SOURCE.open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
    assert len(rows)==len({r['model_id'] for r in rows})==190
    eligible=[];unavailable=[]
    for row in rows:
        a=row['Manual-retained'].strip().upper()
        b=row['LLM-classified'].strip().upper()
        if a in {'YES','NO'} and b in {'YES','NO'}:eligible.append((row,a,b))
        else:unavailable.append(row)
    n=len(eligible)
    agree=sum(a==b for _,a,b in eligible)
    manual_yes=sum(a=='YES' for _,a,b in eligible)
    llm_yes=sum(b=='YES' for _,a,b in eligible)
    expected=(manual_yes*llm_yes+(n-manual_yes)*(n-llm_yes))/n**2
    summary=dict(records=len(rows),usable_comparisons=n,unavailable=len(unavailable),
                 agreements=agree,disagreements=n-agree,agreement_fraction=agree/n,
                 cohen_kappa=(agree/n-expected)/(1-expected),manual_retained=manual_yes,
                 automated_retained=llm_yes,
                 provenance='The Manual-retained column was added to the automated outcome file afterwards and contains the authors\u2019 manual analysis; it was not produced by this summary script.')
    (OUT/'Screening_Agreement.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    differences=[row for row,a,b in eligible if a!=b]
    with (OUT/'Screening_Disagreements.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(differences)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
