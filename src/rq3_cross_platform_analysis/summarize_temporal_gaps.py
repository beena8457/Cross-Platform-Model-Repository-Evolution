"""Reproduce event-level temporal-gap summaries from the saved transition events."""
from pathlib import Path
import csv,json
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
RQ='rq3_cross_platform_analysis'

def main():
    path=ROOT/'data'/RQ/'temporal_gaps/cross_platform_delay_events.csv'
    with path.open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
    result=[]
    for transition in sorted({r['transition'] for r in rows}):
        rr=[r for r in rows if r['transition']==transition]
        x=np.asarray([float(r['delay_days']) for r in rr])
        result.append(dict(direction=transition,models=len({r['model_id'] for r in rr}),events=len(rr),
                           min=float(x.min()),q1=float(np.quantile(x,.25)),median=float(np.median(x)),
                           q3=float(np.quantile(x,.75)),max=float(x.max()),mean=float(x.mean()),
                           unit='days',aggregation='all saved cross-platform transition events; not median of model medians'))
    out=ROOT/'results'/RQ/'temporal_gaps';out.mkdir(exist_ok=True)
    with (out/'Temporal_Gap_Descriptive_Statistics.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(result[0]));w.writeheader();w.writerows(result)
    assert [r['models'] for r in result]==[132,129]
    assert [round(r['median'],2) for r in result]==[.94,.65]
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
