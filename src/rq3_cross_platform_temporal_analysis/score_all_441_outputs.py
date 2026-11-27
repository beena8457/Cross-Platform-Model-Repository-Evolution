"""Score all BiRefNet pipeline outputs, preserving OOV proposals and policy labels.

No inference is performed and neither human nor automated labels are modified.
"""
import argparse,csv,json,math
from pathlib import Path
from collections import Counter

BASE=Path(__file__).resolve().parent

def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def key(row):return row['platform'],row['repository'].lower(),row['commit_hash']
def labels(value):return set(value.split('; ')) if value.strip() else set()

def write(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def measure(pairs,categories):
    n=len(pairs);rows=[]
    for category in categories:
        a=sum(category in h and category in p for h,p in pairs)
        b=sum(category not in h and category in p for h,p in pairs)
        c=sum(category in h and category not in p for h,p in pairs)
        d=n-a-b-c
        agreement=(a+d)/n
        expected=((a+c)*(a+b)+(b+d)*(c+d))/n**2
        k=(agreement-expected)/(1-expected) if expected<1 else None
        if k is not None:
            independent=2*(a*d-b*c)/((a+b)*(b+d)+(a+c)*(c+d))
            assert math.isclose(k,independent,abs_tol=1e-12)
        rows.append(dict(category=category,n=n,human_positive=a+c,automated_positive=a+b,
                         both_positive=a,automated_only=b,human_only=c,both_negative=d,
                         observed_agreement=agreement,expected_agreement=expected,
                         cohens_kappa=k,kappa_status='DEFINED' if k is not None else 'UNDEFINED_NO_VARIATION'))
    return rows

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--human',type=Path,default=BASE/'human_labels_441.csv')
    parser.add_argument('--automated',type=Path,default=BASE/'automated_labels_441.csv')
    parser.add_argument('--codebook',type=Path,default=BASE/'codebook.json')
    parser.add_argument('--output-dir',type=Path,default=BASE/'All_441_Agreement')
    args=parser.parse_args();out=args.output_dir;out.mkdir(parents=True,exist_ok=True)
    human=read(args.human);automatic=read(args.automated)
    assert len(human)==len({key(r) for r in human})==441
    assert len(automatic)==len({key(r) for r in automatic})==441
    lookup={key(r):r for r in automatic};assert set(lookup)=={key(r) for r in human}
    categories=list(json.loads(args.codebook.read_text(encoding='utf-8')))
    pairs=[];model_only=[];audit=[];oov=set();statuses=Counter()
    for h in human:
        p=lookup[key(h)];status=p['status'];statuses[status]+=1
        hs=labels(h['manual_categories']);assert hs<=set(categories)
        if status=='MODEL_PROPOSAL':
            ps=labels(p['proposed_categories']);assert ps and ps<=set(categories)
            source='MODEL_RESPONSE';model_only.append((hs,ps))
        elif status=='NO_SAVED_EVIDENCE':
            ps=labels(p['proposed_categories'])
            assert ps=={'Unclear'},'No-evidence policy must explicitly return Unclear'
            source='NO_EVIDENCE_POLICY_NOT_MODEL_RESPONSE'
        elif status=='NEW_CATEGORY_PROPOSAL':
            assert not p['proposed_categories'].strip() and p['new_category_name'].strip()
            name=p['new_category_name'].strip();assert name not in categories
            ps={name};oov.add(name);source='MODEL_RESPONSE_OUT_OF_CODEBOOK'
        else:
            raise SystemExit(f'Unscorable status {status}; do not treat failures as negative labels.')
        pairs.append((hs,ps))
        audit.append(dict(platform=h['platform'],repository=h['repository'],commit_hash=h['commit_hash'],
                          manual_id=h['manual_id'],message=h['commit_message'],human_labels=h['manual_categories'],
                          automated_existing_labels=p['proposed_categories'],automated_new_category=p['new_category_name'],
                          automated_status=status,scored_prediction='; '.join(sorted(ps)),prediction_source=source,
                          exact_label_set_match=hs==ps,missing_human_labels='; '.join(sorted(hs-ps)),
                          extra_automated_labels='; '.join(sorted(ps-hs))))
    scored_categories=categories+sorted(oov)
    results=measure(pairs,scored_categories)
    for r in results:r['category_scope']='CORE_CODEBOOK' if r['category'] in categories else 'OUT_OF_CODEBOOK_PREDICTION'
    write(out/'All_441_Category_Wise_Kappa.csv',results)
    write(out/'All_441_Label_Comparison.csv',audit)
    write(out/'Model_Proposal_Only_439_Category_Wise_Kappa.csv',measure(model_only,categories))
    core=[r['cohens_kappa'] for r in results if r['category'] in categories and r['category']!='Unclear' and r['cohens_kappa'] is not None]
    tp=sum(len(h&p) for h,p in pairs);fp=sum(len(p-h) for h,p in pairs);fn=sum(len(h-p) for h,p in pairs)
    exact=sum(h==p for h,p in pairs)
    summary=dict(commits=441,status_counts=dict(statuses),model_generated_responses=statuses['MODEL_PROPOSAL']+statuses['NEW_CATEGORY_PROPOSAL'],
                 no_evidence_policy_outputs=statuses['NO_SAVED_EVIDENCE'],exact_label_set_matches=exact,
                 exact_label_set_agreement=exact/441,mean_13_core_category_kappa=sum(core)/len(core),
                 defined_substantive_category_kappas=len(core),micro_precision=tp/(tp+fp),micro_recall=tp/(tp+fn),
                 micro_f1=2*tp/(2*tp+fp+fn),out_of_codebook_predictions=sorted(oov),
                 metric_definition='Mean of 13 category-wise binary kappas, not one conventional overall multiclass kappa. Micro metrics use union of human and predicted labels, including OOV false positives.',
                 interpretation='All-441 automated-pipeline agreement on the BiRefNet development project; one policy-assigned output, not 441 model-generated predictions. Human-human IRR and independent validation are not established.')
    (out/'All_441_Agreement_Summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2))
    for r in results:print(r['category'],r['cohens_kappa'],r['human_positive'],r['automated_positive'])

if __name__=='__main__':main()
