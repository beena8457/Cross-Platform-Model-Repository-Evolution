
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data' / 'rq3_cross_platform_analysis' / 'classification'
RESULTS = ROOT / 'results' / 'rq3_cross_platform_analysis' / 'classification'
GROUPS = {
    'Mod_Impl': 'Model implementation code',
    'Mod_Art': 'Model artifacts and settings',
    'Devel': 'Development infrastructure and repository maintenance',
    'Doc_Gov': 'Documentation and governance',
}


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def labels(value):
    return {x.strip() for x in value.split(';') if x.strip()}


def key(row):
    return row['platform'].lower(), row['repository'].lower(), row['commit_hash'].lower()


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    mapping_path = DATA / 'core_to_macro_mapping.csv'
    mapping = {r['core_category']: r['macro_code'] for r in read_csv(mapping_path)}

    def macro(core_labels):
        return {mapping[x] for x in labels(core_labels) if x in mapping}

    def fields(prefix, core_labels=None, macro_set=None):
        if core_labels is None and macro_set is None:
            return {prefix + '_macro_labels': '', **{prefix + '_' + g: '' for g in GROUPS}}
        found = macro(core_labels) if macro_set is None else macro_set
        return {prefix + '_macro_labels': '; '.join(GROUPS[g] for g in GROUPS if g in found),
                **{prefix + '_' + g: int(g in found) for g in GROUPS}}

    final_path = DATA.parent / 'Final_Unique_Commit_Labels_53792.csv'
    raw_path = DATA / 'all_commit_labels_rules_only.csv'
    human_path = DATA / 'BiRefNet_441_Original_Label_Comparison.csv'
    audit_path = DATA / 'Cross_Project_400_Human_Labels.csv'
    final = read_csv(final_path)
    raw = {key(r): r for r in read_csv(raw_path)}
    human = {(r['platform'].lower(), r['commit_hash'].lower()): r
                 for r in read_csv(human_path)}
    index = {key(r): r for r in final}
    assert len(final) == len(index) == 53792
    assert len(raw) == 53351 and len(human) == 441
    output = []
    comparison = []
    for row in final:
        ref = human.get((row['platform'].lower(), row['commit_hash'].lower()))
        original = raw.get(key(row))
        assert (ref is None) != (original is None), 'Expected one original classification source'
        original_core = original['proposed_categories'] if original else ref['automated_labels']
        original_status = original['status'] if original else ref['automated_status']
        final_groups = macro(row['categories'])
        unknown = labels(row['categories']) - set(mapping) - {'Unclear'}
        assert not unknown, f'Unmapped final core categories: {unknown}'
        record = dict(row)
        record.update(fields('final', row['categories']))
        record['final_Unclear'] = int('Unclear' in labels(row['categories']))
        record['has_core_label'] = int(bool(final_groups))
        record['has_supplementary_label'] = int(bool(row['supplementary_labels']))
        record['unresolved'] = int(row['classification_status'] in
                                   {'NO_SAVED_EVIDENCE', 'FAILED', 'DEFERRED_TOKEN_LIMIT'})
        record['original_automated_core_labels'] = original_core
        record['original_automated_status'] = original_status
        record.update(fields('original_automated', original_core))
        record['human_available'] = int(ref is not None)
        record['human_core_labels'] = ref['human_core_labels'] if ref else ''
        record.update(fields('human', ref['human_core_labels'] if ref else None))
        record['human_basis'] = 'Original BiRefNet labels used in the 441-commit evaluation' if ref else ''
        output.append(record)
        if ref:
            item = {'platform': row['platform'], 'repository': row['repository'],
                    'commit_hash': row['commit_hash'], 'human_core_labels': ref['human_core_labels'],
                    'automated_core_labels': original_core, 'automated_status': original_status,
                    'evidence_status': ref['evidence_status']}
            item.update(fields('human', ref['human_core_labels']))
            item.update(fields('automated', original_core))
            item['human_Unclear'] = int('Unclear' in labels(ref['human_core_labels']))
            item['automated_Unclear'] = int('Unclear' in labels(original_core))
            comparison.append(item)

    audit = []
    for source in read_csv(audit_path):
        original = raw.get(key(source))
        if original is None:
            ref = human[(source['platform'].lower(), source['commit_hash'].lower())]
            original = {'proposed_categories': ref['automated_labels'], 'status': ref['automated_status']}
        item = {'sample_id': source['sample_id'], 'platform': source['platform'],
                'repository': source['repository'], 'commit_hash': source['commit_hash'],
                'automated_core_labels': original['proposed_categories'],
                'automated_status': original['status'], 'evidence_status': source['evidence_status']}
        found = {g for g, name in GROUPS.items() if source[name] == '1'}
        item.update(fields('human', macro_set=found))
        item.update(fields('automated', original['proposed_categories']))
        item['human_Unclear'] = int(source['Unclear'])
        item['automated_Unclear'] = int('Unclear' in labels(original['proposed_categories']))
        item['human_reason'] = source['review_reason']
        audit.append(item)
    assert len(audit) == 400

    detailed, summaries = [], []
    for name, rows in [('BiRefNet_441', comparison), ('Cross_Project_400', audit)]:
        n = len(rows)
        for r in rows:
            r['exact_macro_match'] = int(all(r['human_' + g] == r['automated_' + g]
                                            for g in [*GROUPS, 'Unclear']))
        values = []
        for g in GROUPS:
            a = [int(r['human_' + g]) for r in rows]
            b = [int(r['automated_' + g]) for r in rows]
            agreement = sum(x == y for x, y in zip(a, b)) / n
            pa, pb = sum(a) / n, sum(b) / n
            chance = pa * pb + (1 - pa) * (1 - pb)
            kappa = (agreement - chance) / (1 - chance) if chance < 1 else None
            assert kappa is not None
            values.append((kappa, sum(a)))
            detailed.append(dict(sample=name, category=GROUPS[g], n=n,
                                 human_positive=sum(a), automated_positive=sum(b),
                                 agreement=agreement, binary_kappa=kappa))
        summary = dict(sample=name, n=n, mean_binary_kappa=sum(k for k, _ in values)/4,
                       human_support_weighted_mean_kappa=sum(k*s for k,s in values)/sum(s for _,s in values),
                       exact_macro_matches=sum(r['exact_macro_match'] for r in rows),
                       exact_macro_agreement=sum(r['exact_macro_match'] for r in rows)/n)
        assert summary['exact_macro_matches'] == (290 if n == 441 else 295)
        assert abs(summary['mean_binary_kappa'] - (.7482807739217917 if n == 441 else .7674644578402393)) < 1e-10
        summaries.append(summary)

    assert sum(r['has_core_label'] for r in output) == 53003
    assert sum(r['final_Unclear'] for r in output) == 169
    assert sum(r['has_supplementary_label'] for r in output) == 7
    assert sum(r['unresolved'] for r in output) == 613
    assert sum(r['human_available'] for r in output) == 441
    write_csv(DATA / 'all_commits_macro_labels.csv', output)
    write_csv(DATA / 'birefnet_441_macro_comparison.csv', comparison)
    write_csv(DATA / 'cross_project_400_macro_comparison.csv', audit)
    write_csv(RESULTS / 'macro_category_agreement.csv', detailed)
    write_csv(RESULTS / 'macro_agreement_summary.csv', summaries)

    manifest = {'unique_commits': len(output), 'human_rows_in_full_dataset': 441,
                'audit_400_kept_separate': True, 'core_labeled': 53003, 'supplementary_only': 7,
                'Unclear': 169, 'unresolved': 613,
                'macro_counts': {g: sum(r['final_' + g] for r in output) for g in GROUPS},
                'classification_status_counts': dict(Counter(r['classification_status'] for r in output)),
                'inputs': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in [mapping_path, final_path, raw_path, human_path, audit_path]},
                'note': 'Final labels preserve the frozen Granger inputs. human and original automated labels are separate. No new LLM calls or human labels were created.'}
    (RESULTS / 'macro_export_validation.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    for row in summaries:
        print(row)
    print('Exported', len(output), 'unique commits. Source inputs and Granger results unchanged.')


if __name__ == '__main__':
    main()
