"""Validate revised populations, paired tests, labels and Granger summaries."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def rq0():
    data = ROOT / 'data/rq0_dataset_construction'
    out = ROOT / 'results/rq0_dataset_construction'
    selected = read(data / 'selected_models_dataset.csv')
    ids = {r['model_id'] for r in selected}
    assert len(selected) == len(ids) == 148
    supplied=read(data / 'community_descriptive_statistics_manuscript.csv')
    assert read(out / 'community_descriptive_statistics_snapshot.csv') == supplied
    contributors = read(out / 'paired_contributor_test/Paired_Contributor_Test.csv')[0]
    assert int(contributors['eligible_pairs']) == 145 and float(contributors['Wilcoxon_W']) == 95.5
    community = read(out / 'paired_community_tests/Community_Paired_Tests.csv')
    assert [(r['metric'], int(r['eligible_pairs']), float(r['Wilcoxon_W'])) for r in community] == [('PRs', 142, 294.0), ('Discussions', 142, 4088.0)]
    mapping = read(data / 'model_repository_associations_148.csv')
    assert {r['model_id'] for r in mapping} == ids
    screening = json.loads((out / 'automated_screening/Screening_Agreement.json').read_text(encoding='utf-8'))
    assert screening['records'] == 190 and screening['agreements'] == 176
    return dict(checks_passed=True, models=148, paired_contributors=145, paired_community=142,
                screening_records=190, screening_agreements=176,
                selected_mapping_GH_paths=len({r['github_repository'] for r in mapping}),
                limitation='Shared GH repositories repeat across pairs. The 82-path mapping and 77-path RQ1 inventory are not reconciled.')


def rq3():
    data = ROOT / 'data/rq3_cross_platform_analysis'
    out = ROOT / 'results/rq3_cross_platform_analysis'
    labels = read(data / 'classification/all_commits_macro_labels.csv')
    assert len(labels) == len({(r['platform'], r['repository'].lower(), r['commit_hash']) for r in labels}) == 53792
    audit = read(data / 'classification/cross_project_400_macro_comparison.csv')
    assert len(audit) == len({(r['platform'], r['repository'].lower(), r['commit_hash']) for r in audit}) == 400
    assert Counter(r['platform'] for r in audit) == {'github': 200, 'hf': 200}
    assert sum(int(r['exact_macro_match']) for r in audit) == 295
    tests = read(out / 'All_10064_Tests.csv')
    assert len(tests) == 10064
    overview = read(out / 'Analysis_Overview.csv')
    expected = {
        ('Total commits', 'Full shared history'): (296, 268, 47, 42),
        ('Total commits', 'Selected six-month window'): (296, 226, 18, 17),
        ('Macro categories', 'Full shared history'): (4736, 2609, 245, 65),
        ('Macro categories', 'Selected six-month window'): (4736, 1989, 86, 41),
    }
    for row in overview:
        values = tuple(int(row[k]) for k in ['planned_tests', 'estimable_tests', 'BH_significant_tests', 'models_with_significant_tests'])
        assert values == expected[row['analysis'], row['period']]
    examples = read(data / 'examples/Four_Project_Main_Tests.csv')
    assert len(examples) == 8 and len({r['model_id'] for r in examples}) == 4
    assert 'Datadog/Toto-Open-Base-1.0' not in {r['model_id'] for r in examples}
    return dict(checks_passed=True, models=148, unique_commits=53792, assessment_records=400,
                assessment_exact_matches=295, planned_tests=10064, BH_families=4,
                current_illustrative_models=4,
                adjusted_significant_tests_passing_all_screens=sum(int(r['significant_tests_passing_all_screens']) for r in overview))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rq', choices=['rq0', 'rq3', 'all'], default='all')
    args = parser.parse_args()
    out = ROOT / 'results/validation'
    out.mkdir(exist_ok=True)
    for name, func in [('rq0', rq0), ('rq3', rq3)]:
        if args.rq not in {name, 'all'}:
            continue
        result = func()
        (out / (name + '_revision_validation.json')).write_text(json.dumps(result, indent=2), encoding='utf-8')
        print(json.dumps({name: result}, indent=2))


if __name__ == '__main__':
    main()
