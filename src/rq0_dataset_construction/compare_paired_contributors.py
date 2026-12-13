"""Compare contributor totals within saved HF-GitHub model associations."""
import csv
import json
from pathlib import Path

import numpy as np
import scipy
from scipy.stats import norm, rankdata, wilcoxon

PACKAGE = Path(__file__).resolve().parents[2]
import sys
sys.path.insert(0, str(PACKAGE / 'src'))
from runtime_config import load_runtime_config, cfg_value
CONFIG = load_runtime_config()
HERE = PACKAGE / Path(cfg_value(CONFIG, 'results_dir', 'results/rq0_dataset_construction/paired_contributor_test'))
HERE.mkdir(parents=True, exist_ok=True)
RESULTS = PACKAGE / 'results/rq0_dataset_construction'


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def save(name, rows):
    with (HERE / name).open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    metrics = read(PACKAGE / Path(cfg_value(CONFIG, 'per_model_csv', 'results/rq0_dataset_construction/contributor_overlap_per_model_metrics.csv')))
    coverage = {r['model_id']:r for r in read(PACKAGE / Path(cfg_value(CONFIG, 'coverage_csv', 'results/rq0_dataset_construction/contributor_model_coverage_148.csv')))}
    associations = read(PACKAGE / Path(cfg_value(CONFIG, 'mapping_csv', 'data/rq0_dataset_construction/model_repository_associations_148.csv')))
    repositories = {r['model_id']: r['github_repository'] for r in associations}
    assert len(metrics) == len(coverage) == len(repositories) == 148
    pairs, excluded = [], []
    for row in metrics:
        model = row['model_id']
        available = coverage[model]['hf_records_available'].lower() == 'true' and coverage[model]['gh_records_available'].lower() == 'true'
        if not available:
            excluded.append(dict(model_id=model, github_repository=repositories[model], reason='Contributor records unavailable on at least one platform; not treated as zero contributors'))
            continue
        gh, hf = int(row['GH']), int(row['HF'])
        assert gh > 0 and hf > 0
        pairs.append(dict(model_id=model, github_repository=repositories[model], GH_contributors=gh,
                          HF_contributors=hf, difference_GH_minus_HF=gh-hf))
    assert len(pairs) == 145 and len(excluded) == 3
    difference = np.array([r['difference_GH_minus_HF'] for r in pairs], dtype=int)
    nonzero = difference[difference != 0]
    ranks = rankdata(np.abs(nonzero), method='average')
    positive = float(ranks[nonzero > 0].sum())
    negative = float(ranks[nonzero < 0].sum())
    test = wilcoxon(difference, alternative='two-sided', zero_method='wilcox', method='approx', correction=False)
    assert float(test.statistic) == min(positive, negative)
    rank_biserial = (positive-negative)/(positive+negative)
    # Independently reconstruct the normal-approximation variance with tied ranks.
    n = len(nonzero)
    _, ties = np.unique(np.abs(nonzero), return_counts=True)
    variance = (n*(n+1)*(2*n+1) - float(np.sum(ties**3-ties))/2) / 24
    z = (positive - n*(n+1)/4)/np.sqrt(variance)
    p_check = float(2*norm.sf(abs(z)))
    assert np.isclose(p_check, test.pvalue, rtol=1e-12, atol=0)
    result = dict(eligible_pairs=len(pairs), excluded_models=len(excluded),
                  GH_higher=int((difference > 0).sum()), HF_higher=int((difference < 0).sum()), ties=int((difference == 0).sum()),
                  nonzero_pairs=n, median_GH=float(np.median([r['GH_contributors'] for r in pairs])),
                  median_HF=float(np.median([r['HF_contributors'] for r in pairs])),
                  median_paired_difference_GH_minus_HF=float(np.median(difference)),
                  Wilcoxon_W=float(test.statistic), raw_p=float(test.pvalue),
                  positive_rank_sum=positive, negative_rank_sum=negative,
                  matched_pairs_rank_biserial_GH_minus_HF=rank_biserial,
                  distinct_GH_paths_in_eligible_pairs=len({r['github_repository'] for r in pairs}))
    save('Contributor_Pairs_145.csv', pairs)
    save('Excluded_Contributor_Models.csv', excluded)
    save('Paired_Contributor_Test.csv', [result])
    method = dict(scipy_version=scipy.__version__,
                  comparison='One HF repository paired with its linked GH repository for every eligible model association. Shared GH paths repeat; no median aggregation across linked HF models.',
                  test='Two-sided Wilcoxon signed-rank; zero differences excluded; average ranks for ties; normal approximation with tie-corrected variance; no continuity correction.',
                  effect_size='Matched-pairs rank-biserial correlation = (positive rank sum - negative rank sum) / total rank sum. Positive favors GitHub.',
                  p_value='Raw and unadjusted. This is not the earlier Mann-Whitney or sign-test p-value.',
                  limitation='Pairs sharing a GH repository are dependent. Neither pairing nor the rank-biserial effect removes that dependence. Signed-rank inference also relies on the distribution of pair differences being symmetric under its null.',
                  table_note='The existing descriptive table may retain one row per distinct GH repository; its units differ from those of this model-association paired test.',
                  independent_rank_variance_check_passed=True)
    (HERE / 'Method.json').write_text(json.dumps(method, indent=2), encoding='utf-8')
    (HERE / 'Result.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
