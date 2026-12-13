"""Compare saved community counts using linked model-repository pairs."""
import csv
import json
from pathlib import Path
import numpy as np
import scipy
from scipy.stats import rankdata, wilcoxon, mannwhitneyu

ROOT = Path(__file__).resolve().parents[2]
import sys
sys.path.insert(0, str(ROOT / 'src'))
from runtime_config import load_runtime_config, cfg_value
CONFIG = load_runtime_config()
HERE = ROOT / Path(cfg_value(CONFIG, 'results_dir', 'results/rq0_dataset_construction/paired_community_tests'))
HERE.mkdir(parents=True, exist_ok=True)
SOURCE = ROOT / Path(cfg_value(CONFIG, 'input_csv', 'results/rq0_dataset_construction/model_issue_pr_discussion_counts_refined.csv'))


def write_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    with SOURCE.open(encoding='utf-8-sig', newline='') as stream:
        data = list(csv.DictReader(stream))
    assert len(data) == len({r['model_id'] for r in data}) == 148
    results, pairs = [], []
    for label, gh_field, hf_field in [
        ('PRs', 'gh_prs_created', 'hf_prs_created'),
        ('Discussions', 'gh_discussions_created', 'hf_discussions_without_prs_created'),
    ]:
        rows = [r for r in data if r[gh_field] != '' and r[hf_field] != '']
        assert len(rows) == 142
        gh = np.array([int(r[gh_field]) for r in rows])
        hf = np.array([int(r[hf_field]) for r in rows])
        difference = gh - hf
        nonzero = difference[difference != 0]
        # Integer differences avoid subtraction-related floating-point rank artifacts.
        test = wilcoxon(difference, alternative='two-sided', zero_method='wilcox',
                        correction=False, method='approx')
        cliff_numerator = sum((int(a) > int(b)) - (int(a) < int(b)) for a in gh for b in hf)
        cliff = cliff_numerator / (len(gh) * len(hf))
        # Independently check the all-cross-pair Cliff calculation against U.
        u = mannwhitneyu(gh, hf, alternative='two-sided').statistic
        assert abs(cliff - (2 * u / (len(gh) * len(hf)) - 1)) < 1e-12
        ranks = rankdata(abs(nonzero), method='average')
        positive = float(ranks[nonzero > 0].sum())
        negative = float(ranks[nonzero < 0].sum())
        assert float(test.statistic) == min(positive, negative)
        results.append(dict(
            metric=label, eligible_pairs=len(rows), excluded_unavailable=148-len(rows),
            distinct_GH_repositories=len({r['github_repository'].lower() for r in rows}),
            GH_higher=int((difference > 0).sum()), HF_higher=int((difference < 0).sum()),
            ties=int((difference == 0).sum()), median_GH=float(np.median(gh)),
            median_HF=float(np.median(hf)), median_paired_difference_GH_minus_HF=float(np.median(difference)),
            Wilcoxon_W=float(test.statistic), raw_p=float(test.pvalue),
            cliffs_delta_GH_minus_HF=cliff,
            paired_rank_biserial_GH_minus_HF=(positive-negative)/(positive+negative),
        ))
        for r, a, b in zip(rows, gh, hf):
            pairs.append(dict(metric=label, model_id=r['model_id'], github_repository=r['github_repository'],
                              GH=int(a), HF=int(b), difference_GH_minus_HF=int(a-b)))
    write_csv(HERE / 'Community_Paired_Tests.csv', results)
    write_csv(HERE / 'Community_Pairs_142.csv', pairs)
    (HERE / 'Method.json').write_text(json.dumps(dict(
        source=str(SOURCE), scipy_version=scipy.__version__,
        wilcoxon='Two-sided, zero_method=wilcox, normal approximation with tied-rank variance correction, no continuity correction.',
        p_values='Raw, unadjusted. PR and discussion tests reported separately.',
        cliffs_delta='All cross-group comparisons of GH and HF counts in the same eligible association sample; positive favors GH. This measure does not use the within-association pairing.',
        paired_effect='Matched-pairs rank-biserial correlation also provided as the effect size directly aligned with signed ranks.',
        limitations=['Shared GH repositories repeat across model associations, violating independence between pairs.',
                     'Signed-rank inference assumes a symmetric distribution of within-pair differences under its null.',
                     'Discussion counts compare channel activity, not topic equivalence or engagement quality.',
                     'Six unavailable HF records are excluded, not converted to zeros. Recorded GH zeros are retained; feature-enabled-only restriction was not applied.']
    ), indent=2), encoding='utf-8')
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
