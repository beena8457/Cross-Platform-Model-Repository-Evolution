import argparse

import pandas as pd
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests


COLUMNS = [
    "significant_full_gh_to_hf",
    "significant_full_hf_to_gh",
    "significant_six_months_gh_to_hf",
    "significant_six_months_hf_to_gh",
]

ALPHA = 0.05


def effect_size_magnitude(delta):
    """Classify Cliff's delta using conventional thresholds."""
    delta = abs(delta)

    if delta < 0.147:
        return "negligible"
    elif delta < 0.33:
        return "small"
    elif delta < 0.474:
        return "medium"
    else:
        return "large"


def analyze(csv_file, output_file):
    df = pd.read_csv(csv_file)

    # Convert overlap ratios to numeric values.
    # Invalid or missing values are excluded.
    df["overlap_ratio"] = pd.to_numeric(
        df["overlap_ratio"], errors="coerce"
    )

    results = []

    for column in COLUMNS:

        # Normalize Boolean values, including string representations.
        labels = (
            df[column]
            .astype("string")
            .str.strip()
            .str.lower()
        )

        # Extract the two distributions.
        true_group = df.loc[
            labels == "true", "overlap_ratio"
        ].dropna()

        false_group = df.loc[
            labels == "false", "overlap_ratio"
        ].dropna()

        n_true = len(true_group)
        n_false = len(false_group)

        if n_true == 0 or n_false == 0:
            raise ValueError(
                f"Insufficient observations for {column}: "
                f"True={n_true}, False={n_false}"
            )

        # Two-sided Wilcoxon rank-sum (Mann-Whitney U) test.
        u_stat, p_value = mannwhitneyu(
            true_group,
            false_group,
            alternative="two-sided",
            method="asymptotic"
        )

        # Cliff's delta derived from the Mann-Whitney U statistic.
        delta = (2 * u_stat) / (n_true * n_false) - 1

        results.append({
            "comparison": column,
            "n_true": n_true,
            "n_false": n_false,
            "median_true": true_group.median(),
            "median_false": false_group.median(),
            "U": u_stat,
            "p_value": p_value,
            "cliffs_delta": delta,
            "effect_size": effect_size_magnitude(delta),
        })

    results_df = pd.DataFrame(results)

    # Benjamini-Hochberg correction across all four tests.
    reject, adjusted_p, _, _ = multipletests(
        results_df["p_value"],
        alpha=ALPHA,
        method="fdr_bh"
    )

    results_df["p_value_BH"] = adjusted_p
    results_df["significant_after_BH"] = reject

    # Reorder output columns.
    results_df = results_df[
        [
            "comparison",
            "n_true",
            "n_false",
            "median_true",
            "median_false",
            "U",
            "p_value",
            "p_value_BH",
            "cliffs_delta",
            "effect_size",
            "significant_after_BH",
        ]
    ]

    print(
        results_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.6g}"
        )
    )

    results_df.to_csv(
        output_file,
        index=False
    )

    return results_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Compare contributor overlap distributions."
    )
    parser.add_argument("csv_file", help="Path to the input CSV")
    parser.add_argument("--output", default="results/rq3_cross_platform_analysis/overlap_analysis/overlap_comparison_results.csv")
    args = parser.parse_args()
    from pathlib import Path
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)

    analyze(args.csv_file, args.output)
