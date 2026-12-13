
import os

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
import argparse
import csv
import json
import hashlib
import warnings
import contextlib
import io
import math
from pathlib import Path
from datetime import date, datetime, timedelta, timezone
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from scipy.stats import f as f_distribution
from statsmodels.tsa.stattools import grangercausalitytests, adfuller, kpss
from statsmodels.tsa.api import VAR
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parents[2]
MACRO_CATEGORIES = {
    "Model implementation code": [
        "Model architecture",
        "Training and fine-tuning",
        "Inference and deployment",
        "Tokenization and preprocessing",
        "Evaluation",
    ],
    "Model artifacts and settings": [
        "Configuration",
        "Data",
        "Weights and checkpoints",
    ],
    "Development infrastructure and repository maintenance": [
        "Dependencies and packaging",
        "Testing and automation",
        "Repository maintenance",
    ],
    "Documentation and governance": [
        "Documentation and model cards",
        "Licensing and governance",
    ],
}
PERIODS = ("Full shared history", "Selected six-month window")
DIRECTIONS = (("GH to HF", 0, 1), ("HF to GH", 1, 0))
CUTOFF = date(2025, 11, 30)


def read_csv(p):
    with Path(p).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(p, rows, fields=None):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or list(dict.fromkeys(k for r in rows for k in r))
    with p.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def file_sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def run_checked(fn):
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            v = fn()
        return v, " | ".join(str(w.message) for w in caught), ""
    except Exception as exc:
        return None, "", type(exc).__name__ + ": " + str(exc)


def check_stationarity(v):
    result = {"ADF_p": "", "KPSS_p": "", "stationarity_passed": False}
    if len(v) < 4 or np.ptp(v) == 0:
        return result
    for name, fn in [
        ("ADF", lambda: adfuller(v, regression="c", autolag="AIC")),
        ("KPSS", lambda: kpss(v, regression="c", nlags="auto")),
    ]:
        value, warn, error = run_checked(fn)
        result[name + "_warnings"] = warn
        result[name + "_error"] = error
        if value is not None and np.isfinite(value[1]):
            result[name + "_p"] = float(value[1])
    result["stationarity_passed"] = bool(
        result["ADF_p"] != ""
        and result["KPSS_p"] != ""
        and result["ADF_p"] < 0.05
        and result["KPSS_p"] >= 0.05
    )
    return result


def check_var_diagnostics(series):
    result = {"VAR_stable": "", "residual_whiteness_p": ""}
    if len(series) <= 4 or np.any(np.ptp(series, axis=0) == 0):
        return result
    fit, warn, error = run_checked(lambda: VAR(series).fit(1, trend="c"))
    result["VAR_error"] = error
    if fit is None:
        return result
    for name, fn in [
        ("VAR_stable", lambda: bool(fit.is_stable())),
        (
            "residual_whiteness_p",
            lambda: float(fit.test_whiteness(nlags=8, adjusted=True).pvalue),
        ),
    ]:
        value, warn, error = run_checked(fn)
        if value is not None and (isinstance(value, bool) or np.isfinite(value)):
            result[name] = value
        result[name + "_error"] = error
    return result


def fit_granger_direction(series, source_index, target_index):
    n = len(series)
    if n <= 4:
        return dict(
            status="NOT_ESTIMABLE",
            reason="Insufficient observations for one weekly lag",
        )
    if np.any(np.ptp(series, axis=0) == 0):
        return dict(status="NOT_ESTIMABLE", reason="At least one series is constant")

    def test():
        with contextlib.redirect_stdout(io.StringIO()):
            return grangercausalitytests(
                series[:, [target_index, source_index]], maxlag=[1], addconst=True
            )

    tested, warn, error = run_checked(test)
    if tested is None:
        return dict(status="NOT_ESTIMABLE", reason=error)
    stats, models = tested[1]
    f, p, dfden, dfnum = stats["ssr_ftest"]
    restricted, expanded, _ = models
    if expanded.model.rank < 3:
        return dict(status="NOT_ESTIMABLE", reason="Rank-deficient unrestricted design")
    if not all(np.isfinite(v) for v in [f, p, dfden, dfnum]) or not 0 <= p <= 1:
        return dict(status="NOT_ESTIMABLE", reason="Nonfinite or invalid F test")
    # Check the F statistic against the equivalent least-squares models.
    y = series[1:, target_index]
    yr = series[:-1, target_index]
    xr = series[:-1, source_index]
    restricted_design = np.column_stack([yr, np.ones(n - 1)])
    expanded_design = np.column_stack([yr, xr, np.ones(n - 1)])
    b0 = np.linalg.lstsq(restricted_design, y, rcond=None)[0]
    b1 = np.linalg.lstsq(expanded_design, y, rcond=None)[0]
    ssr0 = float(np.sum((y - restricted_design @ b0) ** 2))
    ssr1 = float(np.sum((y - expanded_design @ b1) ** 2))
    independent_f = (ssr0 - ssr1) / (ssr1 / (n - 4))
    independent_p = float(f_distribution.sf(independent_f, 1, n - 4))
    assert np.isclose(f, independent_f, rtol=1e-7, atol=1e-8), (f, independent_f)
    assert np.isclose(p, independent_p, rtol=1e-6, atol=1e-12), (p, independent_p)
    return dict(
        status="COMPUTED",
        reason="",
        F=float(f),
        raw_p=float(p),
        df_numerator=int(dfnum),
        df_denominator=int(dfden),
        source_lag_coefficient=float(expanded.params[1]),
        delta_R_squared=float(expanded.rsquared - restricted.rsquared),
        independently_verified=True,
        warnings=warn,
    )


def analyze_model(job):
    results = []
    series_checks = []
    names = list(MACRO_CATEGORIES)
    for period in PERIODS:
        item = job["periods"][period]
        dates = item["dates"]
        values = np.asarray(item["values"], dtype=float).reshape((-1, 2, 5))
        n = len(values)
        stationarity_checks = {}
        for platform in range(2):
            for category in range(5):
                v = values[:, platform, category]
                check = (
                    check_stationarity(v)
                    if n
                    else {"ADF_p": "", "KPSS_p": "", "stationarity_passed": False}
                )
                stationarity_checks[platform, category] = check
                series_checks.append(
                    dict(
                        model_id=job["model_id"],
                        period=period,
                        platform=("GH", "HF")[platform],
                        category=(["Total commits"] + names)[category],
                        observations=n,
                        **check,
                    )
                )
        for gh_category_index in range(5):
            for hf_category_index in (range(1, 5) if gh_category_index else [0]):
                if gh_category_index == 0 and hf_category_index != 0:
                    continue
                gh = (["Total commits"] + names)[gh_category_index]
                hf = (["Total commits"] + names)[hf_category_index]
                series = (
                    np.column_stack(
                        [
                            values[:, 0, gh_category_index],
                            values[:, 1, hf_category_index],
                        ]
                    )
                    if n
                    else np.empty((0, 2))
                )
                diag = check_var_diagnostics(series)
                for direction, source_index, target_index in DIRECTIONS:
                    row = dict(
                        model_id=job["model_id"],
                        github_repository=job["github_repository"],
                        period=period,
                        analysis=(
                            "Total commits"
                            if gh_category_index == 0
                            else "Macro categories"
                        ),
                        GH_category=gh,
                        HF_category=hf,
                        direction=direction,
                        source_platform=("GH", "HF")[source_index],
                        target_platform=("GH", "HF")[target_index],
                        source_category=gh if source_index == 0 else hf,
                        target_category=hf if source_index == 0 else gh,
                        observations=n,
                        start_UTC=dates[0] if dates else "",
                        end_UTC=item["end"] if dates else "",
                        GH_commits=int(series[:, 0].sum()) if n else "",
                        HF_commits=int(series[:, 1].sum()) if n else "",
                        GH_active_weeks=(
                            int(np.count_nonzero(series[:, 0])) if n else ""
                        ),
                        HF_active_weeks=(
                            int(np.count_nonzero(series[:, 1])) if n else ""
                        ),
                        stationarity_screen_passed=stationarity_checks[
                            0, gh_category_index
                        ]["stationarity_passed"]
                        and stationarity_checks[1, hf_category_index][
                            "stationarity_passed"
                        ],
                        **diag,
                        activity_screen_passed=bool(
                            n >= 26
                            and np.count_nonzero(series[:, 0]) >= 8
                            and np.count_nonzero(series[:, 1]) >= 8
                        ),
                    )
                    if not dates:
                        tested = dict(
                            status="NOT_ESTIMABLE", reason=item["unavailable_reason"]
                        )
                    else:
                        tested = fit_granger_direction(
                            series, source_index, target_index
                        )
                    row.update(tested)
                    row["all_screens_passed"] = bool(
                        row["activity_screen_passed"]
                        and row["stationarity_screen_passed"]
                        and row["VAR_stable"] is True
                        and row["residual_whiteness_p"] != ""
                        and row["residual_whiteness_p"] >= 0.05
                    )
                    row["statistics_origin"] = (
                        "New macro-category test"
                        if gh_category_index
                        else "Recomputed only to verify existing total-commit statistics"
                    )
                    if gh_category_index == 0:
                        old = job["old_totals"][period + "|" + direction]
                        assert row["status"] == old["status"], (
                            job["model_id"],
                            period,
                            direction,
                            row["status"],
                            old["status"],
                        )
                        if row["status"] == "COMPUTED":
                            assert np.isclose(
                                row["F"],
                                float(old["F_statistic"]),
                                rtol=1e-7,
                                atol=1e-8,
                            )
                            assert np.isclose(
                                row["raw_p"],
                                float(old["nominal_p"]),
                                rtol=1e-6,
                                atol=1e-12,
                            )
                            row["F"] = float(old["F_statistic"])
                            row["raw_p"] = float(old["nominal_p"])
                        row["statistics_origin"] = (
                            "Existing total-commit F/p reused; independently reconstructed on identical input"
                        )
                    results.append(row)
    assert len(results) == 68
    return results, series_checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    inp = ROOT / "data/rq3_cross_platform_analysis"
    out = ROOT / "results/rq3_cross_platform_analysis"
    out.mkdir(parents=True, exist_ok=True)
    models = read_csv(inp / "Model_Cohort_148.csv")
    assert len(models) == 148
    selected = read_csv(inp / "Selected_Window_Dates_148.csv")
    sel = {r["model_id"]: r for r in selected}
    assert len(sel) == 148
    old = read_csv(inp / "Existing_Total_Commit_Tests_592.csv")
    assert len(old) == 592
    old_lookup = {(r["model_id"], r["period"], r["direction"]): r for r in old}
    mapping = {c: g for g, children in MACRO_CATEGORIES.items() for c in children}
    assert len(mapping) == 13
    raw = read_csv(inp / "Final_Unique_Commit_Labels_53792.csv")
    assert len(raw) == 53792
    day_counts = defaultdict(lambda: defaultdict(lambda: Counter()))
    seen = set()
    model_ids = {m["model_id"] for m in models}
    linked_count = 0
    for r in raw:
        key = (r["platform"], r["repository"].lower(), r["commit_hash"])
        assert key not in seen
        seen.add(key)
        day = datetime.fromtimestamp(
            float(r["author_unix_timestamp"]), timezone.utc
        ).date()
        assert day <= CUTOFF
        groups = {
            mapping[c.strip()]
            for c in r["categories"].split(";")
            if c.strip() in mapping
        }
        linked = {
            c.strip() for c in r["linked_model_ids"].split(";") if c.strip()
        } & model_ids
        platform = 0 if r["platform"] == "github" else 1
        for model in linked:
            linked_count += 1
            counter = day_counts[model][platform, day]
            counter[0] += 1
            for g in groups:
                counter[list(MACRO_CATEGORIES).index(g) + 1] += 1
    assert linked_count == 120705, linked_count
    jobs = []
    weekly_rows = []
    eligibility = []
    for m in models:
        model = m["model_id"]
        both = bool(m["first_github_commit_UTC"] and m["first_hf_commit_UTC"])
        dates = []
        values = []
        ends = []
        if both:
            start = date.fromisoformat(
                max(m["first_github_commit_UTC"], m["first_hf_commit_UTC"])[:10]
            )
            current = start + timedelta(days=(4 - start.weekday()) % 7)
            while current + timedelta(days=6) <= CUTOFF:
                dates.append(current.isoformat())
                ends.append((current + timedelta(days=6)).isoformat())
                week = []
                for platform in range(2):
                    total = Counter()
                    for d in range(7):
                        total.update(
                            day_counts[model].get(
                                (platform, current + timedelta(days=d)), {}
                            )
                        )
                    week.append([total[i] for i in range(5)])
                values.append(week)
                current += timedelta(days=7)
        assert len(dates) == int(m["shared_complete_weeks"])
        window = sel[model]
        chosen = [
            i
            for i, d in enumerate(dates)
            if window["selected_start_UTC"]
            and window["selected_start_UTC"] <= d
            and ends[i] <= window["selected_end_UTC"]
        ]
        if window["selected_start_UTC"]:
            assert len(chosen) == 26
        periods = {
            PERIODS[0]: dict(
                dates=dates,
                values=values,
                end=ends[-1] if ends else "",
                unavailable_reason="Missing saved platform history",
            ),
            PERIODS[1]: dict(
                dates=[dates[i] for i in chosen],
                values=[values[i] for i in chosen],
                end=ends[chosen[-1]] if chosen else "",
                unavailable_reason="No previously selected window: "
                + window["window_selection_status"],
            ),
        }
        for period, item in periods.items():
            for d, v in zip(item["dates"], item["values"]):
                for platform in range(2):
                    for i, name in enumerate(
                        ["Total commits"] + list(MACRO_CATEGORIES)
                    ):
                        weekly_rows.append(
                            dict(
                                model_id=model,
                                period=period,
                                week_start_UTC=d,
                                platform=("GH", "HF")[platform],
                                category=name,
                                commits=v[platform][i],
                            )
                        )
        jobs.append(
            dict(
                model_id=model,
                github_repository=m["github_repository"],
                periods=periods,
                old_totals={
                    p + "|" + d: old_lookup[model, p, d]
                    for p in PERIODS
                    for d, _, _ in DIRECTIONS
                },
            )
        )
        eligibility.append(
            dict(
                model_id=model,
                github_repository=m["github_repository"],
                full_complete_weeks=len(dates),
                selected_window_available=bool(chosen),
                selected_start_UTC=window["selected_start_UTC"],
                selected_end_UTC=window["selected_end_UTC"],
                selected_window_status=window["window_selection_status"],
            )
        )
    write_csv(out / "Weekly_Macro_Counts.csv", weekly_rows)
    write_csv(out / "Model_Window_Eligibility_148.csv", eligibility)
    plan = dict(
        models=148,
        macro_categories=MACRO_CATEGORIES,
        lag_weeks=1,
        frequency="Complete 1 week, UTC author timestamps",
        cutoff_UTC=str(CUTOFF),
        periods=list(PERIODS),
        selected_period="Previous activity-selected 26-week windows reused exactly",
        category_counting="Distinct commit union within each macro category; categories can overlap",
        macro_tests_per_model=64,
        total_commit_tests_per_model=4,
        planned_tests=10064,
        BH_families=[
            dict(analysis=a, period=p, planned_tests=n)
            for p in PERIODS
            for a, n in [("Total commits", 296), ("Macro categories", 4736)]
        ],
        non_estimable="Reported F/p/q blank; p=1 only within planned BH adjustment",
        input_SHA256={p.name: file_sha256(p) for p in inp.glob("*.csv")},
        interpretation="Exploratory predictive association; neither semantic correspondence nor causal propagation",
        third_macro_name="Development infrastructure and repository maintenance: provisional descriptive name; original child definitions unchanged",
    )
    (out / "Analysis_Plan.json").write_text(
        json.dumps(plan, indent=2) + "\n", encoding="utf-8"
    )
    results = []
    checks = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(analyze_model, j) for j in jobs]
        for i, future in enumerate(as_completed(futures), 1):
            r, s = future.result()
            results.extend(r)
            checks.extend(s)
            if i % 10 == 0 or i == 148:
                print(f"Completed {i}/148 model associations", flush=True)
    results.sort(
        key=lambda r: (
            r["period"],
            r["analysis"],
            r["model_id"],
            r["GH_category"],
            r["HF_category"],
            r["direction"],
        )
    )
    assert len(results) == 10064
    summaries = []
    for period in PERIODS:
        for analysis, n in [("Total commits", 296), ("Macro categories", 4736)]:
            family = [
                r
                for r in results
                if r["period"] == period and r["analysis"] == analysis
            ]
            assert len(family) == n
            adjusted = multipletests(
                [r["raw_p"] if r["status"] == "COMPUTED" else 1.0 for r in family],
                method="fdr_bh",
            )[1]
            for r, q in zip(family, adjusted):
                r["BH_family_size"] = n
                r["BH_q"] = float(q) if r["status"] == "COMPUTED" else ""
                r["BH_significant"] = bool(r["status"] == "COMPUTED" and q < 0.05)
            hit = [r for r in family if r["BH_significant"]]
            computed = [r for r in family if r["status"] == "COMPUTED"]
            forward = {r["model_id"] for r in hit if r["direction"] == "GH to HF"}
            reverse = {r["model_id"] for r in hit if r["direction"] == "HF to GH"}
            summaries.append(
                dict(
                    analysis=analysis,
                    period=period,
                    models=148,
                    planned_tests=n,
                    estimable_tests=len(computed),
                    non_estimable_tests=n - len(computed),
                    BH_significant_tests=len(hit),
                    significant_GH_to_HF=sum(r["direction"] == "GH to HF" for r in hit),
                    significant_HF_to_GH=sum(r["direction"] == "HF to GH" for r in hit),
                    models_with_estimable_tests=len({r["model_id"] for r in computed}),
                    models_with_significant_tests=len(forward | reverse),
                    significant_GH_to_HF_models=len(forward),
                    significant_HF_to_GH_models=len(reverse),
                    models_with_both_directions=len(forward & reverse),
                    significant_tests_passing_all_screens=sum(
                        r["all_screens_passed"] for r in hit
                    ),
                )
            )
    write_csv(out / "All_10064_Tests.csv", results)
    write_csv(
        out / "Total_Commit_Tests_592.csv",
        [r for r in results if r["analysis"] == "Total commits"],
    )
    write_csv(
        out / "Macro_Category_Tests_9472.csv",
        [r for r in results if r["analysis"] == "Macro categories"],
    )
    write_csv(
        out / "All_BH_Significant_Tests.csv",
        [r for r in results if r["BH_significant"]],
        list(dict.fromkeys(k for r in results for k in r)),
    )
    write_csv(out / "Series_Stationarity_Checks.csv", checks)
    write_csv(out / "Analysis_Overview.csv", summaries)
    grouped = defaultdict(list)
    for r in results:
        grouped[
            r["analysis"],
            r["period"],
            r["source_platform"],
            r["source_category"],
            r["target_platform"],
            r["target_category"],
        ].append(r)
    frequencies = []
    for key, rows in grouped.items():
        hits = [r for r in rows if r["BH_significant"]]
        estimable = sum(r["status"] == "COMPUTED" for r in rows)
        frequencies.append(
            dict(
                analysis=key[0],
                period=key[1],
                source_platform=key[2],
                source_category=key[3],
                target_platform=key[4],
                target_category=key[5],
                planned_tests=len(rows),
                estimable_tests=estimable,
                significant_tests=len(hits),
                distinct_models=len({r["model_id"] for r in hits}),
                significant_fraction_of_estimable=(
                    len(hits) / estimable if estimable else ""
                ),
                significant_tests_passing_all_screens=sum(
                    r["all_screens_passed"] for r in hits
                ),
                model_ids="; ".join(sorted({r["model_id"] for r in hits})),
            )
        )
    frequencies.sort(
        key=lambda r: (
            r["analysis"],
            r["period"],
            -r["significant_tests"],
            r["source_category"],
            r["target_category"],
            r["source_platform"],
        )
    )
    write_csv(out / "Category_Combination_Frequencies.csv", frequencies)
    reasons = []
    for summary in summaries:
        rows = [
            r
            for r in results
            if r["analysis"] == summary["analysis"]
            and r["period"] == summary["period"]
            and r["status"] != "COMPUTED"
        ]
        for reason, count in Counter(r["reason"] for r in rows).items():
            reasons.append(
                dict(
                    analysis=summary["analysis"],
                    period=summary["period"],
                    reason=reason,
                    tests=count,
                )
            )
    write_csv(out / "Nonestimable_Test_Reasons.csv", reasons)
    (out / "Summary.json").write_text(
        json.dumps(
            dict(
                overview=summaries,
                unique_repository_commits=len(seen),
                model_linked_commits=linked_count,
                total_commit_statistics_reused_and_verified=592,
                models_with_selected_windows=sum(
                    r["selected_window_available"] for r in eligibility
                ),

            ),
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summaries, indent=2), flush=True)


if __name__ == "__main__":
    main()
