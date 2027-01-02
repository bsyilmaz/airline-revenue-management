from airline_rm.bench_estimators import estimator_markdown, run_unconstrain


def test_small_run_ranks_naive_averaging_last_under_heavy_censoring() -> None:
    report = run_unconstrain(datasets=60)
    heavy = {r.estimator: r for r in report.rows if r.mean_limit == 14}
    assert heavy["Average of sales"].bias < -5
    assert abs(heavy["Exposure"].bias) < 1
    assert estimator_markdown(report).count("\n| ") == 1 + len(report.rows)
