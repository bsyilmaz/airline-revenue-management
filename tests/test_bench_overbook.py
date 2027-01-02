from airline_rm.bench_overbook import overbook_markdown, rule_level, run_overbook, scenario_s5


def test_rule_overbooks_moderately() -> None:
    assert 101 <= rule_level(scenario_s5()) <= 112


def test_small_run_shows_the_trade_off() -> None:
    report = run_overbook(seed=1, departures=60)
    assert sum(r.chosen_by_rule for r in report.rows) == 1
    denied = [r.denied_per_10k for r in report.rows if r.policy == "EMSR-b"]
    empty = [r.empty_seats for r in report.rows if r.policy == "EMSR-b"]
    assert denied[0] == 0
    assert denied[-1] == max(denied)
    assert empty[-1] == min(empty)
    assert "(rule)" in overbook_markdown(report)
