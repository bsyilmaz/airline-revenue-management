from airline_rm.bench_loop import fly, loop_markdown, run_loop
from airline_rm.control.emsr_policy import EMSRbPolicy
from airline_rm.demand.choice import BuyDown
from airline_rm.demand.latent import departure_rng
from airline_rm.demand.reference import s1_single_leg
from airline_rm.sim.engine import simulate
from airline_rm.sim.engine_fast import simulate_thresholds


def test_departures_match_the_fast_engine_and_exposure_is_plausible() -> None:
    scenario = s1_single_leg(1.2)
    policy = EMSRbPolicy(scenario, 20)
    needed = policy.seats_needed(scenario)
    run = simulate_thresholds(scenario, "p", policy, n_departures=20, seed=5)
    for d in range(20):
        revenue, sales, share = fly(scenario, needed, departure_rng(5, d, 0))
        assert revenue == run.revenue[d]
        assert sales.sum() == run.seats_sold[d]
        assert ((share >= 0) & (share <= 1)).all()
        assert (share[sales > 0] > 0).all()


def test_small_run() -> None:
    report = run_loop(seed=1, histories=4, cycles=3)
    assert {r.cycle for r in report.rows} == {1, 2, 3}
    assert loop_markdown(report).count("\n| ") == 1 + len(report.rows)


def test_flexible_customers_match_the_buy_down_choice_model() -> None:
    scenario = s1_single_leg(1.2)
    policy = EMSRbPolicy(scenario, 20)
    needed = policy.seats_needed(scenario)
    run = simulate(scenario, {"p": policy}, n_departures=15, seed=5, choice=BuyDown(scenario))
    for d in range(15):
        revenue, sales, _ = fly(scenario, needed, departure_rng(5, d, 0), flexible_share=1.0)
        assert revenue == run.revenue[d]
        assert sales.sum() == run.seats_sold[d]
