from airline_rm.control.partition import PartitionPolicy, expected_demand_partition
from airline_rm.demand.reference import s1_single_leg
from airline_rm.sim.engine import simulate


def test_seats_go_to_the_best_classes_first() -> None:
    limits = expected_demand_partition(s1_single_leg(1.2))
    assert limits == {"F1": 24, "F2": 36, "F3": 40, "F4": 0}


def test_no_class_exceeds_its_own_seats() -> None:
    scenario = s1_single_leg(1.5)
    policy = PartitionPolicy(scenario)
    result = simulate(scenario, {"p": policy}, n_departures=20, seed=1, keep_events=True)
    for log in result.events:
        for product, limit in policy.limits.items():
            assert sum(e.product_id == product for e in log) <= limit
