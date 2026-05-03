import pytest

from tessera.metrics import pass_at_k, pass_hat_k, reliability


def test_edges():
    assert pass_at_k(5, 0, 1) == 0.0
    assert pass_at_k(5, 5, 3) == 1.0
    assert pass_hat_k(5, 5, 5) == 1.0
    assert pass_hat_k(5, 4, 5) == 0.0
    assert pass_at_k(4, 1, 4) == 1.0


def test_k_one_is_the_success_rate():
    assert pass_at_k(10, 3, 1) == pytest.approx(0.3)
    assert pass_hat_k(10, 3, 1) == pytest.approx(0.3)


def test_known_values():
    # 2 of 4 tries pass
    assert pass_at_k(4, 2, 2) == pytest.approx(1 - 1 / 6)
    assert pass_hat_k(4, 2, 2) == pytest.approx(1 / 6)


@pytest.mark.parametrize(("n", "c", "k"), [(0, 0, 1), (3, 4, 1), (3, 1, 4), (3, 1, 0)])
def test_bad_input(n, c, k):
    with pytest.raises(ValueError):
        pass_at_k(n, c, k)


def test_reliability_over_tasks():
    tries = {
        "refund": [True, True, True, True],
        "cancel": [True, False, True, False],
        "rebook": [False, False],
    }
    table = reliability(tries, ks=(1, 2, 4))
    assert table[1]["pass@k"] == pytest.approx((1 + 0.5 + 0) / 3)
    assert table[2]["pass^k"] == pytest.approx((1 + 1 / 6 + 0) / 3)
    # rebook only has two tries so it drops out at k=4
    assert table[4]["tasks"] == 2
    assert table[4]["pass^k"] == pytest.approx(0.5)
    assert reliability([[True]], ks=(2,)) == {}


def test_report_groups_by_task():
    from tessera.runner import Report, SampleResult

    rows = [("a", 1.0), ("a", 0.4), ("b", 1.0), ("b", 1.0), ("a", None)]
    report = Report(
        samples=[
            SampleResult(id=str(i), score=score, metadata={"task": task})
            for i, (task, score) in enumerate(rows)
        ]
    )
    table = report.reliability(ks=(1, 2))
    assert table[1]["pass@k"] == pytest.approx((1 / 3 + 1) / 2)
    assert table[2]["pass^k"] == pytest.approx((0 + 1) / 2)
    with pytest.raises(ValueError, match="no 'seed'"):
        report.reliability("seed")
