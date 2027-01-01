import pandas as pd
import pytest

from src.evaluation import (
    get_target_rank,
    recall_at_k,
    mrr_at_k,
    catalog_coverage,
    evaluate_model
)


@pytest.mark.parametrize(
    "target, k, expected_rank",
    [
        (10, 5, 1),
        (30, 5, 3),
        (50, 5, 5),
        (50, 3, 0),
        (999, 5, 0),
    ],
)
def test_get_target_rank(
    target: int,
    k: int,
    expected_rank: int,
) -> None:
    recommendations = [10, 20, 30, 40, 50]

    rank = get_target_rank(recommendations, target, k)

    assert rank == expected_rank


def test_empty_recommendations() -> None:
    assert get_target_rank([], 10) == 0


def test_recall_at_k() -> None:
    ranks = pd.Series([2, 0, 1, 0])

    result = recall_at_k(ranks, k=5)

    assert result == pytest.approx(0.5)


def test_mrr_at_k() -> None:
    ranks = pd.Series([2, 0, 1, 0])

    result = mrr_at_k(ranks, k=5)

    assert result == pytest.approx(0.375)


def test_metrics_perfect_predictions() -> None:
    ranks = pd.Series([1, 1, 1, 1])

    assert recall_at_k(ranks) == 1.0
    assert mrr_at_k(ranks) == 1.0


def test_metrics_all_misses() -> None:
    ranks = pd.Series([0, 0, 0, 0])

    assert recall_at_k(ranks) == 0.0
    assert mrr_at_k(ranks) == 0.0


def test_metrics_cutoff() -> None:
    ranks = pd.Series([1, 20, 21, 0])

    assert recall_at_k(ranks, k=20) == pytest.approx(0.5)
    assert mrr_at_k(ranks, k=20) == pytest.approx(0.2625)


def test_catalog_coverage() -> None:
    recommended_items = {10, 20, 30, 40, 50}

    result = catalog_coverage(
        recommended_items,
        catalog_size=10,
    )

    assert result == pytest.approx(0.5)


def test_empty_catalog_coverage() -> None:
    assert catalog_coverage(set(), catalog_size=10) == 0.0


def test_invalid_catalog_size() -> None:
    with pytest.raises(ValueError):
        catalog_coverage({10, 20}, catalog_size=0)


@pytest.mark.parametrize("metric", [recall_at_k, mrr_at_k])
def test_empty_ranks(metric) -> None:
    with pytest.raises(ValueError):
        metric(pd.Series(dtype=int))


@pytest.mark.parametrize("metric", [recall_at_k, mrr_at_k])
def test_invalid_metric_k(metric) -> None:
    with pytest.raises(ValueError):
        metric(pd.Series([1, 2, 3]), k=0)