import numpy as np
import pandas as pd
import pytest
from scipy.sparse import isspmatrix_csr

from src.item_cf import (
    build_session_item_matrix,
    fit_item_cf,
    recommend_item_cf
)
from src.popularity import fit_popularity, recommend_popular
from src.train import ModelArtifacts

def test_fit_popularity(train_data: pd.DataFrame) -> None:
    popularity = fit_popularity(train_data)

    assert popularity.to_dict() == {
        10: 3,
        20: 2,
        30: 2,
        40: 1,
    }


def test_popularity_ranking(train_data: pd.DataFrame) -> None:
    popularity = fit_popularity(train_data)

    recommendations = recommend_popular(popularity, top_k=3)

    assert recommendations == [10, 20, 30]


def test_popularity_empty_training_data() -> None:
    with pytest.raises(ValueError):
        fit_popularity(pd.DataFrame())


@pytest.mark.parametrize("top_k", [0, -1, -10])
def test_popularity_invalid_top_k(
    train_data: pd.DataFrame,
    top_k: int,
) -> None:
    popularity = fit_popularity(train_data)

    with pytest.raises(ValueError):
        recommend_popular(popularity, top_k=top_k)


def test_build_session_item_matrix(
    train_data: pd.DataFrame,
) -> None:
    matrix, catalog = build_session_item_matrix(train_data)

    assert isspmatrix_csr(matrix)
    assert matrix.shape == (4, 4)
    assert matrix.nnz == 8
    assert catalog.tolist() == [10, 20, 30, 40]

    assert np.all(matrix.data == 1)


def test_empty_interaction_matrix() -> None:
    with pytest.raises(ValueError):
        build_session_item_matrix(pd.DataFrame())


def test_cosine_similarity(tiny_model: ModelArtifacts) -> None:
    neighbors = tiny_model["neighbors"]

    assert neighbors[0, 1] == pytest.approx(
        2 / np.sqrt(6), rel=1e-5
    )

    assert neighbors[0, 2] == pytest.approx(
        1 / np.sqrt(6), rel=1e-5
    )

    assert neighbors[2, 3] == pytest.approx(
        1 / np.sqrt(2), rel=1e-5
    )

    assert neighbors[0, 3] == 0


def test_no_self_similarity(tiny_model: ModelArtifacts) -> None:
    neighbors = tiny_model["neighbors"]

    assert np.all(neighbors.diagonal() == 0)


def test_neighbor_limit(train_data: pd.DataFrame) -> None:
    matrix, _ = build_session_item_matrix(train_data)

    neighbors = fit_item_cf(
        matrix,
        n_neighbors=1,
        batch_size=2,
    )

    neighbor_counts = np.diff(neighbors.indptr)

    assert np.all(neighbor_counts == 1)
    assert neighbors[0, 1] > 0
    assert neighbors[0, 2] == 0


@pytest.mark.parametrize(
    "n_neighbors, batch_size",
    [
        (0, 2),
        (-1, 2),
        (2, 0),
        (2, -1),
    ],
)
def test_invalid_training_parameters(
    train_data: pd.DataFrame,
    n_neighbors: int,
    batch_size: int,
) -> None:
    matrix, _ = build_session_item_matrix(train_data)

    with pytest.raises(ValueError):
        fit_item_cf(matrix, n_neighbors, batch_size)


def test_single_item_recommendation(
    tiny_model: ModelArtifacts,
) -> None:
    recommendations = recommend_item_cf(
        item_ids=[10],
        top_k=2,
        **tiny_model,
    )

    assert recommendations == [20, 30]


def test_score_aggregation(tiny_model: ModelArtifacts) -> None:
    recommendations = recommend_item_cf(
        item_ids=[10, 40],
        top_k=2,
        **tiny_model,
    )

    assert recommendations == [30, 20]


@pytest.mark.parametrize(
    "item_ids",
    [
        [],
        [999],
        [999, 888],
    ],
)
def test_popularity_fallback(
    tiny_model: ModelArtifacts,
    item_ids: list[int],
) -> None:
    recommendations = recommend_item_cf(
        item_ids=item_ids,
        top_k=3,
        **tiny_model,
    )

    assert recommendations == [10, 20, 30]


def test_mixed_known_and_unknown_items(
    tiny_model: ModelArtifacts,
) -> None:
    recommendations = recommend_item_cf(
        item_ids=[999, 10],
        top_k=2,
        **tiny_model,
    )

    assert recommendations == [20, 30]


def test_no_duplicate_recommendations(
    tiny_model: ModelArtifacts,
) -> None:
    recommendations = recommend_item_cf(
        item_ids=[10, 20, 30],
        top_k=4,
        **tiny_model,
    )

    assert len(recommendations) == 4
    assert len(recommendations) == len(set(recommendations))


def test_partial_fallback(tiny_model: ModelArtifacts) -> None:
    recommendations = recommend_item_cf(
        item_ids=[40],
        top_k=3,
        **tiny_model,
    )

    assert recommendations == [30, 10, 20]


def test_consecutive_duplicates(
    tiny_model: ModelArtifacts,
) -> None:
    original = recommend_item_cf(
        item_ids=[10, 40],
        top_k=2,
        **tiny_model,
    )

    repeated = recommend_item_cf(
        item_ids=[10, 10, 40],
        top_k=2,
        **tiny_model,
    )

    assert original == repeated


def test_previously_viewed_products_allowed(
    tiny_model: ModelArtifacts,
) -> None:
    recommendations = recommend_item_cf(
        item_ids=[10, 20],
        top_k=2,
        **tiny_model,
    )

    assert 10 in recommendations


def test_recent_items_limit(tiny_model: ModelArtifacts) -> None:
    tiny_model["recent_n"] = 1

    recommendations = recommend_item_cf(
        item_ids=[10, 20, 40],
        top_k=1,
        **tiny_model,
    )

    assert recommendations == [30]


def test_top_k_exceeds_catalog_size(
    tiny_model: ModelArtifacts,
) -> None:
    recommendations = recommend_item_cf(
        item_ids=[10],
        top_k=100,
        **tiny_model,
    )

    assert len(recommendations) == 4
    assert set(recommendations) == {10, 20, 30, 40}


@pytest.mark.parametrize("top_k", [0, -1])
def test_invalid_cf_top_k(
    tiny_model: ModelArtifacts,
    top_k: int,
) -> None:
    with pytest.raises(ValueError):
        recommend_item_cf(
            item_ids=[10],
            top_k=top_k,
            **tiny_model,
        )


def test_invalid_recent_n(tiny_model: ModelArtifacts) -> None:
    tiny_model["recent_n"] = 0

    with pytest.raises(ValueError):
        recommend_item_cf(
            item_ids=[10],
            **tiny_model,
        )