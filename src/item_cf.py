from collections import defaultdict
from typing import Any
from itertools import groupby

import numpy as np
import pandas as pd
from numpy import dtype, ndarray
from pandas import Index
from scipy.sparse import csr_matrix, vstack, csr_array
from sklearn.preprocessing import normalize

from src.popularity import recommend_popular

# construct the binary interaction matrix
def build_session_item_matrix(
    train: pd.DataFrame
) -> tuple[csr_matrix[Any], ndarray[tuple[Any, ...], dtype[Any]] | Index]:
    if train.empty:
        raise ValueError("Training data cannot be empty")

    pairs = train[
        ["session_id", "itemid"]
    ].drop_duplicates()

    session_indices, session_ids = pd.factorize(
        pairs["session_id"],
        sort=False
    )

    item_indices, item_ids = pd.factorize(
        pairs["itemid"],
        sort=True
    )

    values = np.ones(len(pairs), dtype=np.float32)

    matrix = csr_matrix(
        (values, (session_indices, item_indices)),
        shape=(len(session_ids), len(item_ids))
    )

    return matrix, item_ids


def fit_item_cf(
    matrix: csr_matrix,
    n_neighbors: int = 50,
    batch_size: int = 512
) -> csr_array[Any, tuple[int, int]]:
    if n_neighbors <= 0:
        raise ValueError("n_neighbors must be positive")

    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    item_vectors = normalize(
        matrix.T.tocsr(),
        norm="l2",
        axis=1
    )

    transposed = item_vectors.T.tocsr()
    n_items = item_vectors.shape[0]

    blocks = []

    for start in range(0, n_items, batch_size):
        end = min(start + batch_size, n_items)

        similarities = item_vectors[start:end] @ transposed

        similarities.setdiag(0, k=start)
        similarities.eliminate_zeros()

        row_sizes = np.diff(similarities.indptr)

        for row in np.flatnonzero(row_sizes > n_neighbors):
            left = similarities.indptr[row]
            right = similarities.indptr[row + 1]

            scores = similarities.data[left:right]
            indices = similarities.indices[left:right]

            order = np.lexsort((indices, -scores))

            scores[order[n_neighbors:]] = 0

        similarities.eliminate_zeros()

        blocks.append(similarities)

    return vstack(blocks, format="csr")


def recommend_item_cf(
    item_ids: list[int],
    catalog: pd.Index,
    neighbors: csr_matrix,
    popularity: pd.Series,
    top_k: int = 20,
    recent_n: int = 5
) -> list[int]:
    if top_k <= 0:
        raise ValueError("top_k must be positive")

    if recent_n <= 0:
        raise ValueError("recent_n must be positive")

    scores: dict[int, float] = defaultdict(float)

    session_items = [
        item_id for item_id, _ in groupby(item_ids)
    ]
    recent_items = session_items[-recent_n:]
    item_indices = catalog.get_indexer(recent_items)

    for item_index in item_indices:
        if item_index == -1:
            continue

        left = neighbors.indptr[item_index]
        right = neighbors.indptr[item_index + 1]

        candidate_indices = neighbors.indices[left:right]
        similarities = neighbors.data[left:right]

        for candidate_index, similarity in zip(
            candidate_indices, similarities
        ):
            candidate_id = int(catalog[candidate_index])
            scores[candidate_id] += float(similarity)

    if not scores:
        return recommend_popular(popularity, top_k)

    ranked_items = sorted(
        scores,
        key=lambda item: (-scores[item], item)
    )

    recommendations = ranked_items[:top_k]

    if len(recommendations) < top_k:
        popular_items = recommend_popular(popularity, top_k)

        for item in popular_items:
            if item not in scores:
                recommendations.append(item)

            if len(recommendations) == top_k:
                break

    return recommendations