from collections.abc import Callable

import pandas as pd

# return the one-based target rank or zero if missing
def get_target_rank(
    recommendation: list[int],
    target_item: int,
    k: int = 20
) -> int:
    if k <= 0:
        raise ValueError("k must be positive")

    try:
        return recommendation.index(target_item, 0, k) + 1
    except ValueError:
        return 0

# calculate recall@k for single-target evaluation
def recall_at_k(
    ranks: pd.Series,
    k: int = 20
) -> float:
    if ranks.empty or k <= 0:
        raise ValueError("Ranks must be non-empty and k positive")

    return float(ranks.between(1, k).mean())

# calculate mean reciprocal rank at k
def mrr_at_k(
    ranks: pd.Series,
    k: int = 20
) -> float:
    if ranks.empty or k <= 0:
        raise ValueError("Ranks must be non-empty and k positive")

    valid_ranks = ranks[ranks.between(1, k)]

    reciprocal_sum = (1 / valid_ranks).sum()

    return float(reciprocal_sum / len(ranks))

# calculate catalog coverage from unique recommended items
def catalog_coverage(
    recommended_items: set[int],
    catalog_size: int
) -> float:
    if catalog_size <= 0:
        raise ValueError("Catalog size must be positive")

    return len(recommended_items) / catalog_size

# evaluate recommendations overall and by session length
def evaluate_model(
    examples: pd.DataFrame,
    recommend: Callable[[list[int]], list[int]],
    catalog: pd.Index,
    k: int = 20
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if examples.empty:
        raise ValueError("Evaluation examples cannot be empty")

    if k <= 0:
        raise ValueError("k must be positive")

    results = []

    recommend_items = {
        "Short": set(),
        "Long": set()
    }

    for row in examples.itertuples(index=False):
        input_items = row.input_items
        target_item = row.target_item

        group = "Short" if len(input_items) <= 2 else "Long"

        recommendations = recommend(input_items)[:k]

        if len(recommendations) != len(set(recommendations)):
            raise ValueError("Duplicate recommendation detected")

        rank = get_target_rank(
            recommendations,
            target_item,
            k
        )

        recommend_items[group].update(recommendations)

        results.append(
            (row.session_id, group, len(input_items), rank)
        )

    details = pd.DataFrame(
        results,
        columns=[
            "session_id",
            "group",
            "input_length",
            "rank"
        ]
    )

    recommend_items["All"] = (
        recommend_items["Short"] | recommend_items["Long"]
    )

    if not recommend_items["All"].issubset(catalog):
        raise ValueError("Recommendations outside training catalog.")

    summary = []

    for group in ["All", "Short", "Long"]:
        if group == "All":
            ranks = details["rank"]
        else:
            ranks = details.loc[
                details["group"] == group,
                "rank"
            ]

        if ranks.empty:
            continue

        summary.append({
            "Group": group,
            "Session": len(ranks),
            f"Recall@{k}": recall_at_k(ranks, k),
            f"MRR@{k}": mrr_at_k(ranks, k),
            f"Coverage@{k}": catalog_coverage(
                recommend_items[group],
                len(catalog)
            ),
        })

    return pd.DataFrame(summary).set_index("Group"), details