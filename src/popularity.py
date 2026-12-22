import pandas as pd
from typing import List

# calculate product popularity and construct the ranking
def fit_popularity(train:pd.DataFrame) -> pd.Series:
    if train.empty:
        raise ValueError("Training data cannot be empty")

    popularity = (
        train.groupby("itemid", sort=True)["session_id"] # group by product
        .nunique() # count unique sessions
        .sort_values(ascending=False, kind="stable") # sort products
        .rename("session_count") # rename it
    )

    return popularity

# retrieve the first K products from the ranking
def recommend_popular(
    popularity: pd.Series,
    top_k: int = 20
) -> List[int]:
    if top_k <= 0:
        raise ValueError("top_k must be positive")

    return popularity.index[:top_k].tolist()