from pathlib import Path

import pandas as pd
import pytest

from src.item_cf import build_session_item_matrix, fit_item_cf
from src.popularity import fit_popularity
from src.train import ModelArtifacts

@pytest.fixture
def train_data() -> pd.DataFrame:
    return pd.DataFrame({
        "session_id": [1, 1, 1, 2, 2, 3, 3, 4, 4],
        "itemid": [10, 20, 10, 10, 20, 10, 30, 30, 40],
    })


@pytest.fixture
def tiny_model(train_data: pd.DataFrame) -> ModelArtifacts:
    matrix, catalog = build_session_item_matrix(train_data)

    neighbors = fit_item_cf(
        matrix,
        n_neighbors=2,
        batch_size=2,
    )

    popularity = fit_popularity(train_data)

    return {
        "catalog": catalog,
        "neighbors": neighbors,
        "popularity": popularity,
        "recent_n": 5,
    }


@pytest.fixture
def events_file(tmp_path: Path) -> Path:
    file_path = tmp_path / "events.csv"

    file_path.write_text(
        "timestamp,visitorid,event,itemid,transactionid\n"
        "300000,1,view,20,\n"
        "0,1,view,10,\n"
        "120000,1,addtocart,10,\n"
        "180000,1,transaction,10,123\n"
        "4500000,2,view,30,\n"
        "4800000,2,view,30,\n"
        "4800000,3,view,10,\n"
        "5100000,3,view,20,\n"
        "5400000,3,view,10,\n"
        "5460000,4,view,20,\n"
        "5700000,4,view,999,\n"
        "6000000,5,view,40,\n",
        encoding="utf-8",
    )

    return file_path