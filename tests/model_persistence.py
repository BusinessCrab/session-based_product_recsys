from pathlib import Path

import joblib
import pytest

from src.item_cf import recommend_item_cf
from src.train import (
    ModelArtifacts,
    train_model,
    save_model,
    load_model
)


def test_save_model(
    tiny_model: ModelArtifacts,
    tmp_path: Path,
) -> None:
    model_path = tmp_path / "artifacts" / "model.joblib"

    save_model(tiny_model, model_path)

    assert model_path.is_file()
    assert model_path.stat().st_size > 0


def test_load_model(
    tiny_model: ModelArtifacts,
    tmp_path: Path,
) -> None:
    model_path = tmp_path / "model.joblib"

    save_model(tiny_model, model_path)
    loaded = load_model(model_path)

    assert loaded["catalog"].equals(tiny_model["catalog"])

    assert loaded["popularity"].equals(
        tiny_model["popularity"]
    )

    assert loaded["recent_n"] == tiny_model["recent_n"]

    difference = loaded["neighbors"] - tiny_model["neighbors"]

    assert difference.nnz == 0


@pytest.mark.parametrize(
    "item_ids",
    [
        [10],
        [10, 40],
        [999],
        [],
    ],
)
def test_prediction_consistency(
    tiny_model: ModelArtifacts,
    tmp_path: Path,
    item_ids: list[int],
) -> None:
    model_path = tmp_path / "model.joblib"

    save_model(tiny_model, model_path)
    loaded = load_model(model_path)

    original_recs = recommend_item_cf(
        item_ids=item_ids,
        top_k=3,
        **tiny_model,
    )

    loaded_recs = recommend_item_cf(
        item_ids=item_ids,
        top_k=3,
        **loaded,
    )

    assert original_recs == loaded_recs


def test_missing_model_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_model(tmp_path / "missing.joblib")


def test_invalid_model_structure(tmp_path: Path) -> None:
    model_path = tmp_path / "invalid.joblib"

    joblib.dump({"invalid_key": 123}, model_path)

    with pytest.raises(ValueError):
        load_model(model_path)


def test_catalog_matrix_mismatch(
    tiny_model: ModelArtifacts,
    tmp_path: Path,
) -> None:
    model_path = tmp_path / "invalid.joblib"

    tiny_model["catalog"] = tiny_model["catalog"][:2]

    save_model(tiny_model, model_path)

    with pytest.raises(ValueError):
        load_model(model_path)


def test_training_pipeline(events_file: Path) -> None:
    model = train_model(
        data_path=events_file,
        n_neighbors=2,
        batch_size=2,
    )

    assert set(model["catalog"]) == {10, 20}
    assert model["neighbors"].shape == (2, 2)

    assert 999 not in model["catalog"]
    assert 999 not in model["popularity"].index