from pathlib import Path

import pandas as pd
import pytest

from src.preprocessing import (
    load_events,
    prepare_views,
    create_sessions,
    collapse_consecutive_views,
    split_sessions,
    create_test_examples
)

def test_load_events_success(events_file: Path) -> None:
    events = load_events(events_file)

    assert isinstance(events, pd.DataFrame)
    assert events.shape == (12, 4)
    assert "transactionid" not in events.columns

    assert list(events.columns) == [
        "timestamp",
        "visitorid",
        "event",
        "itemid",
    ]


def test_load_events_dtypes(events_file: Path) -> None:
    events = load_events(events_file)

    assert events["timestamp"].dtype == "int64"
    assert events["visitorid"].dtype == "int32"
    assert events["itemid"].dtype == "int32"
    assert events["event"].dtype == "category"


def test_load_events_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_events(tmp_path / "missing.csv")


def test_prepare_views(events_file: Path) -> None:
    events = load_events(events_file)
    views = prepare_views(events)

    assert len(views) == 10
    assert "event" not in views.columns
    assert views["visitorid"].is_monotonic_increasing

    assert views["itemid"].iloc[:2].tolist() == [10, 20]

    assert views["timestamp"].iloc[1] == pd.Timestamp(
        "1970-01-01 00:05:00",
        tz="UTC",
    )


def test_create_sessions() -> None:
    views = pd.DataFrame({
        "visitorid": [1, 1, 1, 1, 2],
        "itemid": [10, 20, 30, 40, 50],
        "timestamp": pd.to_datetime([
            "2025-01-01 10:00",
            "2025-01-01 10:10",
            "2025-01-01 10:40",
            "2025-01-01 11:11",
            "2025-01-01 11:11",
        ], utc=True),
    })

    sessions = create_sessions(views)

    assert sessions["session_id"].tolist() == [1, 1, 1, 2, 3]
    assert sessions["session_id"].nunique() == 3


@pytest.mark.parametrize("timeout", [0, -1, -30])
def test_invalid_session_timeout(
    timeout: int,
    events_file: Path,
) -> None:
    views = prepare_views(load_events(events_file))

    with pytest.raises(ValueError):
        create_sessions(views, timeout_minutes=timeout)


def test_collapse_consecutive_views() -> None:
    sessions = pd.DataFrame({
        "session_id": [1, 1, 1, 1, 1, 2, 2],
        "itemid": [10, 10, 20, 20, 10, 10, 10],
    })

    result = collapse_consecutive_views(sessions)

    assert result["itemid"].tolist() == [10, 20, 10, 10]
    assert result["session_id"].tolist() == [1, 1, 1, 2]


def test_temporal_split(events_file: Path) -> None:
    events = load_events(events_file)
    views = prepare_views(events)
    sessions = create_sessions(views)
    processed = collapse_consecutive_views(sessions)

    train, test, split_time = split_sessions(processed)

    assert split_time == pd.Timestamp(
        "1970-01-01 01:20:00",
        tz="UTC",
    )

    assert set(train["session_id"]) == {1}
    assert set(test["session_id"]) == {3, 4, 5}

    assert train["session_end"].max() < split_time
    assert test["timestamp"].min() >= split_time

    assert set(train["session_id"]).isdisjoint(
        set(test["session_id"])
    )


@pytest.mark.parametrize("fraction", [0, 1, -0.5, 1.5])
def test_invalid_train_fraction(fraction: float) -> None:
    with pytest.raises(ValueError, match="fraction"):
        split_sessions(
            pd.DataFrame({"session_id": [1]}),
            train_fraction=fraction,
        )


def test_create_test_examples() -> None:
    test_data = pd.DataFrame({
        "session_id": [1, 1, 1, 2, 2, 3],
        "itemid": [10, 20, 10, 30, 999, 40],
    })

    examples = create_test_examples(test_data)

    assert len(examples) == 2

    assert examples.iloc[0]["input_items"] == [10, 20]
    assert examples.iloc[0]["target_item"] == 10

    assert examples.iloc[1]["input_items"] == [30]
    assert examples.iloc[1]["target_item"] == 999