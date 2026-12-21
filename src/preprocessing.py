from collections.abc import Hashable, Mapping
from pathlib import Path
from typing import cast, Tuple

import pandas as pd


# load the required csv columns
def load_events(file_path: Path) -> pd.DataFrame:
    columns = ["timestamp", "visitorid", "event", "itemid"]
    dtypes: Mapping[Hashable, str] = {
        "timestamp": "int64",
        "visitorid": "int32",
        "event": "category", # event types contain very few distinct string values
        "itemid": "int32"
    }

    events = pd.read_csv(
        file_path,
        usecols=columns,
        dtype=dtypes
    )

    return cast(pd.DataFrame, events)

# filter, convert and sort interactions
def prepare_views(events: pd.DataFrame) -> pd.DataFrame:
    # select product views
    views = events.loc[
        events["event"] == "view",
        ["visitorid", "itemid", "timestamp"]
    ].copy()

    # convert timestamps
    views["timestamp"] = pd.to_datetime(
        views["timestamp"],
        unit="ms",
        utc=True
    )

    # sort interactions by vistorid and timestamp
    views["_row_order"] = range(len(views))
    views = (
        views.sort_values(["visitorid", "timestamp", "_row_order"])
        .drop(columns="_row_order")
        .reset_index(drop=True) # prevent pandas from inserting the previous index as an additional column
    )

    return views

# assign unique session identifiers
def create_sessions(
    views: pd.DataFrame,
    timeout_minutes: int = 30 # TODO: should choose the most profitable param
) -> pd.DataFrame:
    if timeout_minutes <= 0:
        raise ValueError("Session timeout must be positive.")

    sessions = views.copy()

    # calculate inactivity
    time_diff = sessions.groupby(
        "visitorid", sort=False
    )["timestamp"].diff()

    # identify session boundaries
    timeout = pd.Timedelta(minutes=timeout_minutes)
    new_session = time_diff.isna() | (time_diff > timeout)

    # generate session identifiers
    sessions["session_id"] = new_session.cumsum()

    # preserve session boundaries
    sessions["session_end"] = sessions.groupby(
        "session_id", sort=False
    )["timestamp"].transform("max")

    return sessions

# remove consecutive repeated views
def collapse_consecutive_views(sessions: pd.DataFrame):
    # retrieve the previous product
    previous_item = sessions.groupby(
        "session_id", sort=False
    )["itemid"].shift(1)

    # filter consecutive duplicates
    keep_mask = previous_item.isna() | (
        sessions["itemid"] != previous_item
    )
    return sessions.loc[keep_mask].reset_index(drop=True)

# train_test_split
def split_sessions(
    sessions: pd.DataFrame,
    train_fraction: float = 0.8
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    if not 0 < train_fraction < 1:
        raise ValueError("Train fraction must be between 0 and 1.")

    if sessions.empty:
        raise ValueError("Sessions DataFrame cannot be empty.")

    min_time = sessions["timestamp"].min()
    max_time = sessions["session_end"].max()

    if min_time == max_time:
        raise ValueError("Observation period must be positive.")

    split_time = min_time + (max_time - min_time) * train_fraction

    # calculate session start by assigning the earliest timestamp
    # of each session to every corresponding interaction
    session_start = sessions.groupby(
        "session_id", sort=False
    )["timestamp"].transform("min")

    # select training session (every interation must occur before
    # the boundary)
    train = sessions.loc[
        sessions["session_end"] < split_time
    ].copy()

    # select test sessions (every interaction must occur at
    # or after the boundary)
    test = sessions.loc[
        session_start >= split_time
    ].copy()

    return train, test, split_time

# generate next-item prediction examples from test sessions
def create_test_examples(test: pd.DataFrame) -> pd.DataFrame:
    session_lengths = test.groupby(
        "session_id", sort=False
    )["itemid"].transform("size")

    eligible = test.loc[session_lengths >= 2]

    sequences = eligible.groupby(
        "session_id", sort=False
    )["itemid"].agg(list)

    examples = [
        (session_id, items[:-1], items[-1])
        for session_id, items in sequences.items()
    ]

    return pd.DataFrame(
        examples,
        columns=["session_id", "input_items", "target_item"]
    )