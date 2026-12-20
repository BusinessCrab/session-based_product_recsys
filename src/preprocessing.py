from collections.abc import Hashable, Mapping
from pathlib import Path
from typing import cast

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