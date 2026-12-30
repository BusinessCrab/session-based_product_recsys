from pathlib import Path
from time import perf_counter
from typing import TypedDict

import joblib
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn import neighbors

from src.preprocessing import (
    load_events,
    prepare_views,
    create_sessions,
    collapse_consecutive_views,
    split_sessions
)

from src.popularity import fit_popularity
from src.item_cf import build_session_item_matrix, fit_item_cf

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "data" / "raw" / "events.csv"

MODEL_PATH = PROJECT_ROOT / "artifacts" / "recommender.joblib"

class ModelArtifacts(TypedDict):
    catalog: pd.Index
    neighbors: csr_matrix
    popularity: pd.Series
    recent_n: int

# save trained recommendations artifacts to disk
def save_model(
    model: ModelArtifacts,
    file_path: Path = MODEL_PATH
) -> None:
    file_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(
        model,
        file_path,
        compress=3
    )

# load trained recommendation artifacts from disk
def load_model(
    file_path: Path = MODEL_PATH
) -> ModelArtifacts:
    if not file_path.is_file():
        raise FileNotFoundError(
            f"Model artifacts not found: {file_path}"
        )

    model: ModelArtifacts = joblib.load(file_path)

    required_keys = {
        "catalog",
        "neighbors",
        "popularity",
        "recent_n"
    }

    if not isinstance(model, dict) or not required_keys.issubset(model):
        raise ValueError(f"Invalid model artifact structure")

    n_items = len(model["catalog"])

    if model["neighbors"].shape != (n_items, n_items):
        raise ValueError("Catalog and similarity matrix mismatch")

    if model["recent_n"] <= 0:
        raise ValueError("Invalid recent_n parameter")

    return model

# execute the recommendation model training pipeline
def train_model(
    data_path: Path = DATA_PATH,
    timeout_minutes: int = 30,
    train_fraction: float = 0.8,
    n_neighbors: int = 50,
    batch_size: int = 512,
    recent_n: int = 5
) -> ModelArtifacts:
    if recent_n <= 0:
        raise ValueError("recent_n must be positive")

    print("Loading events...")
    events = load_events(data_path)

    print("Preparing product views...")
    views = prepare_views(events)

    print("Creating sessions...")
    sessions = create_sessions(
        views,
        timeout_minutes=timeout_minutes
    )

    processed = collapse_consecutive_views(sessions)

    print("Splitting sessions...")
    train, _, split_time = split_sessions(
        processed,
        train_fraction=train_fraction
    )

    print(f"Split timestamp: {split_time}")
    print(f"Training interactions: {len(train):,}")

    print("Training popularity model...")
    popularity = fit_popularity(train)

    print("Building interaction matrix...")
    matrix, catalog = build_session_item_matrix(train)

    print(f"Matrix shape: {matrix.shape}")

    print("Calculate nearest neighbors...")
    neighbors = fit_item_cf(
        matrix,
        n_neighbors=n_neighbors,
        batch_size=batch_size
    )

    return {
        "catalog": catalog,
        "neighbors": neighbors,
        "popularity": popularity,
        "recent_n": recent_n
    }


    # train and save the recommendation model
def main() -> None:
    start_time = perf_counter()

    model = train_model()

    print("Saving model...")
    save_model(model)

    elapsed_time = perf_counter() - start_time

    model_size = MODEL_PATH.stat().st_size / 1024**2

    print(f"Model saved to: {MODEL_PATH}")
    print(f"Model size: {model_size:.2f} MB")
    print(f"Total training time: {elapsed_time:.2f} seconds")

if __name__ == "__main__":
    main()