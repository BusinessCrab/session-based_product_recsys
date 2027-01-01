from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request

from api.schemas import (
    HealthResponse,
    RecommendationRequest,
    RecommendationResponse
)
from src.item_cf import recommend_item_cf
from src.train import ModelArtifacts, load_model

# load recommendation artifacts during application startup
@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    app.state.model = load_model()

    try:
        yield
    finally:
        del app.state.model


app = FastAPI(
    title="Session-Based Product Recommendation",
    description="Product recommendation using Item-to-Item Collaborative Filtering",
    version="1.0.0",
    lifespan=lifespan
)


# check application availability
@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["Health"]
)
def health() -> HealthResponse:
    return HealthResponse()


# generate recommendations for the current browsing session
@app.post(
    "/recommend",
    response_model=RecommendationResponse,
    tags=["Recommendation"]
)
def recommend(
    payload: RecommendationRequest,
    request: Request
) -> RecommendationResponse:
    model: ModelArtifacts = request.app.state.model

    recommendations = recommend_item_cf(
        item_ids=payload.item_ids,
        top_k=payload.top_k,
        **model
    )

    return RecommendationResponse(
        recommendations=recommendations
    )