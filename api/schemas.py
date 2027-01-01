from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

ItemId = Annotated[int, Field(strict=True, ge=0)]


class RecommendationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    item_ids: list[ItemId] = Field(
        description="Product IDs in chronological browsing order",
        examples=[[123, 456, 789]]
    )

    top_k: int = Field(
        default=20,
        strict=True,
        ge=1,
        le=100,
        description="Number of requested recommendations"
    )


class RecommendationResponse(BaseModel):
    recommendations: list[int]


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"