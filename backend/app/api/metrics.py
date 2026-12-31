"""Metrics endpoint for retrieval analytics and observability."""

from fastapi import APIRouter
from pydantic import BaseModel, Field

from app.services.observability_service import ObservabilityService

router = APIRouter()


class MetricsResponse(BaseModel):
    """Response model for metrics endpoint."""

    total_queries: int = Field(default=0, description="Total number of queries")
    avg_latency_ms: float = Field(default=0.0, description="Average latency in milliseconds")
    avg_similarity: float = Field(default=0.0, description="Average embedding similarity of the best chunk")
    successful_answers: int = Field(default=0, description="Number of successful answers")
    refused_answers: int = Field(default=0, description="Number of \"I don't know\" replies")
    failed_answers: int = Field(default=0, description="Number of failed answers")
    success_rate: float = Field(default=0.0, description="Success rate percentage")
    top_retrieval_method: str = Field(default="N/A", description="Most used retrieval method")
    avg_retrieved_chunks: float = Field(default=0.0, description="Average chunks retrieved per query")
    avg_citations: float = Field(default=0.0, description="Average citations per query")
    retrieval_methods: dict = Field(default_factory=dict, description="Breakdown of retrieval methods used")


@router.get("/metrics", response_model=MetricsResponse, tags=["analytics"])
async def get_metrics() -> MetricsResponse:
    """Get aggregated retrieval metrics and analytics.

    Returns metrics calculated from all tracked queries including:
    - total queries processed
    - average latency
    - average embedding similarity
    - success rates
    - retrieval method distribution
    - citation statistics
    """
    metrics = ObservabilityService.get_metrics()
    return MetricsResponse(**metrics)
