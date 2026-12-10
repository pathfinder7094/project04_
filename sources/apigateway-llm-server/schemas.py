"""Request models for contracts/openapi-contract.yaml."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

Phase = Literal["10min", "3min", "voice", "event"]


class PrefetchRequest(BaseModel):
    """Zero-PII: any field besides poi_name and poi_category (profile, purpose, free-text instruction...) is rejected with 422."""

    model_config = ConfigDict(extra="forbid")
    poi_name: str = Field(min_length=1)
    poi_category: str | None = None  # v2.2.0: a place-index categories[].key; unknown keys are ignored, not 422


class DestinationMatch(BaseModel):
    """Contract DestinationMatch, as the prefetch returned it; no other field."""

    model_config = ConfigDict(extra="forbid")
    rule: Literal["entity", "category", "none"]
    entity: str | None = None
    poi_category: str | None = None
    index_version: int | None = None


class QaRequest(BaseModel):
    """POST /api/v1/qa (OpenAPI v2.0.0): a de-identified query only; any other field is rejected with 422.
    match (v2.4.0): a suggestion's prefetch match; the gateway checks it against the current place index (qa.service)."""

    model_config = ConfigDict(extra="forbid")
    query: str = Field(min_length=1)
    question: str | None = Field(default=None, min_length=1)  # v2.8.0: a follow-up's current words; query is searched, this judges scope and evidence
    poi_category: str | None = None
    domain_tag: Literal["finance_legal_proc", "legal_statute", "corporate_dart"] | None = None
    top_k: int = Field(default=3, ge=1, le=10)
    match: DestinationMatch | None = None
    match_origin: Literal["suggestion", "direct"] = "suggestion"  # v2.7.0: where the question with `match` came from (ignored without a match)


class RouteRequest(BaseModel):
    start_name: str = Field(min_length=1)
    end_name: str = Field(min_length=1)
    session_id: str = "default-session"


class FallbackRequest(BaseModel):
    phase: Phase
    context: list[str]
    delivered_summaries: list[str] = Field(default_factory=list)
    voice_query: str | None = None


class ClientEvent(BaseModel):
    trace_id: str
    session_id: str = "default-session"
    event_type: str
    stage: str = "LOCATION_DETECTION"
    status: Literal["WAITING", "PROCESSING", "COMPLETED", "FAILED", "SKIPPED"] = "COMPLETED"
    source: Literal["LOCAL", "OPENAPI"] = "LOCAL"
    input: dict[str, Any] = Field(default_factory=dict)
    output: dict[str, Any] = Field(default_factory=dict)
    duration_ms: float = 0.0
    metadata: dict[str, Any] = Field(default_factory=dict)
    # contract v2.5.0: an app stage as a span; tracing.Store.app_span keeps only allowed names and keys
    span_id: str | None = Field(None, pattern=r"^[0-9a-f]{16}$")
    parent_span_id: str | None = Field(None, pattern=r"^[0-9a-f]{16}$")
    name: str | None = Field(None, max_length=64)
    start_ms: int | None = None
    end_ms: int | None = None
    attributes: dict[str, Any] = Field(default_factory=dict)
    sensitivity: dict[str, Any] = Field(default_factory=dict)  # accepted; the gateway marks location and time keys itself
    payload: dict[str, Any] | None = None
