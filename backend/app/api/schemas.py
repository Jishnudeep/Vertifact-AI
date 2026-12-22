from typing import List, Dict, Optional, Literal
from pydantic import BaseModel, Field, AliasChoices

class VerifyRequest(BaseModel):
    input: str = Field(..., max_length=10000, description="The claim text to verify", validation_alias=AliasChoices("input", "text"))
    input_type: Literal["text", "url", "image"] = Field(default="text", description="Type of input provided")

class TrustScoreModel(BaseModel):
    c_total: float = Field(..., ge=0.0, le=1.0)
    s_fact: float = Field(..., ge=0.0, le=1.0)
    b_ling: float = Field(..., ge=0.0, le=1.0)
    v_consensus: float = Field(..., ge=0.0, le=1.0)
    v_refute: float = Field(default=0.0, ge=0.0, le=1.0)
    weights: Dict[str, float]
    raw_c_total: Optional[float] = None
    cap_rule: Optional[Literal["false_verdict", "disputed", "partial_analysis", "low_evidence"]] = None

class ConfidenceModel(BaseModel):
    level: Literal["high", "medium", "low", "insufficient"]
    warnings: List[str] = Field(default_factory=list)
    verdict_found: bool = Field(default=False)
    evidence_status: Literal["fact_checked", "disputed", "corroborated", "unverified"] = "unverified"

class LinguisticProfileModel(BaseModel):
    clickbait_syntax: float
    emotional_framing: float
    sensationalism: float
    informational_density: float

class SourceCitationModel(BaseModel):
    url: Optional[str] = None
    title: Optional[str] = None
    publisher: str
    rating: Optional[str] = None
    bias_label: str
    type: Literal["fact_check", "corroborating"]
    stance: Optional[Literal["supports", "refutes", "neutral"]] = None
    found_by: Optional[Literal["factcheck", "crossref"]] = None

class AgentStatusModel(BaseModel):
    name: Literal["factcheck", "crossref", "linguistic"]
    status: Literal["ok", "degraded"]
    duration_ms: Optional[int] = None
    error_code: Optional[str] = None

class VerifyResponse(BaseModel):
    id: Optional[str] = None
    claim: str
    trust_score: TrustScoreModel
    confidence: ConfidenceModel
    linguistic_profile: LinguisticProfileModel
    sources: List[SourceCitationModel]
    processing_time_ms: int
    cached: bool = False
    search_suggestions_html: Optional[str] = None
    agents: List[AgentStatusModel] = Field(default_factory=list)
    created_at: Optional[str] = None

class UrlVerifyResponse(VerifyResponse):
    """POST /api/verify with input_type "url": `claim` is the scraped headline."""
    source_url: Optional[str] = None
    scrape_degraded: bool = False


class ImageVerifyResponse(VerifyResponse):
    """POST /api/verify/image: `claim` is the cleaned OCR text."""
    ocr_extracted_text: str
    ocr_confidence: float = Field(..., ge=0.0, le=1.0)


class ConfirmHeadlineResponse(BaseModel):
    error: str = "Confirm headline"
    code: Literal["confirm_headline"] = "confirm_headline"
    detail: str
    suggested_claim: str
    source_domain: str


class ErrorResponse(BaseModel):
    error: str
    code: Literal["invalid_input", "non_verifiable_claim", "request_validation", "rate_limited", "all_agents_failed"]
    detail: Optional[str] = None

class RecentResultModel(BaseModel):
    id: str
    claim: str
    c_total: float
    evidence_status: Literal["fact_checked", "disputed", "corroborated", "unverified"] = "unverified"
    confidence_level: Literal["high", "medium", "low", "insufficient"]
    created_at: str


