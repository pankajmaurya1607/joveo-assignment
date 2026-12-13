"""Pydantic schemas for structured inputs, intermediate extraction, and the Market Brief."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

ConfidenceLevel = Literal["High", "Medium", "Low"]
HiringOutlookLabel = Literal["Favourable", "Competitive", "Hard to fill"]
WorkMode = Literal["remote", "hybrid", "onsite", "unspecified"]
SalaryPeriod = Literal["annual", "monthly", "hourly", "unknown"]


class ParsedRequest(BaseModel):
    """Normalized representation of the user's hiring request."""

    role: str = Field(description="Primary job role or title requested.")
    location: str = Field(
        default="",
        description="Target city, state/region, country, or 'Remote'. Empty if unspecified.",
    )
    country_code: str = Field(
        default="us",
        description="ISO 3166-1 alpha-2 lowercase country code supported by Adzuna (e.g., us, in, gb, ca, au).",
    )
    seniority: str = Field(
        default="unspecified",
        description="Seniority level if stated (e.g., junior, mid, senior, lead, intern, unspecified).",
    )
    work_mode: WorkMode = Field(
        default="unspecified",
        description="Remote, hybrid, onsite, or unspecified.",
    )
    currency: str = Field(
        default="",
        description="Preferred 3-letter ISO currency code (e.g., USD, INR, GBP). Empty if inferred later.",
    )
    notes: str = Field(
        default="",
        description="Any extra user-provided constraints (industry, contract type, etc.).",
    )


class ClarityAssessment(BaseModel):
    """LLM decision determining whether Step 2 HITL clarification is needed."""

    parsed_request: ParsedRequest = Field(
        description="Best-effort structured extraction from the raw hiring request."
    )
    is_clear: bool = Field(
        description=(
            "True if role discipline and geographic scope are specific enough to run a targeted job search "
            "(e.g., 'Data Analyst, Bangalore'). False if fatally ambiguous (e.g., 'Engineer, Texas' or missing role/location)."
        )
    )
    ambiguity_reasons: list[str] = Field(
        default_factory=list,
        description="Short explanations of what is ambiguous when is_clear is False.",
    )
    clarifying_questions: list[str] = Field(
        default_factory=list,
        description="1 to 3 concise, targeted clarifying questions when is_clear is False. Empty when is_clear is True.",
    )
    default_assumptions: list[str] = Field(
        default_factory=list,
        description="Safe fallback assumptions if the user declines or answers vaguely.",
    )

    @field_validator("clarifying_questions")
    @classmethod
    def cap_questions(cls, v: list[str]) -> list[str]:
        """Ensure at most 3 clarifying questions are presented."""
        cleaned = [q.strip() for q in v if q and q.strip()]
        return cleaned[:3]


class ClarificationTurn(BaseModel):
    """Record of one question-and-answer pair from the HITL clarification pause."""

    question: str
    answer: str


class SearchPlan(BaseModel):
    """Search plan drafted before calling the jobs API."""

    title_variants: list[str] = Field(
        min_length=1,
        max_length=5,
        description="1 to 5 job title search queries (primary title + close synonyms).",
    )
    location: str = Field(
        default="",
        description="Target location string for Adzuna 'where' parameter (empty for country-wide).",
    )
    country_code: str = Field(
        default="us",
        description="2-letter lowercase Adzuna country code (e.g., us, in, gb, ca, au, de, fr, sg).",
    )
    max_days_old: int = Field(
        default=30,
        ge=1,
        le=180,
        description="Lookback window in days for posting recency.",
    )
    target_postings: int = Field(
        default=50,
        ge=10,
        le=250,
        description="Desired number of postings to gather across variants/pages.",
    )
    rationale: str = Field(
        default="",
        description="Brief explanation of why these title variants and geography were chosen.",
    )


class JobPosting(BaseModel):
    """Normalized raw job posting fetched from a public jobs API."""

    posting_id: str = Field(description="Unique ID from source API or deterministic hash.")
    title: str
    company: str = "Unknown"
    location: str = ""
    country_code: str = "us"
    created_at: str = ""
    description: str = ""
    salary_min: float | None = None
    salary_max: float | None = None
    salary_currency: str = ""
    salary_period: SalaryPeriod = "unknown"
    salary_is_predicted: bool = False
    contract_type: str = ""
    contract_time: str = ""
    redirect_url: str = ""
    source: str = "adzuna"
    search_query_used: str = ""


class PostingExtraction(BaseModel):
    """Structured semantic extraction produced per posting inside LLM batch analysis."""

    posting_id: str = Field(description="Exact posting_id from the input posting.")
    is_relevant: bool = Field(
        description="True if this posting meaningfully matches the target role/seniority/domain; False if off-target noise."
    )
    relevance_reason: str = Field(
        default="",
        description="Short 1-clause reason when marked irrelevant, or empty if relevant.",
    )
    skills: list[str] = Field(
        default_factory=list,
        description=(
            "Distinct canonical technical/domain skills mentioned in title/description "
            "(e.g. normalize 'Postgres' -> 'PostgreSQL', 'JS' -> 'JavaScript', 'K8s' -> 'Kubernetes'). "
            "List each skill at most ONCE per posting."
        ),
    )
    parsed_salary_min: float | None = Field(
        default=None,
        description="Numeric minimum salary extracted from description ONLY if missing from API fields, else null.",
    )
    parsed_salary_max: float | None = Field(
        default=None,
        description="Numeric maximum salary extracted from description ONLY if missing from API fields, else null.",
    )
    parsed_salary_period: SalaryPeriod = Field(
        default="unknown",
        description="Pay period ('annual', 'monthly', 'hourly', or 'unknown') inferred from posting salary/text.",
    )
    parsed_salary_currency: str = Field(
        default="",
        description="3-letter ISO currency code if explicitly clear in posting text/API, else empty.",
    )


class BatchExtractionResult(BaseModel):
    """Structured output wrapper for one batch of job postings."""

    extractions: list[PostingExtraction] = Field(
        description="One extraction item per posting in the batch, preserving exact posting_id."
    )


class EmployerCount(BaseModel):
    """Top hiring employer count."""

    company: str
    posting_count: int


class SkillCount(BaseModel):
    """Normalized skill count (counted at most once per relevant posting)."""

    skill: str
    posting_count: int
    share_pct: float


class RecencyBreakdown(BaseModel):
    """Age distribution of relevant postings."""

    last_7_days: int = 0
    last_14_days: int = 0
    last_30_days: int = 0
    older_or_unknown: int = 0


class MarketMetrics(BaseModel):
    """Deterministically aggregated quantitative metrics derived from real postings."""

    total_raw_fetched: int
    total_deduped: int
    relevant_postings: int
    filtered_out_irrelevant: int
    recency: RecencyBreakdown
    top_employers: list[EmployerCount] = Field(default_factory=list)

    target_currency: str
    target_period: Literal["annual"] = "annual"
    disclosed_salary_count: int
    salary_disclosure_pct: float
    predicted_salary_excluded_count: int = 0
    salary_min_observed: float | None = None
    salary_p25: float | None = None
    salary_median: float | None = None
    salary_p75: float | None = None
    salary_max_observed: float | None = None
    fx_assumptions: list[str] = Field(default_factory=list)

    top_skills: list[SkillCount] = Field(default_factory=list)

    volume_confidence: ConfidenceLevel
    compensation_confidence: ConfidenceLevel
    skills_confidence: ConfidenceLevel
    confidence_thresholds_note: str


class MarketInsight(BaseModel):
    """Single evidence-backed finding in the Market Brief."""

    category: Literal["demand", "compensation", "skills", "market_dynamics"]
    finding: str = Field(description="Specific, data-backed takeaway referencing exact metrics.")
    confidence: ConfidenceLevel = Field(description="High, Medium, or Low confidence tag.")
    postings_count: int = Field(
        ge=0,
        description="Exact number of real postings supporting this finding.",
    )


class MarketRecommendations(BaseModel):
    """Actionable guidance a Customer Success Manager can hand directly to the client."""

    suggested_job_title: str = Field(
        description="Recommended canonical job title to maximize qualified applicant flow."
    )
    salary_band: str = Field(
        description=(
            "Recommended pay band grounded in observed P25-P75/median in the target currency and period, "
            "or an explicit note if salary disclosure was too thin to recommend a tight band."
        )
    )
    top_skills_to_lead_with: list[str] = Field(
        min_length=1,
        max_length=8,
        description="Top skills from the analysed postings to feature prominently in the job description.",
    )


class HiringOutlook(BaseModel):
    """Single categorical hiring difficulty rating with one-line rationale."""

    rating: HiringOutlookLabel
    reason: str = Field(description="Concise one-line justification grounded in demand, pay, and competition.")


class RunNotes(BaseModel):
    """Transparency trail for the client and reviewers."""

    clarifying_questions_asked: list[ClarificationTurn] = Field(default_factory=list)
    postings_fetched_raw: int = 0
    postings_after_dedupe: int = 0
    postings_analysed_relevant: int = 0
    search_retries: int = 0
    broadening_steps: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)


class MarketBrief(BaseModel):
    """Final structured talent market brief (output as both JSON and Markdown)."""

    role: str
    location: str
    summary: str = Field(description="2-3 concise sentences summarizing the talent market for this role and location.")
    insights: list[MarketInsight] = Field(
        min_length=3,
        max_length=8,
        description="Key findings covering demand, compensation, and skills, each tagged with confidence and posting count.",
    )
    recommendations: MarketRecommendations
    hiring_outlook: HiringOutlook
    run_notes: RunNotes
