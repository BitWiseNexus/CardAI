"""
Pydantic schemas for the CardAI application.
Covers the scraper/agent output (CreditCard), the API boundary (ChatRequest),
and the multi-region search agent (Region, SearchQuery).

Missing-data policy
───────────────────
Numeric card facts are `None` when the source did not state them, never 0.
A 0 annual fee means "this card is genuinely free"; `None` means "we don't
know". Conflating the two made the bot advertise fee-charging cards as free,
so every optional numeric here is `float | None` and the extraction layer is
forbidden from inventing zeros.
"""

from __future__ import annotations

import math
import re
from enum import Enum
from typing import Annotated, Any

from pydantic import BaseModel, BeforeValidator, Field, field_validator, model_validator


# ---------------------------------------------------------------------------
# Region
# ---------------------------------------------------------------------------

class Region(str, Enum):
    US = "US"
    IN = "IN"


CURRENCY_FOR_REGION: dict[Region, str] = {Region.US: "USD", Region.IN: "INR"}

# Lounge-visit columns are plain INTEGERs in Postgres, but "unlimited domestic
# lounge access" is a real and heavily marketed benefit. -1 encodes it so we
# don't need a parallel text column; format_context_for_prompt renders it.
UNLIMITED = -1

_MISSING_TOKENS = {
    "", "n/a", "na", "none", "null", "nil", "unknown", "not specified",
    "not mentioned", "not disclosed", "not available", "-", "--", "tbd", "?",
}

_UNLIMITED_TOKENS = ("unlimited", "complimentary unlimited", "infinite")

# 1,00,000 / 1,00,000.50 / ₹2,500 / Rs. 500 / $95 / 5k / 2.5 lakh / 1 crore
_AMOUNT_RE = re.compile(
    r"(-?\d[\d,]*(?:\.\d+)?)\s*(k|lakh|lakhs|lac|lacs|l|crore|crores|cr)?\b",
    re.IGNORECASE,
)

_MULTIPLIERS: dict[str, float] = {
    "k": 1_000, "lakh": 100_000, "lakhs": 100_000, "lac": 100_000,
    "lacs": 100_000, "l": 100_000, "crore": 10_000_000,
    "crores": 10_000_000, "cr": 10_000_000,
}


def parse_amount(value: Any) -> float | None:
    """
    Best-effort numeric coercion for LLM output.

    Handles currency symbols, thousands separators, the Indian lakh/crore
    scale, and the many ways a model spells "I don't know". Returns None for
    anything that isn't a usable number — never a silent 0.
    """
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return None if math.isnan(value) or math.isinf(value) else float(value)
    if not isinstance(value, str):
        return None

    text = value.strip().lower()
    if text in _MISSING_TOKENS:
        return None
    if any(tok in text for tok in ("free", "waived", "nil charges")) and not any(c.isdigit() for c in text):
        return 0.0

    match = _AMOUNT_RE.search(text.replace("₹", "").replace("$", "").replace("rs.", "").replace("rs", ""))
    if not match:
        return None
    try:
        number = float(match.group(1).replace(",", ""))
    except ValueError:
        return None
    suffix = (match.group(2) or "").lower()
    return number * _MULTIPLIERS.get(suffix, 1.0)


def _optional_amount(value: Any) -> float | None:
    """
    BeforeValidator: coerce to a non-negative float, or None if unknown.

    A negative amount is nonsense from a scraper, and clamping it to 0 would
    assert the card is free — the exact failure mode this whole policy exists
    to prevent. Unknown is the only safe reading.
    """
    parsed = parse_amount(value)
    if parsed is None or parsed < 0:
        return None
    return parsed


def _optional_visits(value: Any) -> int | None:
    """Lounge-visit counts: int, UNLIMITED (-1) for 'unlimited', else None."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, str):
        low = value.strip().lower()
        if low in _MISSING_TOKENS:
            return None
        if any(tok in low for tok in _UNLIMITED_TOKENS):
            return UNLIMITED
    parsed = parse_amount(value)
    if parsed is None:
        return None
    return UNLIMITED if parsed < 0 else int(parsed)


def _optional_text(value: Any) -> str | None:
    """Collapse whitespace; map the model's 'no value' spellings to None."""
    if value is None:
        return None
    if not isinstance(value, str):
        value = str(value)
    cleaned = re.sub(r"\s+", " ", value).strip()
    return None if cleaned.lower() in _MISSING_TOKENS else cleaned


_TRUE_TOKENS = {"yes", "y", "true", "1", "available", "included", "complimentary"}


def _flag(value: Any) -> bool:
    """
    Coerce a boolean-ish field, treating unknown as False.

    Models emit `null` for flags that don't apply — `fuel_surcharge_waiver` on
    a US card, say. A strict bool rejected the whole card over it, and an
    entire 20-card US extraction was discarded for exactly this reason. For a
    benefit flag, "not stated" and "not offered" are the same answer, so unlike
    the numeric fields there's nothing lost by defaulting to False.
    """
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    if isinstance(value, str):
        return value.strip().lower() in _TRUE_TOKENS
    if isinstance(value, (int, float)):
        return bool(value)
    return False


def _multiplier(value: Any) -> float:
    """Reward multipliers default to 1.0 — 'no bonus category' really is 1x."""
    parsed = parse_amount(value)
    if parsed is None or parsed <= 0:
        return 1.0
    return parsed


OptionalAmount = Annotated[float | None, BeforeValidator(_optional_amount)]
OptionalVisits = Annotated[int | None, BeforeValidator(_optional_visits)]
OptionalText = Annotated[str | None, BeforeValidator(_optional_text)]
Multiplier = Annotated[float, BeforeValidator(_multiplier)]
Flag = Annotated[bool, BeforeValidator(_flag)]

CREDIT_TIERS = ("Excellent", "Good", "Fair", "Poor")


# ---------------------------------------------------------------------------
# Scraper / ETL / Agent schemas
# ---------------------------------------------------------------------------

class RewardMultipliers(BaseModel):
    """Points / cash-back multipliers per spend category."""
    travel: Multiplier = Field(default=1.0, description="Multiplier on travel spend (e.g. 3x = 3.0)")
    dining: Multiplier = Field(default=1.0, description="Multiplier on dining spend")
    groceries: Multiplier = Field(default=1.0, description="Multiplier on grocery spend")
    gas: Multiplier = Field(default=1.0, description="Multiplier on gas/fuel spend")
    online_shopping: Multiplier = Field(default=1.0, description="Multiplier on online purchases")
    other: Multiplier = Field(default=1.0, description="Multiplier on all other spend")
    # India-specific categories
    fuel: Multiplier = Field(default=1.0, description="Multiplier on fuel spend (fuel surcharge waiver category)")
    utilities: Multiplier = Field(default=1.0, description="Multiplier on utility bill payments")
    emi_transactions: Multiplier = Field(default=1.0, description="Multiplier on EMI transactions")


class CreditCard(BaseModel):
    """
    Canonical data model for a single credit card.
    Scalar fields go to PostgreSQL; the embedding text goes to FAISS.

    Every numeric fact is optional: None means "the source didn't say".
    """
    name: str = Field(..., min_length=2, description="Full marketing name of the card")
    issuer: str = Field(..., min_length=2, description="Issuing bank (e.g. Chase, Amex, HDFC, Axis)")
    annual_fee: OptionalAmount = Field(
        default=None, description="Annual fee in the card's currency; None if not stated"
    )
    regular_apr_low: OptionalAmount = Field(default=None, description="Lowest ongoing APR (%)")
    regular_apr_high: OptionalAmount = Field(default=None, description="Highest ongoing APR (%)")
    signup_bonus: OptionalText = Field(default=None, description="Human-readable signup bonus description")
    signup_bonus_value_usd: OptionalAmount = Field(
        default=None, description="Estimated USD value of the signup bonus (US cards only)"
    )
    signup_bonus_value_local: OptionalAmount = Field(
        default=None, description="Estimated value of the signup bonus in the card's own currency"
    )
    reward_multipliers: RewardMultipliers = Field(default_factory=RewardMultipliers)
    lounge_access: Flag = Field(default=False, description="Airport lounge access included")
    foreign_transaction_fee: OptionalAmount = Field(
        default=None, description="Foreign transaction fee as a percentage"
    )
    credit_score_required: OptionalText = Field(
        default=None, description="Minimum credit tier (Excellent / Good / Fair / Poor)"
    )
    source_url: str = Field(..., description="URL the card data came from")
    description: str = Field(
        ..., min_length=10, description="Rich qualitative description for vector embedding"
    )

    # --- multi-region fields ---
    region: Region = Field(default=Region.US, description="Market the card is issued in")
    currency: str = Field(default="USD", description='"USD" or "INR"')
    reward_type: OptionalText = Field(default=None, description='"cashback" | "points" | "miles"')
    reward_rate_description: OptionalText = Field(
        default=None, description='e.g. "5 reward points per ₹150"'
    )
    fuel_surcharge_waiver: Flag = Field(default=False, description="Fuel surcharge waiver (India)")
    domestic_lounge_access: OptionalVisits = Field(
        default=None, description="Free domestic lounge visits per quarter (-1 = unlimited)"
    )
    international_lounge_access: OptionalVisits = Field(
        default=None, description="Free international lounge visits per year (-1 = unlimited)"
    )
    milestone_benefits: OptionalText = Field(
        default=None, description='e.g. "₹1000 voucher on ₹1L annual spend"'
    )
    joining_fee: OptionalAmount = Field(default=None, description="One-time joining fee")

    @field_validator("name", "issuer", mode="before")
    @classmethod
    def _clean_identity(cls, v: Any) -> Any:
        return re.sub(r"\s+", " ", str(v)).strip() if v is not None else v

    @field_validator("credit_score_required", mode="after")
    @classmethod
    def _normalise_tier(cls, v: str | None) -> str | None:
        """
        The DB has a CHECK constraint on this column. An off-vocabulary value
        (e.g. "750+") used to fail the whole upsert batch, so map it to the
        nearest tier and fall back to None rather than rejecting the card.
        """
        if v is None:
            return None
        low = v.strip().lower()
        for tier in CREDIT_TIERS:
            if tier.lower() in low:
                return tier
        score = parse_amount(low)
        if score is not None and score > 300:  # a raw credit score like "740+"
            if score >= 750:
                return "Excellent"
            if score >= 700:
                return "Good"
            if score >= 650:
                return "Fair"
            return "Poor"
        return None

    @model_validator(mode="after")
    def _coherence(self) -> "CreditCard":
        # Currency must follow the region — the extractor sometimes disagrees
        # with itself and downstream formatting picks the wrong symbol.
        expected = CURRENCY_FOR_REGION[self.region]
        if (self.currency or "").upper() != expected:
            self.currency = expected

        # An APR range the wrong way round is a formatting slip, not bad data
        if self.regular_apr_low is not None and self.regular_apr_high is not None:
            if self.regular_apr_high < self.regular_apr_low:
                self.regular_apr_low, self.regular_apr_high = (
                    self.regular_apr_high, self.regular_apr_low,
                )
        elif self.regular_apr_high is not None and self.regular_apr_low is None:
            self.regular_apr_low = self.regular_apr_high

        # A card offering lounge visits obviously has lounge access
        visits = (self.domestic_lounge_access, self.international_lounge_access)
        if any(v is not None and v != 0 for v in visits):
            self.lounge_access = True

        # US cards don't quote a separate joining fee; Indian cards quote both
        if self.region == Region.US:
            self.joining_fee = None
        else:
            # The extractor reports INR amounts in the *_usd field constantly,
            # which then rendered as "$5,000" on an Indian card. Any figure on
            # an IN card is local currency, full stop.
            if self.signup_bonus_value_local is None:
                self.signup_bonus_value_local = self.signup_bonus_value_usd
            self.signup_bonus_value_usd = None
        return self


class ScraperResult(BaseModel):
    """Wrapper returned by a single scraper run."""
    url: str
    cards: list[CreditCard]
    errors: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Search agent schemas
# ---------------------------------------------------------------------------

class SearchQuery(BaseModel):
    """What the chat pipeline hands to the web search agent."""
    raw_query: str = Field(..., description="The user's message, unchanged")
    region: Region = Field(default=Region.US)
    card_type_hint: str | None = Field(
        default=None, description='"travel" | "cashback" | "dining" | "fuel" | "lifestyle" | "business"'
    )
    numeric_filters: dict = Field(
        default_factory=dict,
        description='Extracted constraints, e.g. {"annual_fee": {"op": "lte", "val": 5000}}',
    )


# ---------------------------------------------------------------------------
# API boundary schemas
# ---------------------------------------------------------------------------

class ChatMessage(BaseModel):
    role: str = Field(..., pattern="^(user|assistant|system)$")
    content: str


class ChatRequest(BaseModel):
    """Payload sent by the frontend to POST /api/chat."""
    messages: list[ChatMessage] = Field(..., min_length=1)
    session_id: str | None = Field(default=None, description="Optional session identifier for memory")
    region: str | None = Field(
        default=None,
        pattern="^(US|IN|BOTH)$",
        description="Region selected in the UI; overrides auto-detection unless BOTH",
    )


class RouterDecision(BaseModel):
    """Internal schema — what the intent router decides to do."""
    mode: str = Field(..., pattern="^(sql|vector|hybrid)$")
    sql_filter: str | None = Field(default=None, description="WHERE clause fragment if mode includes sql")
    semantic_query: str | None = Field(default=None, description="Cleaned semantic query for FAISS if mode includes vector")
    raw_intent: str = Field(..., description="The user's last message, unchanged")
    region: Region = Field(default=Region.US, description="Detected market for this query")
    region_locked: bool = Field(
        default=False,
        description="True when the region was stated outright (message or selector), "
                    "so SQL is hard-filtered to it rather than merely biased",
    )
    card_type: str | None = Field(default=None, description="Detected card category hint")
    order_by: str | None = Field(default=None, description="Column to sort SQL results by")
    order_desc: bool = Field(default=False, description="Sort direction for order_by")
    is_card_query: bool = Field(
        default=True,
        description="False for chit-chat/follow-ups that shouldn't trigger a web search",
    )
