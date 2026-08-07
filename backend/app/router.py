"""
Hybrid RAG Router — intent classification and dual-retrieval orchestration.

Intent classification is done LOCALLY with regex — zero LLM API calls.

Router logic:
  "sql"    → query contains numeric comparisons or boolean flags only
  "vector" → query contains only qualitative/lifestyle preferences
  "hybrid" → query contains both, or is ambiguous (default safe choice)

The numeric parsing is deliberately bilingual: "under ₹5,000", "below 2 lakh"
and "under $100" all have to produce a filter. Only recognising `$\\d+` meant
every rupee constraint from Indian users was silently dropped.
"""

from __future__ import annotations

import asyncio
import functools
import logging
import re
from typing import Any

from app import db, vector_store
from app.models import UNLIMITED, Region, RouterDecision

log = logging.getLogger("router")


# ---------------------------------------------------------------------------
# Shared regex fragments
# ---------------------------------------------------------------------------

# ₹2,500 | Rs. 500 | $95 | 5k | 2.5 lakh | 1 crore | 10000
_CURRENCY = r"(?:₹|rs\.?|inr|\$|usd)?\s*"
_SCALE = r"(k|lakhs?|lacs?|l|crores?|cr)?"
_AMOUNT = rf"{_CURRENCY}(\d[\d,]*(?:\.\d+)?)\s*{_SCALE}"

_SCALE_FACTORS: dict[str, float] = {
    "k": 1_000, "lakh": 100_000, "lakhs": 100_000, "lac": 100_000,
    "lacs": 100_000, "l": 100_000, "crore": 10_000_000,
    "crores": 10_000_000, "cr": 10_000_000,
}

_LTE_WORDS = (
    r"under|below|less\s+than|lesser\s+than|lower\s+than|cheaper\s+than|within|"
    r"up\s?to|at\s+most|max(?:imum)?|no\s+more\s+than|not\s+more\s+than|<=?"
)
_GTE_WORDS = (
    r"over|above|more\s+than|greater\s+than|higher\s+than|at\s+least|"
    r"min(?:imum)?|starting\s+(?:at|from)|>=?"
)

# "under ₹5000" and "₹5000 or less" are the same constraint
_COMPARATORS: list[tuple[str, str]] = [
    (rf"\b(?:{_LTE_WORDS})\s*{_AMOUNT}", "lte"),
    (rf"\b(?:{_GTE_WORDS})\s*{_AMOUNT}", "gte"),
    (rf"{_AMOUNT}\s*(?:or\s+(?:less|lower|below)|and\s+under)\b", "lte"),
    (rf"{_AMOUNT}\s*(?:or\s+(?:more|higher|above)|and\s+(?:over|above))\b", "gte"),
]

# Which column an amount refers to, looked up in the text around the match
_FIELD_KEYWORDS: list[tuple[str, str]] = [
    (r"joining\s+fee|join\s+fee|membership\s+fee|first\s+year\s+fee", "joining_fee"),
    (r"annual\s+fee|yearly\s+fee|renewal\s+fee", "annual_fee"),
    (r"\bapr\b|interest\s+rate", "regular_apr_low"),
    (r"bonus|welcome\s+(?:offer|benefit)", "signup_bonus_value_usd"),
    (r"foreign\s+transaction|forex\s+markup|markup\s+fee", "foreign_transaction_fee"),
    (r"\bfee\b|\bcost\b|\bcharge", "annual_fee"),
]

_FIELD_WINDOW = 45  # characters either side of an amount to search for a keyword


# ---------------------------------------------------------------------------
# Local rule-based intent classifier (no LLM, no API call)
# ---------------------------------------------------------------------------

_SQL_PATTERNS = [
    rf"\b(?:{_LTE_WORDS})\s*{_AMOUNT}",
    rf"\b(?:{_GTE_WORDS})\s*{_AMOUNT}",
    r"(?:₹|rs\.?|\$)\s*\d",                # any explicit currency amount
    r"\b\d+(?:\.\d+)?\s*%",                # any percentage
    r"\b(?:no|zero|nil)\s+(?:annual|joining|membership)\s+fee\b",
    r"\bno\s+foreign\s+transaction\b",
    r"\bfree\s+card\b|\blifetime\s+free\b|\bltf\b",
    r"\blounge\s+access\b",
    r"\bapr\b",
    r"\bannual\s+fee\b|\bjoining\s+fee\b",
    r"\binterest\s+rate\b",
    r"\bfuel\s+surcharge\s+waiver\b",
]

_VECTOR_PATTERNS = [
    r"\bbest\s+for\b", r"\bgood\s+for\b", r"\bideal\s+for\b",
    r"\brecommend\b", r"\bsuggest\b", r"\bwhich\s+card\b",
    r"\bluxury\b", r"\bpremium\b", r"\bperks?\b", r"\blifestyle\b",
    r"\btravel(l?er|ling)?\b", r"\bdining\b", r"\brestaurant\b",
    r"\bgroceries?\b", r"\bgas\s+station\b", r"\bcashback\b",
    r"\breward(s|ing)?\b", r"\bpoints?\b", r"\bmiles?\b",
    r"\bbusiness\b", r"\bstudent\b", r"\bcompare\b", r"\bvs\.?\b",
]

# Does this message have anything to do with credit cards at all? Used to keep
# "hi", "thanks" and pronoun-only follow-ups from firing a paid web search.
_CARD_DOMAIN_PATTERNS = [
    r"\bcards?\b", r"\bcredit\b", r"\bdebit\b", r"\bvisa\b", r"\bmastercard\b",
    r"\brupay\b", r"\bamex\b", r"\bdiners\b", r"\bissuer\b", r"\bbank\b",
    r"\bfees?\b", r"\bapr\b", r"\binterest\b", r"\breward", r"\bcashback\b",
    r"\bcash\s*back\b", r"\bpoints?\b", r"\bmiles?\b", r"\blounge\b",
    r"\bbonus\b", r"\bwelcome\s+offer\b", r"\bmilestone\b", r"\bltf\b",
    r"\bannual\b", r"\bjoining\b", r"\bemi\b", r"\bforex\b", r"\bsurcharge\b",
    r"\btravel\b", r"\bdining\b", r"\bfuel\b", r"\bpetrol\b", r"\bgroceries\b",
    r"\bshopping\b", r"\bspend", r"\bcredit\s+limit\b", r"\bcredit\s+score\b",
    r"\brecommend\b", r"\bsuggest\b", r"\bcompare\b", r"\bbest\b",
    r"\bhdfc\b", r"\bicici\b", r"\bsbi\b", r"\baxis\b", r"\bkotak\b",
    r"\bindusind\b", r"\bidfc\b", r"\brbl\b", r"\bchase\b", r"\bciti\b",
    r"\bcapital\s+one\b", r"\bdiscover\b", r"\bwells\s+fargo\b",
]

_CHITCHAT_ONLY = re.compile(
    r"^\W*(hi|hey|hello|yo|thanks?|thank\s+you|ty|ok(?:ay)?|cool|nice|great|"
    r"got\s+it|sure|yes|yeah|no|nope|bye|goodbye|good\s+(?:morning|evening))\W*$",
    re.IGNORECASE,
)

_INDIA_PATTERNS = [
    r'\bindia\b', r'\bindian\b', r'\binr\b', r'\brupees?\b', r'₹', r'\brs\.?\b',
    r'\bhdfc\b', r'\bicici\b', r'\bsbi\b', r'\baxis\b', r'\bkotak\b',
    r'\byes\s+bank\b', r'\bindusind\b', r'\bau\s+bank\b', r'\brupay\b',
    r'\bidfc\b', r'\brbl\b', r'\bbob\b', r'\bbank\s+of\s+baroda\b',
    r'\bamex\s+india\b', r'\bciti\s+india\b',
    r'\bregalia\b', r'\bmagnus\b', r'\batlas\b', r'\bmillenia\b', r'\binfinia\b',
    r'\bsapphiro\b', r'\brubyx\b', r'\bsimplyclick\b', r'\bmoneyback\b',
    r'\bemeralde\b', r'\bcoral\b', r'\bswiggy\b', r'\bzomato\b',
    r'\breward\s+points?\b',
    r'\bfuel\s+surcharge\b', r'\bpetrol\b', r'\bdiesel\b',
    r'\blounge.*india\b', r'\bdomestic\s+lounge\b',
    r'\bmilestone\b', r'\bjoin(?:ing)?\s+fee\b',
    r'\bltf\b', r'\blifetime\s+free\b', r'\blakh\b', r'\bcrore\b',
]

_US_PATTERNS = [
    r'\busa?\b', r'\bunited\s+states\b', r'\bamerican?\b',
    r'\bchase\b', r'\bamex\b', r'\bamerican\s+express\b',
    r'\bciti(?:bank)?\b', r'\bcapital\s+one\b',
    r'\bwells\s+fargo\b', r'\bdiscover\b', r'\bbilt\b', r'\bsofi\b',
    r'\bsapphire\b', r'\bfreedom\b', r'\bventure\b', r'\bautograph\b',
    r'\bquicksilver\b', r'\bplatinum\s+card\b',
    r'\bcash\s*back\b', r'\bmiles\b', r'\bdollars?\b', r'\$',
    r'\bpriority\s+pass\b', r'\bapr\b', r'\bfico\b',
]

# Ordered most-specific first, but selection is by match count so a query
# mentioning both "lifetime free" and "travel" resolves on evidence rather
# than on whichever pattern happens to sit higher in the list.
_CARD_TYPE_PATTERNS: list[tuple[str, list[str]]] = [
    ('no_fee',    [r'\bno\s+annual\s+fee\b', r'\bzero\s+annual\s+fee\b', r'\bltf\b',
                   r'\blifetime\s+free\b', r'\bfree\s+card\b', r'\bno\s+joining\s+fee\b']),
    ('lounge',    [r'\blounges?\b', r'\bpriority\s+pass\b', r'\bairport\s+lounge\b']),
    ('fuel',      [r'\bfuel\b', r'\bpetrol\b', r'\bdiesel\b', r'\bgas\s+station\b',
                   r'\bfuel\s+surcharge\b', r'\bbpcl\b', r'\bindianoil\b', r'\bhpcl\b']),
    ('dining',    [r'\bdining\b', r'\brestaurants?\b', r'\bfood\b', r'\bzomato\b',
                   r'\bswiggy\b', r'\beating\s+out\b']),
    ('travel',    [r'\btravel(l?er|ling)?\b', r'\bairlines?\b', r'\bflights?\b',
                   r'\bairports?\b', r'\bmiles\b', r'\bhotels?\b', r'\bvacation\b']),
    ('cashback',  [r'\bcash\s*back\b', r'\bcashback\b', r'\bflat\s+rate\b']),
    ('business',  [r'\bbusiness\b', r'\bcorporate\b', r'\bself\s+employed\b']),
    ('lifestyle', [r'\blifestyle\b', r'\bshopping\b', r'\bmovies?\b', r'\bgroceries\b',
                   r'\bonline\s+shopping\b', r'\becommerce\b']),
]

# card_type → (column, descending) used to rank SQL results
_CARD_TYPE_ORDERING: dict[str, tuple[str, bool]] = {
    'travel':    ('travel_multiplier', True),
    'dining':    ('dining_multiplier', True),
    'fuel':      ('fuel_multiplier', True),
    'cashback':  ('other_multiplier', True),
    'lifestyle': ('online_shopping_mult', True),
    'lounge':    ('domestic_lounge_access', True),
    'no_fee':    ('annual_fee', False),
}

_CHEAP_PATTERNS = re.compile(
    r"\bcheap(?:est)?\b|\blowest\s+(?:annual\s+)?fee\b|\bmost\s+affordable\b|"
    r"\bbudget\b|\bleast\s+expensive\b|\bno\s+annual\s+fee\b|\bltf\b",
    re.IGNORECASE,
)
_BIG_BONUS_PATTERNS = re.compile(
    r"\b(?:best|biggest|highest|largest|max(?:imum)?)\s+(?:signup\s+|welcome\s+)?bonus\b",
    re.IGNORECASE,
)
_LOW_APR_PATTERNS = re.compile(r"\blow(?:est)?\s+(?:apr|interest)\b", re.IGNORECASE)


# ---------------------------------------------------------------------------
# Detection helpers
# ---------------------------------------------------------------------------

def _scale(raw_number: str, suffix: str | None) -> float:
    value = float(raw_number.replace(",", ""))
    return value * _SCALE_FACTORS.get((suffix or "").lower(), 1.0)


def detect_region(message: str) -> Region:
    """Returns Region.IN or Region.US (default US when ambiguous)."""
    msg = message.lower()
    india_hits = sum(1 for p in _INDIA_PATTERNS if re.search(p, msg, re.IGNORECASE))
    us_hits = sum(1 for p in _US_PATTERNS if re.search(p, msg, re.IGNORECASE))
    return Region.IN if india_hits > us_hits else Region.US


def detect_explicit_region(message: str) -> Region | None:
    """
    Detect a region the user named outright, as opposed to one inferred from
    brand names. Returns None when the message doesn't say.

    This outranks the UI selector. Asking "best credit cards in the USA" while
    the selector still sits on India returned Indian cards and a reply saying
    no US cards existed — the sticky toggle silently beat an explicit request.
    Only unambiguous country/currency words count; "chase" or "hdfc" are hints,
    not instructions, and stay with the weaker `detect_region` scoring.
    """
    msg = message.lower()
    us = any(re.search(p, msg) for p in (
        r"\busa\b", r"\bu\.s\.a?\b", r"\bunited\s+states\b",
        r"\bamerica\b", r"\bamerican\b", r"\bus\s+cards?\b", r"\bin\s+the\s+us\b",
    ))
    # A bare "US" is only a country when capitalised; lowercase "us" is the
    # pronoun ("tell us about…"), which must not flip the region.
    us = us or bool(re.search(r"\bUS\b", message))
    india = any(re.search(p, msg) for p in (
        r"\bindia\b", r"\bindian\b", r"\binr\b", r"\brupees?\b", r"₹",
    ))
    if us and not india:
        return Region.US
    if india and not us:
        return Region.IN
    return None  # both or neither — let the selector decide


def detect_card_type(message: str) -> str | None:
    """
    Returns the best-supported card category, or None.

    Scored by how many patterns match rather than first-match-wins, so
    "no annual fee travel card" no longer silently resolves to 'travel'
    just because travel sat earlier in the list.
    """
    msg = message.lower()
    best: tuple[int, int, str] | None = None  # (hits, -index, card_type)

    for index, (card_type, patterns) in enumerate(_CARD_TYPE_PATTERNS):
        hits = sum(1 for p in patterns if re.search(p, msg, re.IGNORECASE))
        if hits and (best is None or (hits, -index) > (best[0], best[1])):
            best = (hits, -index, card_type)

    return best[2] if best else None


def is_chitchat(message: str) -> bool:
    """
    True for greetings and acknowledgements — nothing to retrieve for these.

    Deliberately narrower than `not is_card_query(...)`: a follow-up such as
    "what about the second one?" also lacks card vocabulary but still needs the
    card context, so only these bare social turns skip retrieval.
    """
    return bool(_CHITCHAT_ONLY.match(message.strip()))


def is_card_query(message: str) -> bool:
    """
    True when the message is actually asking about cards.

    The web search agent is expensive (3 Tavily calls + an extraction) and used
    to fire on "hi" and on every pronoun-only follow-up. Those are answered
    from what's already in the database.
    """
    text = message.strip()
    if not text or _CHITCHAT_ONLY.match(text):
        return False
    return any(re.search(p, text, re.IGNORECASE) for p in _CARD_DOMAIN_PATTERNS)


def _field_for_amount(message: str, start: int, end: int) -> str:
    """Pick the column an amount constrains, from the words surrounding it."""
    window = message[max(0, start - _FIELD_WINDOW) : end + _FIELD_WINDOW].lower()
    for pattern, column in _FIELD_KEYWORDS:
        if re.search(pattern, window):
            return column
    # A bare amount in a credit-card question is virtually always the fee
    return "annual_fee"


def _build_sql_filter(message: str) -> str | None:
    """Extract PostgREST filter conditions from the message text."""
    msg = message.lower()
    conditions: list[str] = []
    seen_columns: set[str] = set()

    def add(condition: str, column: str) -> None:
        if column not in seen_columns:
            seen_columns.add(column)
            conditions.append(condition)

    # Boolean / zero-valued flags
    if re.search(r"\b(?:no|zero|nil|without)\s+annual\s+fee\b|\blifetime\s+free\b|\bltf\b", msg):
        add("annual_fee.eq.0", "annual_fee")
    if re.search(r"\b(?:no|zero|nil|without)\s+(?:joining|membership)\s+fee\b", msg):
        add("joining_fee.eq.0", "joining_fee")
    if re.search(r"\b(?:no|zero|without)\s+foreign\s+transaction", msg):
        add("foreign_transaction_fee.eq.0", "foreign_transaction_fee")
    if re.search(r"\blounge\s+access\b|\bairport\s+lounge\b", msg):
        add("lounge_access.eq.true", "lounge_access")
    if re.search(r"\bfuel\s+surcharge\s+waiver\b", msg):
        add("fuel_surcharge_waiver.eq.true", "fuel_surcharge_waiver")

    # Numeric comparisons, in either word order
    for pattern, op in _COMPARATORS:
        for match in re.finditer(pattern, msg, re.IGNORECASE):
            column = _field_for_amount(msg, match.start(), match.end())
            try:
                value = _scale(match.group(1), match.group(2))
            except (TypeError, ValueError):
                continue
            # A percentage-valued column can't take a rupee-scale number
            if column in ("regular_apr_low", "foreign_transaction_fee") and value > 100:
                continue
            add(f"{column}.{op}.{value:g}", column)

    return ",".join(conditions) if conditions else None


def _pick_ordering(message: str, card_type: str | None) -> tuple[str | None, bool]:
    """
    Choose an ORDER BY for the SQL branch.

    Unordered results made "the cheapest card under ₹5000" a coin flip among
    whichever five rows Postgres returned first.
    """
    if _LOW_APR_PATTERNS.search(message):
        return "regular_apr_low", False
    if _BIG_BONUS_PATTERNS.search(message):
        return "signup_bonus_value_usd", True
    if _CHEAP_PATTERNS.search(message):
        return "annual_fee", False
    if card_type and card_type in _CARD_TYPE_ORDERING:
        return _CARD_TYPE_ORDERING[card_type]
    # Deterministic default: freshest data first
    return "data_fetched_at", True


def classify_intent(user_message: str, region_override: str | None = None) -> RouterDecision:
    """
    Pure local classifier — no network calls, no quota usage.

    region_override: 'US' | 'IN' from the UI selector takes precedence;
    'BOTH' or None falls back to regex detection on the message.
    """
    msg = user_message.lower()

    has_numeric = any(re.search(p, msg, re.IGNORECASE) for p in _SQL_PATTERNS)
    has_semantic = any(re.search(p, msg, re.IGNORECASE) for p in _VECTOR_PATTERNS)

    if has_numeric and has_semantic:
        mode = "hybrid"
    elif has_numeric:
        mode = "sql"
    elif has_semantic:
        mode = "vector"
    else:
        mode = "hybrid"  # ambiguous — cast the widest net

    sql_filter = _build_sql_filter(user_message) if mode in ("sql", "hybrid") else None
    semantic_query = user_message if mode in ("vector", "hybrid") else None

    # Precedence: what the user said > what the selector says > brand inference.
    explicit_region = detect_explicit_region(user_message)
    if explicit_region is not None:
        region, region_locked = explicit_region, True
    elif region_override in (Region.US.value, Region.IN.value):
        region, region_locked = Region(region_override), True
    else:
        # 'BOTH' or unset: bias retrieval without hard-filtering, because an
        # inferred region is a guess and a wrong guess used to empty the results.
        region, region_locked = detect_region(user_message), False

    card_type = detect_card_type(user_message)
    order_by, order_desc = _pick_ordering(user_message, card_type)

    decision = RouterDecision(
        mode=mode,
        sql_filter=sql_filter,
        semantic_query=semantic_query,
        raw_intent=user_message,
        region=region,
        region_locked=region_locked,
        card_type=card_type,
        order_by=order_by,
        order_desc=order_desc,
        is_card_query=is_card_query(user_message),
    )

    log.info(
        "Local router: mode=%s | region=%s%s | card_type=%s | order=%s%s | card_query=%s | filter=%s",
        mode, region.value, " (locked)" if region_locked else "", card_type,
        order_by, " desc" if order_desc else "", decision.is_card_query, sql_filter,
    )
    return decision


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------

async def retrieve(
    user_message: str,
    top_k: int = 5,
    region_override: str | None = None,
    decision: RouterDecision | None = None,
) -> dict[str, Any]:
    """
    Run the retrieval path(s) for a query and return a unified context dict.

    Region handling has two levels:
      - **locked** (the UI picked US or IN): SQL is hard-filtered to that region.
      - **preferred** (auto-detected or 'BOTH'): the vector search biases toward
        the region but falls back to cross-region hits rather than returning
        nothing. Auto-detection is a guess, and a wrong guess used to hard-filter
        every result away.
    """
    decision = decision or classify_intent(user_message, region_override=region_override)
    region_locked = decision.region_locked
    region_value = decision.region.value

    sql_results: list[dict[str, Any]] = []
    vector_results: list[dict[str, Any]] = []

    # SQL branch — runs whenever we have any structured constraint at all,
    # including a bare region lock, so ordering can surface the top cards.
    if decision.mode in ("sql", "hybrid"):
        conditions = [c for c in (decision.sql_filter,) if c]
        if region_locked:
            conditions.append(f"region.eq.{region_value}")
        if conditions:
            try:
                sql_results = await _to_thread(
                    db.query_cards_by_filter,
                    ",".join(conditions),
                    limit=top_k,
                    order_by=decision.order_by,
                    order_desc=decision.order_desc,
                )
            except Exception as exc:  # noqa: BLE001
                log.error("SQL retrieval failed: %s", exc)

    # Vector branch
    if decision.mode in ("vector", "hybrid"):
        try:
            vector_results = await _to_thread(
                vector_store.search,
                decision.semantic_query or user_message,
                top_k=top_k,
                region=region_value,
            )
        except FileNotFoundError:
            log.warning("No vector store on disk — semantic results unavailable")
        except Exception as exc:  # noqa: BLE001
            log.error("Vector retrieval failed: %s", exc)

    # A filter that's too strict returns nothing; fall back to semantic search
    # (still region-preferring) rather than answering from an empty context.
    if not sql_results and not vector_results:
        log.info("Both branches empty — falling back to unfiltered vector search")
        try:
            vector_results = await _to_thread(
                vector_store.search, user_message, top_k=top_k, region=region_value
            )
        except Exception:  # noqa: BLE001
            pass

    # The FAISS metadata is a snapshot taken when the index was last built, so
    # semantic hits can carry stale field values while SQL hits are live —
    # exactly the kind of split-brain that reports a corrected fee as "free".
    # Re-read the winning rows from the DB before they reach the prompt.
    if vector_results:
        vector_results = await _to_thread(db.hydrate_cards, vector_results)

    return {
        "decision": decision,
        "sql_results": sql_results,
        "vector_results": vector_results,
    }


async def _to_thread(func, *args, **kwargs):
    """Run a blocking Supabase/FAISS call off the event loop."""
    return await asyncio.to_thread(functools.partial(func, *args, **kwargs))


# ---------------------------------------------------------------------------
# Context formatting
# ---------------------------------------------------------------------------

CONTEXT_PREAMBLE = (
    "Each card below lists only the facts we hold. A field that is absent was "
    "NOT disclosed by the source — treat it as unknown and say so rather than "
    "assuming a value. In particular, a card with no 'Annual Fee' line is NOT "
    "a no-annual-fee card.\n"
)


def _symbol(card: dict[str, Any]) -> str:
    return "₹" if (card.get("currency") == "INR" or card.get("region") == "IN") else "$"


def _text(value: Any) -> str | None:
    """
    Read a text column, treating the model's 'no value' spellings as absent.

    Rows written before the missing-data policy literally contain the string
    "None", which rendered as `Reward rate: None` in the prompt. Pydantic
    scrubs these on write, but the formatter reads raw DB dicts.
    """
    if value is None:
        return None
    cleaned = re.sub(r"\s+", " ", str(value)).strip()
    return None if cleaned.lower() in _MISSING_TEXT else cleaned


_MISSING_TEXT = {
    "", "none", "null", "n/a", "na", "nil", "unknown", "not specified",
    "not mentioned", "not disclosed", "not available", "-", "--", "tbd", "?",
}


def _money(card: dict[str, Any], value: Any) -> str | None:
    """Format a monetary amount with the card's own currency symbol."""
    if value is None:
        return None
    try:
        amount = float(value)
    except (TypeError, ValueError):
        return None
    return f"{_symbol(card)}{amount:,.0f}" if amount == int(amount) else f"{_symbol(card)}{amount:,.2f}"


def _visits(value: Any, unit: str) -> str | None:
    """
    Render a lounge-visit allowance, or None when there isn't one.

    Zero is dropped rather than printed: "domestic 0 per quarter" is noise the
    model repeats verbatim into its answer, and it means "no allowance", which
    the absence of the line already conveys.
    """
    if value is None:
        return None
    try:
        count = int(value)
    except (TypeError, ValueError):
        return None
    if count == UNLIMITED:
        return f"unlimited per {unit}"
    return f"{count} per {unit}" if count > 0 else None


def _format_card(card: dict[str, Any], label: str) -> str:
    """
    Render one card as prompt context.

    Only known facts are emitted. The old formatter printed every field
    unconditionally, so Indian cards (which have no APR in the data) always
    showed "APR: 0–0%" and the model duly reported 0% interest, and INR
    amounts were printed with a "$" sign.
    """
    region = card.get("region") or "US"
    lines: list[str] = [
        f"[{label}] {card.get('name', 'Unknown')} — {card.get('issuer', 'Unknown issuer')} "
        f"({'India' if region == 'IN' else 'US'}, {card.get('currency') or 'USD'})"
    ]
    facts: list[str] = []

    annual_fee = _money(card, card.get("annual_fee"))
    if annual_fee is not None:
        if float(card["annual_fee"]) != 0:
            facts.append(f"Annual Fee: {annual_fee}")
        else:
            # "Lifetime free" is Indian market vocabulary; US cards just say
            # "no annual fee", and the model echoes whichever phrase it's given.
            facts.append("Annual Fee: none (lifetime free)" if region == "IN"
                         else "Annual Fee: none (no annual fee)")

    joining_fee = _money(card, card.get("joining_fee"))
    if joining_fee is not None and region == "IN":
        facts.append(f"Joining Fee: {joining_fee}")

    apr_low, apr_high = card.get("regular_apr_low"), card.get("regular_apr_high")
    if apr_low is not None and float(apr_low) > 0:
        if apr_high is not None and float(apr_high) > float(apr_low):
            facts.append(f"APR: {float(apr_low):g}–{float(apr_high):g}%")
        else:
            facts.append(f"APR: {float(apr_low):g}%")

    fx = card.get("foreign_transaction_fee")
    if fx is not None:
        facts.append("No foreign transaction fee" if float(fx) == 0
                     else f"Foreign transaction fee: {float(fx):g}%")

    reward_type = _text(card.get("reward_type"))
    if reward_type:
        facts.append(f"Rewards in: {reward_type}")
    reward_rate = _text(card.get("reward_rate_description"))
    if reward_rate:
        facts.append(f"Reward rate: {reward_rate}")

    signup_bonus = _text(card.get("signup_bonus"))
    if signup_bonus:
        # An INR figure must never be read out of the *_usd column, and a zero
        # value means "not estimated", not "worth nothing".
        raw_value = card.get("signup_bonus_value_local")
        if raw_value in (None, 0) and region != "IN":
            raw_value = card.get("signup_bonus_value_usd")
        bonus_value = _money(card, raw_value) if raw_value else None
        suffix = f" (≈{bonus_value} value)" if bonus_value else ""
        facts.append(f"Welcome bonus: {signup_bonus}{suffix}")

    multipliers = [
        (label_, card.get(column))
        for column, label_ in (
            ("travel_multiplier", "travel"), ("dining_multiplier", "dining"),
            ("groceries_multiplier", "groceries"), ("gas_multiplier", "fuel/gas"),
            ("online_shopping_mult", "online"), ("fuel_multiplier", "fuel"),
            ("utilities_multiplier", "utilities"),
        )
    ]
    earn = [f"{float(v):g}x {name}" for name, v in multipliers if v is not None and float(v) > 1]
    if earn:
        facts.append("Accelerated earning: " + ", ".join(dict.fromkeys(earn)))

    domestic = _visits(card.get("domestic_lounge_access"), "quarter")
    international = _visits(card.get("international_lounge_access"), "year")
    if domestic or international:
        detail = ", ".join(
            part for part in (
                f"domestic {domestic}" if domestic else None,
                f"international {international}" if international else None,
            ) if part
        )
        facts.append(f"Lounge access: {detail}")
    elif card.get("lounge_access"):
        facts.append("Lounge access: yes (visit count not disclosed)")

    if card.get("fuel_surcharge_waiver"):
        facts.append("Fuel surcharge waiver: yes")
    milestones = _text(card.get("milestone_benefits"))
    if milestones:
        facts.append(f"Milestones: {milestones}")
    tier = _text(card.get("credit_score_required"))
    if tier:
        facts.append(f"Credit profile: {tier}")

    for fact in facts:
        lines.append(f"  • {fact}")
    summary = _text(card.get("description"))
    if summary:
        lines.append(f"  Summary: {summary}")
    if card.get("source_url"):
        lines.append(f"  Source: {card['source_url']}")

    return "\n".join(lines)


def format_context_for_prompt(retrieval: dict[str, Any]) -> str:
    """Merge SQL and vector results into a deduplicated context block."""
    seen: set[tuple[str, str]] = set()
    blocks: list[str] = []

    for label, key in (("DB match", "sql_results"), ("Semantic match", "vector_results")):
        for card in retrieval.get(key, []):
            identity = (
                str(card.get("name", "")).strip().lower(),
                str(card.get("issuer", "")).strip().lower(),
            )
            if identity in seen:
                continue
            seen.add(identity)
            blocks.append(_format_card(card, label))

    if not blocks:
        return (
            "No matching credit cards were found in the database. Tell the user "
            "plainly that you have no data for this query and ask them to narrow "
            "it down (region, budget, or spending category). Do not invent cards."
        )

    return CONTEXT_PREAMBLE + "\n" + "\n\n".join(blocks)
