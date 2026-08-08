"""
Unit tests — region detection, card-type detection, numeric filter parsing,
search query construction, cache TTL behaviour, extraction parsing, and the
prompt context formatter.

Unit tests mock Tavily and the LLM chain — zero API calls.
Integration tests (real Tavily + LLM) are gated by RUN_INTEGRATION=1.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import agent
from app.models import UNLIMITED, CreditCard, Region, SearchQuery, parse_amount
from app.router import (
    _build_sql_filter,
    classify_intent,
    detect_card_type,
    detect_region,
    format_context_for_prompt,
    is_card_query,
)

RUN_INTEGRATION = os.environ.get("RUN_INTEGRATION") == "1"


# ---------------------------------------------------------------------------
# Region detection
# ---------------------------------------------------------------------------

def test_region_detection_india():
    assert detect_region("Tell me about the HDFC Regalia card") == Region.IN
    assert detect_region("best cards in India with no joining fee") == Region.IN
    assert detect_region("cards with fuel surcharge waiver for petrol") == Region.IN
    assert detect_region("compare ICICI Sapphiro vs Axis Magnus") == Region.IN


def test_region_detection_us():
    assert detect_region("Chase Sapphire Preferred vs Reserve") == Region.US
    assert detect_region("best US cards with Priority Pass") == Region.US
    assert detect_region("Capital One Venture X review") == Region.US


def test_region_detection_default():
    # Ambiguous queries default to US
    assert detect_region("which card should I get?") == Region.US
    assert detect_region("best card for big spenders") == Region.US


def test_region_override_wins():
    decision = classify_intent("best dining card", region_override="IN")
    assert decision.region == Region.IN
    decision = classify_intent("best HDFC card", region_override="US")
    assert decision.region == Region.US


def test_region_override_both_falls_back_to_detection():
    decision = classify_intent("best HDFC card", region_override="BOTH")
    assert decision.region == Region.IN


# ---------------------------------------------------------------------------
# Card type detection
# ---------------------------------------------------------------------------

def test_card_type_detection_travel():
    assert detect_card_type("best card for airports and flights") == "travel"
    assert detect_card_type("I travel a lot internationally") == "travel"


def test_card_type_detection_fuel():
    assert detect_card_type("best petrol card") == "fuel"
    assert detect_card_type("card with fuel surcharge waiver") == "fuel"


def test_card_type_detection_none():
    assert detect_card_type("what should I get?") is None


# ---------------------------------------------------------------------------
# Search query builder
# ---------------------------------------------------------------------------

def test_search_query_builder():
    sq = SearchQuery(raw_query="best travel cards India", region=Region.IN, card_type_hint="travel")
    queries = agent._build_search_queries(sq)
    assert 2 <= len(queries) <= 3
    assert all(q.strip() for q in queries)
    assert any("India" in q for q in queries)


def test_search_query_builder_no_hint_uses_generic():
    sq = SearchQuery(raw_query="something good", region=Region.US, card_type_hint=None)
    queries = agent._build_search_queries(sq)
    assert 2 <= len(queries) <= 3
    assert any("USA" in q for q in queries)


# ---------------------------------------------------------------------------
# Cache TTL behaviour (mocked DB + search)
# ---------------------------------------------------------------------------

@pytest.fixture
def marks(monkeypatch):
    """Capture db.mark_search_complete calls without touching Supabase."""
    recorded: list[tuple] = []
    monkeypatch.setattr(
        agent.db, "mark_search_complete",
        lambda region, card_type, found: recorded.append((region, card_type, found)),
    )
    return recorded


@pytest.mark.asyncio
async def test_cache_ttl_fresh(monkeypatch, marks):
    """Fresh cache (< TTL) → no web search fired."""
    search_called = False

    async def _spy_search(queries, region):
        nonlocal search_called
        search_called = True
        return [], []

    monkeypatch.setattr(agent.db, "is_search_stale", lambda *a, **k: False)
    monkeypatch.setattr(agent, "_search_web", _spy_search)
    monkeypatch.setenv("TAVILY_API_KEY", "test-key")

    sq = SearchQuery(raw_query="best travel cards", region=Region.US, card_type_hint="travel")
    result = await agent.fetch_cards_for_query(sq)

    assert result == []
    assert search_called is False
    assert marks == []  # a skipped search must not reset the TTL


@pytest.mark.asyncio
async def test_cache_ttl_stale(monkeypatch, marks):
    """Stale cache (> TTL) → web search fires."""
    search_called = False

    async def _spy_search(queries, region):
        nonlocal search_called
        search_called = True
        return [], []

    monkeypatch.setattr(agent.db, "is_search_stale", lambda *a, **k: True)
    monkeypatch.setattr(agent, "_search_web", _spy_search)
    monkeypatch.setenv("TAVILY_API_KEY", "test-key")

    sq = SearchQuery(raw_query="best travel cards", region=Region.US, card_type_hint="travel")
    result = await agent.fetch_cards_for_query(sq)

    assert result == []
    assert search_called is True


@pytest.mark.asyncio
async def test_empty_search_is_still_recorded(monkeypatch, marks):
    """
    A search that extracts nothing must still start a TTL window.

    Otherwise the slice stays stale forever and Tavily fires on every message.
    """
    async def _no_results(queries, region):
        return [], []

    monkeypatch.setattr(agent.db, "is_search_stale", lambda *a, **k: True)
    monkeypatch.setattr(agent, "_search_web", _no_results)
    monkeypatch.setenv("TAVILY_API_KEY", "test-key")

    sq = SearchQuery(raw_query="best fuel cards", region=Region.IN, card_type_hint="fuel")
    await agent.fetch_cards_for_query(sq)

    assert marks == [(Region.IN, "fuel", 0)]


@pytest.mark.asyncio
async def test_search_scoped_per_card_type(monkeypatch, marks):
    """The staleness check is keyed on card type, not just region."""
    seen: list[tuple] = []

    def _spy_stale(region, card_type, hours, empty_retry_hours):
        seen.append((region, card_type))
        return False

    monkeypatch.setattr(agent.db, "is_search_stale", _spy_stale)
    await agent.fetch_cards_for_query(
        SearchQuery(raw_query="fuel cards", region=Region.IN, card_type_hint="fuel")
    )
    await agent.fetch_cards_for_query(
        SearchQuery(raw_query="travel cards", region=Region.IN, card_type_hint="travel")
    )

    assert seen == [(Region.IN, "fuel"), (Region.IN, "travel")]


@pytest.mark.asyncio
async def test_stale_but_no_tavily_key(monkeypatch, marks):
    """Stale cache but missing TAVILY_API_KEY → no crash, empty result."""
    monkeypatch.setattr(agent.db, "is_search_stale", lambda *a, **k: True)
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)

    sq = SearchQuery(raw_query="best cards", region=Region.IN)
    assert await agent.fetch_cards_for_query(sq) == []


# ---------------------------------------------------------------------------
# Extraction parsing
# ---------------------------------------------------------------------------

_INR_CARD_JSON = """
[
  {
    "name": "HDFC Regalia Gold",
    "issuer": "HDFC Bank",
    "annual_fee": 2500,
    "regular_apr_low": 0,
    "regular_apr_high": 0,
    "signup_bonus": "Welcome voucher worth ₹2500",
    "signup_bonus_value_usd": 30,
    "reward_multipliers": {"travel": 4.0, "dining": 4.0, "fuel": 1.0},
    "lounge_access": true,
    "foreign_transaction_fee": 2.0,
    "credit_score_required": "Good",
    "source_url": "https://example.com/regalia",
    "description": "Premium lifestyle card with lounge access and milestone benefits.",
    "region": "IN",
    "currency": "INR",
    "reward_type": "points",
    "reward_rate_description": "4 reward points per ₹150",
    "fuel_surcharge_waiver": true,
    "domestic_lounge_access": 3,
    "international_lounge_access": 6,
    "milestone_benefits": "₹1500 voucher on ₹1.5L quarterly spend",
    "joining_fee": 2500
  }
]
"""


def test_inr_card_extraction():
    cards = agent._parse_cards_json(_INR_CARD_JSON, Region.IN, "https://fallback.com")
    assert len(cards) == 1
    card = cards[0]
    assert card.region == Region.IN
    assert card.currency == "INR"
    assert card.joining_fee == 2500
    assert card.fuel_surcharge_waiver is True
    assert card.domestic_lounge_access == 3
    assert card.reward_type == "points"


_USD_CARD_JSON = """
Here is the extracted data:
```json
[
  {
    "name": "Chase Sapphire Preferred",
    "issuer": "Chase",
    "annual_fee": 95,
    "regular_apr_low": 21.49,
    "regular_apr_high": 28.49,
    "signup_bonus": "60,000 points after $4,000 spend",
    "signup_bonus_value_usd": 750,
    "lounge_access": false,
    "foreign_transaction_fee": 0,
    "credit_score_required": "Excellent",
    "source_url": "https://example.com/csp",
    "description": "Flexible travel rewards card with transfer partners."
  }
]
```
"""


def test_usd_card_extraction():
    """Parser tolerates prose + markdown fences and fills region defaults."""
    cards = agent._parse_cards_json(_USD_CARD_JSON, Region.US, "https://fallback.com")
    assert len(cards) == 1
    card = cards[0]
    assert card.region == Region.US
    assert card.currency == "USD"
    assert card.annual_fee == 95
    assert card.joining_fee is None  # US cards don't quote a joining fee


def test_extraction_clamps_bad_apr():
    bad = '[{"name": "X Card", "issuer": "X Bank", "annual_fee": 0, "regular_apr_low": 20, "regular_apr_high": 10, "signup_bonus": "None", "source_url": "u", "description": "d"}]'
    cards = agent._parse_cards_json(bad, Region.US, "https://fallback.com")
    assert len(cards) == 1
    assert cards[0].regular_apr_high >= cards[0].regular_apr_low


def test_dedupe_cards():
    cards = agent._parse_cards_json(_INR_CARD_JSON, Region.IN, "u") * 2
    assert len(agent._dedupe_cards(cards)) == 1


def test_inr_bonus_value_moves_to_local_currency():
    """An INR figure must never sit in the *_usd column — it rendered as '$'."""
    card = agent._parse_cards_json(_INR_CARD_JSON, Region.IN, "u")[0]
    assert card.signup_bonus_value_usd is None
    assert card.signup_bonus_value_local == 30


# ---------------------------------------------------------------------------
# Unknown ≠ zero
# ---------------------------------------------------------------------------

_UNKNOWN_FEE_JSON = """
[{"name": "Mystery Card", "issuer": "Some Bank", "annual_fee": null,
  "regular_apr_low": null, "regular_apr_high": null,
  "source_url": "u", "description": "A card whose fee the page never states."}]
"""


def test_unknown_fee_stays_none():
    """
    The single most damaging bug: undisclosed fees became 0, and 0 means free.
    """
    card = agent._parse_cards_json(_UNKNOWN_FEE_JSON, Region.IN, "u")[0]
    assert card.annual_fee is None
    assert card.regular_apr_low is None


def _card_block(card) -> str:
    """The rendered card only, without the shared context preamble."""
    from app.router import CONTEXT_PREAMBLE
    rendered = format_context_for_prompt(
        {"sql_results": [card.model_dump()], "vector_results": []}
    )
    return rendered.replace(CONTEXT_PREAMBLE, "")


def test_unknown_fee_is_not_rendered_as_free():
    card = agent._parse_cards_json(_UNKNOWN_FEE_JSON, Region.IN, "u")[0]
    block = _card_block(card)
    assert "Annual Fee" not in block
    assert "lifetime free" not in block.lower()
    # The preamble must still tell the model that absence means unknown
    assert "not disclosed" in format_context_for_prompt(
        {"sql_results": [card.model_dump()], "vector_results": []}
    ).lower()


def test_genuine_zero_fee_is_rendered_as_free():
    raw = ('[{"name": "Freebie Card", "issuer": "Some Bank", "annual_fee": 0,'
           ' "source_url": "u", "description": "A genuinely lifetime free card."}]')
    card = agent._parse_cards_json(raw, Region.IN, "u")[0]
    assert "Annual Fee: none (lifetime free)" in _card_block(card)


def test_zero_apr_is_omitted_not_reported():
    """Every Indian row had APR 0–0%; the prompt used to print it as fact."""
    raw = ('[{"name": "Some Card", "issuer": "Some Bank", "regular_apr_low": 0,'
           ' "regular_apr_high": 0, "source_url": "u", "description": "An Indian card."}]')
    card = agent._parse_cards_json(raw, Region.IN, "u")[0]
    assert "APR" not in _card_block(card)


def test_inr_amounts_use_rupee_symbol():
    card = agent._parse_cards_json(_INR_CARD_JSON, Region.IN, "u")[0]
    block = _card_block(card)
    assert "₹2,500" in block
    assert "$2,500" not in block


def test_lounge_facts_are_consistent():
    """"Lounge Access: No" used to print next to "8 visits/quarter"."""
    raw = ('[{"name": "Lounge Card", "issuer": "Some Bank", "lounge_access": false,'
           ' "domestic_lounge_access": 8, "international_lounge_access": "unlimited",'
           ' "source_url": "u", "description": "Card with lounge visits."}]')
    card = agent._parse_cards_json(raw, Region.IN, "u")[0]
    assert card.lounge_access is True
    assert card.international_lounge_access == UNLIMITED
    block = format_context_for_prompt({"sql_results": [card.model_dump()], "vector_results": []})
    assert "domestic 8 per quarter" in block
    assert "international unlimited per year" in block


def test_null_boolean_flags_do_not_reject_card():
    """
    A US card has no fuel-surcharge concept, so models emit null for it. Strict
    bools rejected the card outright — an entire 20-card US extraction was
    discarded over this one field.
    """
    raw = ('[{"name": "Null Flag Card", "issuer": "Some Bank",'
           ' "fuel_surcharge_waiver": null, "lounge_access": null,'
           ' "source_url": "u", "description": "A US card with null flags."}]')
    cards = agent._parse_cards_json(raw, Region.US, "u")
    assert len(cards) == 1
    assert cards[0].fuel_surcharge_waiver is False
    assert cards[0].lounge_access is False


@pytest.mark.parametrize("value, expected", [
    ("yes", True), ("Yes", True), ("true", True), ("included", True),
    ("no", False), ("N/A", False), (None, False), (1, True), (0, False),
])
def test_boolean_coercion(value, expected):
    card = CreditCard(name="Flag Card", issuer="Bank", source_url="u",
                      description="Testing flag coercion.", lounge_access=value)
    assert card.lounge_access is expected


def test_off_vocabulary_credit_score_does_not_reject_card():
    """A "750+" tier used to fail the DB CHECK and drop the whole upsert batch."""
    raw = ('[{"name": "Score Card", "issuer": "Some Bank", "credit_score_required": "750+",'
           ' "source_url": "u", "description": "Needs a high score."}]')
    card = agent._parse_cards_json(raw, Region.US, "u")[0]
    assert card.credit_score_required == "Excellent"


# ---------------------------------------------------------------------------
# Name hygiene
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("raw, expected", [
    ("IDFC FIRST Bank Select (4.8) Full Details", "IDFC FIRST Bank Select"),
    ("HDFC Regalia Gold Credit Card - Review", "HDFC Regalia Gold Credit Card"),
    ("Axis Atlas  Credit   Card", "Axis Atlas Credit Card"),
    ("SBI Card ELITE | Apply Now", "SBI Card ELITE"),
    ("Amex Platinum — Best cards of 2026", "Amex Platinum"),
])
def test_card_name_normalisation(raw, expected):
    assert agent.normalise_card_name(raw) == expected


def test_dedupe_merges_name_variants_and_fills_gaps():
    """Variant names forked new DB rows instead of updating the same card."""
    sparse = CreditCard(name="HDFC Regalia Gold", issuer="HDFC Bank",
                        source_url="u", description="A premium lifestyle card.")
    rich = CreditCard(name="HDFC Regalia Gold Credit Card", issuer="HDFC Bank",
                      annual_fee=2500, lounge_access=True,
                      source_url="u", description="A premium lifestyle card with lounge access.")

    merged = agent._dedupe_cards([sparse, rich])
    assert len(merged) == 1
    assert merged[0].annual_fee == 2500
    assert merged[0].lounge_access is True


# ---------------------------------------------------------------------------
# Truncated-JSON salvage
# ---------------------------------------------------------------------------

def test_truncated_json_salvages_complete_cards():
    """
    A response cut off at the token limit used to discard every card in it.
    """
    truncated = (
        '[{"name": "Card One", "issuer": "Bank A", "annual_fee": 500,'
        ' "source_url": "u", "description": "First complete card."},'
        '{"name": "Card Two", "issuer": "Bank B", "annual_fee": 1000,'
        ' "source_url": "u", "description": "Second complete card."},'
        '{"name": "Card Three", "issuer": "Bank C", "annual_f'
    )
    cards = agent._parse_cards_json(truncated, Region.IN, "u")
    assert [c.name for c in cards] == ["Card One", "Card Two"]


def test_unparseable_json_raises():
    with pytest.raises(ValueError):
        agent._parse_cards_json("I could not find any cards, sorry.", Region.US, "u")


# ---------------------------------------------------------------------------
# Numeric parsing (₹, commas, lakh/crore)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("text, expected", [
    ("₹2,500", 2500), ("Rs. 500", 500), ("$95", 95), ("5k", 5000),
    ("2.5 lakh", 250_000), ("1 crore", 10_000_000), ("12,499", 12499),
    ("not disclosed", None), ("N/A", None), ("", None),
])
def test_parse_amount(text, expected):
    assert parse_amount(text) == expected


@pytest.mark.parametrize("query, expected", [
    ("cards under ₹5000", "annual_fee.lte.5000"),
    ("annual fee under 1000", "annual_fee.lte.1000"),
    ("under 1000 annual fee", "annual_fee.lte.1000"),
    ("cards below 2 lakh joining fee", "joining_fee.lte.200000"),
    ("cards under $100", "annual_fee.lte.100"),
    ("lifetime free cards", "annual_fee.eq.0"),
    ("cards with lounge access", "lounge_access.eq.true"),
])
def test_sql_filter_extraction(query, expected):
    """Rupee amounts were invisible to the router — no filter was produced."""
    assert expected in (_build_sql_filter(query) or "")


def test_apr_filter_ignores_rupee_scale_numbers():
    """"under ₹5000" must not become an APR constraint of 5000%."""
    assert "regular_apr_low" not in (_build_sql_filter("cards under ₹5000") or "")


# ---------------------------------------------------------------------------
# Chit-chat gate
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("message", ["hi", "Hello!", "thanks", "ok", "  bye "])
def test_chitchat_does_not_trigger_search(message):
    assert is_card_query(message) is False
    assert classify_intent(message).is_card_query is False


@pytest.mark.parametrize("message", [
    "best travel cards in India", "which card has no annual fee?",
    "compare HDFC Regalia and ICICI Sapphiro",
])
def test_card_questions_trigger_search(message):
    assert is_card_query(message) is True


# ---------------------------------------------------------------------------
# Card-type scoring
# ---------------------------------------------------------------------------

def test_card_type_prefers_strongest_signal():
    """First-match-wins resolved this to 'travel' regardless of the fee wording."""
    assert detect_card_type("no annual fee travel card") == "no_fee"
    assert detect_card_type("lifetime free card with lounge access") == "no_fee"


# ---------------------------------------------------------------------------
# Explicit region beats the UI selector
# ---------------------------------------------------------------------------

def test_explicit_region_overrides_stale_selector():
    """
    Asking for US cards with the selector left on India returned Indian cards
    and a reply claiming no US cards existed.
    """
    decision = classify_intent("best credit cards in the USA", region_override="IN")
    assert decision.region == Region.US
    assert decision.region_locked is True

    decision = classify_intent("best credit cards in India", region_override="US")
    assert decision.region == Region.IN


def test_selector_still_wins_when_message_is_neutral():
    decision = classify_intent("best cards with lounge access", region_override="IN")
    assert decision.region == Region.IN
    assert decision.region_locked is True


def test_brand_names_do_not_override_the_selector():
    """A bank name is a hint, not an instruction — only country words outrank."""
    decision = classify_intent("how does the Chase Sapphire compare?", region_override="IN")
    assert decision.region == Region.IN


def test_cross_region_question_is_not_locked():
    decision = classify_intent("compare US and India lounge cards", region_override="BOTH")
    assert decision.region_locked is False


@pytest.mark.parametrize("message, expected", [
    ("best cards in the USA", Region.US),
    ("Indian credit cards", Region.IN),
    ("cards under ₹5000", Region.IN),
    ("best cards", None),
    ("compare US and India cards", None),  # both named — let the selector decide
])
def test_detect_explicit_region(message, expected):
    from app.router import detect_explicit_region
    assert detect_explicit_region(message) is expected


# ---------------------------------------------------------------------------
# Duplicate identity
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name_a, name_b, issuer", [
    ("Amazon Pay ICICI Bank Credit Card", "ICICI Amazon Pay Credit Card", "ICICI Bank"),
    ("SBI Card PRIME", "SBI Prime Credit Card", "SBI Cards"),
    ("HDFC Regalia Gold", "Regalia Gold Credit Card", "HDFC Bank"),
])
def test_name_variants_share_an_identity(name_a, name_b, issuer):
    """Word order and the bank prefix used to fork a second row per variant."""
    assert agent._identity_key(name_a, issuer) == agent._identity_key(name_b, issuer)


@pytest.mark.parametrize("name_a, name_b, issuer", [
    ("HDFC Regalia", "HDFC Regalia Gold", "HDFC Bank"),
    ("Axis Bank Select", "Axis Bank Horizon", "Axis Bank"),
    ("SBI Card Elite", "SBI Card PRIME", "SBI Cards"),
])
def test_distinct_products_keep_separate_identities(name_a, name_b, issuer):
    assert agent._identity_key(name_a, issuer) != agent._identity_key(name_b, issuer)


# ---------------------------------------------------------------------------
# Integration tests (real APIs — RUN_INTEGRATION=1)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not RUN_INTEGRATION, reason="set RUN_INTEGRATION=1 to run live tests")
@pytest.mark.asyncio
async def test_live_search_india_travel():
    sq = SearchQuery(raw_query="best travel cards India", region=Region.IN, card_type_hint="travel")
    snippets, urls = await agent._search_web(agent._build_search_queries(sq), Region.IN)
    assert snippets
    cards = await agent._extract_cards_from_results(snippets, Region.IN, urls)
    assert cards
    assert all(c.region == Region.IN for c in cards)


@pytest.mark.skipif(not RUN_INTEGRATION, reason="set RUN_INTEGRATION=1 to run live tests")
@pytest.mark.asyncio
async def test_live_search_us_travel():
    sq = SearchQuery(raw_query="best travel cards USA", region=Region.US, card_type_hint="travel")
    snippets, urls = await agent._search_web(agent._build_search_queries(sq), Region.US)
    assert snippets
    cards = await agent._extract_cards_from_results(snippets, Region.US, urls)
    assert cards


@pytest.mark.skipif(not RUN_INTEGRATION, reason="set RUN_INTEGRATION=1 to run live tests")
@pytest.mark.asyncio
async def test_full_pipeline_india():
    sq = SearchQuery(raw_query="best travel cards India", region=Region.IN, card_type_hint="travel")
    cards = await agent.fetch_cards_for_query(sq)
    # Either fresh cards were fetched, or the cache was already warm
    assert isinstance(cards, list)
