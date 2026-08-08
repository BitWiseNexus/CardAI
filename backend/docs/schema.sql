-- CardAI — Supabase PostgreSQL schema
-- Run this once in the Supabase SQL Editor to initialise your project.
-- Safe to re-run: every statement is idempotent.

-- ============================================================
-- Core credit cards table
-- ============================================================
-- NOTE on nullability: numeric card facts are NULLABLE on purpose.
-- NULL means "the source didn't state it"; 0 means "genuinely zero".
-- Defaulting unknown fees to 0 made the bot advertise fee-charging cards
-- as free, so do not add NOT NULL / DEFAULT 0 back to these columns.
CREATE TABLE IF NOT EXISTS credit_cards (
    id                      SERIAL PRIMARY KEY,
    name                    TEXT        NOT NULL,
    issuer                  TEXT        NOT NULL,
    annual_fee              NUMERIC(12, 2),
    regular_apr_low         NUMERIC(6, 2),
    regular_apr_high        NUMERIC(6, 2),
    signup_bonus            TEXT,
    signup_bonus_value_usd  NUMERIC(12, 2),

    -- Reward multipliers (points/miles/cash-back per unit spent)
    travel_multiplier       NUMERIC(6, 2) DEFAULT 1.0,
    dining_multiplier       NUMERIC(6, 2) DEFAULT 1.0,
    groceries_multiplier    NUMERIC(6, 2) DEFAULT 1.0,
    gas_multiplier          NUMERIC(6, 2) DEFAULT 1.0,
    online_shopping_mult    NUMERIC(6, 2) DEFAULT 1.0,
    other_multiplier        NUMERIC(6, 2) DEFAULT 1.0,

    lounge_access           BOOLEAN       DEFAULT FALSE,
    foreign_transaction_fee NUMERIC(6, 2),
    credit_score_required   TEXT,
    source_url              TEXT,
    description             TEXT,   -- qualitative text used for FAISS embedding
    created_at              TIMESTAMPTZ DEFAULT NOW(),
    updated_at              TIMESTAMPTZ DEFAULT NOW(),

    UNIQUE (name, issuer)
);

-- ============================================================
-- Auto-update updated_at on every row change
-- ============================================================
CREATE OR REPLACE FUNCTION update_updated_at()
RETURNS TRIGGER LANGUAGE plpgsql AS $$
BEGIN
    NEW.updated_at = NOW();
    RETURN NEW;
END;
$$;

DROP TRIGGER IF EXISTS trg_cards_updated_at ON credit_cards;
CREATE TRIGGER trg_cards_updated_at
    BEFORE UPDATE ON credit_cards
    FOR EACH ROW EXECUTE FUNCTION update_updated_at();

-- ============================================================
-- Multi-region + search-agent columns
-- (idempotent — safe to run on an existing table)
-- ============================================================
ALTER TABLE credit_cards ADD COLUMN IF NOT EXISTS region TEXT DEFAULT 'US';
ALTER TABLE credit_cards ADD COLUMN IF NOT EXISTS currency TEXT DEFAULT 'USD';
ALTER TABLE credit_cards ADD COLUMN IF NOT EXISTS reward_type TEXT;
ALTER TABLE credit_cards ADD COLUMN IF NOT EXISTS reward_rate_description TEXT;
ALTER TABLE credit_cards ADD COLUMN IF NOT EXISTS fuel_surcharge_waiver BOOLEAN DEFAULT FALSE;
ALTER TABLE credit_cards ADD COLUMN IF NOT EXISTS domestic_lounge_access INTEGER;
ALTER TABLE credit_cards ADD COLUMN IF NOT EXISTS international_lounge_access INTEGER;
ALTER TABLE credit_cards ADD COLUMN IF NOT EXISTS joining_fee NUMERIC(12, 2);
ALTER TABLE credit_cards ADD COLUMN IF NOT EXISTS milestone_benefits TEXT;
ALTER TABLE credit_cards ADD COLUMN IF NOT EXISTS data_fetched_at TIMESTAMPTZ DEFAULT NOW();
ALTER TABLE credit_cards ADD COLUMN IF NOT EXISTS fuel_multiplier NUMERIC(6, 2) DEFAULT 1.0;
ALTER TABLE credit_cards ADD COLUMN IF NOT EXISTS utilities_multiplier NUMERIC(6, 2) DEFAULT 1.0;
ALTER TABLE credit_cards ADD COLUMN IF NOT EXISTS emi_multiplier NUMERIC(6, 2) DEFAULT 1.0;

-- Signup bonus value in the card's own currency. The *_usd column kept being
-- filled with INR figures, which then rendered as "$5,000" for Indian cards.
ALTER TABLE credit_cards ADD COLUMN IF NOT EXISTS signup_bonus_value_local NUMERIC(12, 2);

-- ============================================================
-- Unknown ≠ zero: relax the Phase 1 NOT NULL / DEFAULT 0 columns
-- ============================================================
ALTER TABLE credit_cards ALTER COLUMN annual_fee              DROP NOT NULL;
ALTER TABLE credit_cards ALTER COLUMN annual_fee              DROP DEFAULT;
ALTER TABLE credit_cards ALTER COLUMN regular_apr_low         DROP NOT NULL;
ALTER TABLE credit_cards ALTER COLUMN regular_apr_low         DROP DEFAULT;
ALTER TABLE credit_cards ALTER COLUMN regular_apr_high        DROP NOT NULL;
ALTER TABLE credit_cards ALTER COLUMN regular_apr_high        DROP DEFAULT;
ALTER TABLE credit_cards ALTER COLUMN signup_bonus_value_usd  DROP DEFAULT;
ALTER TABLE credit_cards ALTER COLUMN foreign_transaction_fee DROP DEFAULT;
ALTER TABLE credit_cards ALTER COLUMN joining_fee             DROP DEFAULT;

-- APR percentages can exceed NUMERIC(5,2) once monthly rates are annualised
ALTER TABLE credit_cards ALTER COLUMN regular_apr_low  TYPE NUMERIC(6, 2);
ALTER TABLE credit_cards ALTER COLUMN regular_apr_high TYPE NUMERIC(6, 2);

-- The CHECK on credit_score_required rejected off-vocabulary values (e.g.
-- "750+"), and a single bad row failed the whole upsert batch. Values are
-- normalised in app/models.py now; NULL is allowed for "not stated".
ALTER TABLE credit_cards DROP CONSTRAINT IF EXISTS credit_cards_credit_score_required_check;
ALTER TABLE credit_cards ALTER COLUMN credit_score_required DROP DEFAULT;
ALTER TABLE credit_cards
    ADD CONSTRAINT credit_cards_credit_score_required_check
    CHECK (credit_score_required IS NULL
           OR credit_score_required IN ('Excellent', 'Good', 'Fair', 'Poor'));

-- ============================================================
-- Search-agent cache ledger
-- ============================================================
-- One row per (region, card_type) slice. Scoping the TTL this way stops a
-- single "fuel cards" search from marking an entire region fresh, and
-- recording cards_found = 0 gives failing slices a backoff instead of
-- re-searching on every message.
CREATE TABLE IF NOT EXISTS search_cache (
    region      TEXT        NOT NULL,
    card_type   TEXT        NOT NULL DEFAULT '_generic',
    fetched_at  TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    cards_found INTEGER     NOT NULL DEFAULT 0,
    PRIMARY KEY (region, card_type)
);

-- The backend writes this ledger with the anon key, same as credit_cards.
-- Supabase turns RLS on for new tables, which silently rejected every write
-- ("new row violates row-level security policy") — the agent then kept
-- re-searching because nothing ever recorded that a search had completed.
-- Matches the credit_cards posture; tighten both together when enabling RLS.
ALTER TABLE search_cache DISABLE ROW LEVEL SECURITY;

-- ============================================================
-- Indexes for common query patterns
-- ============================================================
CREATE INDEX IF NOT EXISTS idx_cards_annual_fee   ON credit_cards (annual_fee);
CREATE INDEX IF NOT EXISTS idx_cards_apr_low      ON credit_cards (regular_apr_low);
CREATE INDEX IF NOT EXISTS idx_cards_lounge       ON credit_cards (lounge_access);
CREATE INDEX IF NOT EXISTS idx_cards_issuer       ON credit_cards (issuer);
CREATE INDEX IF NOT EXISTS idx_cards_region       ON credit_cards (region);
CREATE INDEX IF NOT EXISTS idx_cards_fetched_at   ON credit_cards (data_fetched_at);
CREATE INDEX IF NOT EXISTS idx_cards_region_fee   ON credit_cards (region, annual_fee);

-- ============================================================
-- Data repair for rows written under the old "unknown = 0" rule
-- ============================================================
-- A 0–0% APR range is not a real product; it was the extractor's placeholder
-- for "not mentioned". Null it so the prompt stops reporting 0% interest.
UPDATE credit_cards
   SET regular_apr_low = NULL, regular_apr_high = NULL
 WHERE COALESCE(regular_apr_low, 0) = 0
   AND COALESCE(regular_apr_high, 0) = 0;

-- Indian cards never had a meaningful USD bonus value; move any figure to the
-- local-currency column so it renders with a ₹ sign.
UPDATE credit_cards
   SET signup_bonus_value_local = signup_bonus_value_usd,
       signup_bonus_value_usd   = NULL
 WHERE region = 'IN'
   AND signup_bonus_value_usd IS NOT NULL
   AND signup_bonus_value_local IS NULL;

UPDATE credit_cards SET signup_bonus_value_usd = NULL
 WHERE region = 'IN' AND signup_bonus_value_usd = 0;

-- ============================================================
-- Row-Level Security (enable for production)
-- ============================================================
-- ALTER TABLE credit_cards ENABLE ROW LEVEL SECURITY;
-- CREATE POLICY "public read" ON credit_cards FOR SELECT USING (true);
-- CREATE POLICY "service write" ON credit_cards FOR ALL
--   USING (auth.role() = 'service_role');
