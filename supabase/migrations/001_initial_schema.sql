-- Monte Carlo Option Pricing Lab - Initial Schema
-- Tables for pricing runs, API keys, and usage tracking

-- Enable UUID extension
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

-- ============================================
-- Table: pricing_runs
-- Stores historical pricing runs for users
-- ============================================
CREATE TABLE IF NOT EXISTS pricing_runs (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    user_id UUID NOT NULL REFERENCES auth.users(id) ON DELETE CASCADE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    request_json JSONB NOT NULL,
    result_json JSONB NOT NULL,
    runtime_ms FLOAT NOT NULL,
    engine_version VARCHAR(50) NOT NULL DEFAULT '0.1.0',

    -- Indexes
    CONSTRAINT pricing_runs_request_valid CHECK (request_json IS NOT NULL),
    CONSTRAINT pricing_runs_result_valid CHECK (result_json IS NOT NULL)
);

-- Index for user lookup and ordering
CREATE INDEX IF NOT EXISTS idx_pricing_runs_user_id ON pricing_runs(user_id);
CREATE INDEX IF NOT EXISTS idx_pricing_runs_created_at ON pricing_runs(created_at DESC);

-- Row Level Security
ALTER TABLE pricing_runs ENABLE ROW LEVEL SECURITY;

-- Users can only see their own pricing runs
CREATE POLICY "Users can view own pricing runs"
    ON pricing_runs FOR SELECT
    USING (auth.uid() = user_id);

-- Users can only insert their own pricing runs
CREATE POLICY "Users can insert own pricing runs"
    ON pricing_runs FOR INSERT
    WITH CHECK (auth.uid() = user_id);

-- Users can delete their own pricing runs
CREATE POLICY "Users can delete own pricing runs"
    ON pricing_runs FOR DELETE
    USING (auth.uid() = user_id);


-- ============================================
-- Table: api_keys
-- Stores API keys for programmatic access
-- ============================================
CREATE TABLE IF NOT EXISTS api_keys (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    user_id UUID NOT NULL REFERENCES auth.users(id) ON DELETE CASCADE,
    name VARCHAR(255) NOT NULL,
    hashed_key VARCHAR(255) NOT NULL,
    key_prefix VARCHAR(10) NOT NULL,
    scopes TEXT[] NOT NULL DEFAULT ARRAY['read', 'write'],
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    last_used_at TIMESTAMPTZ,
    expires_at TIMESTAMPTZ,
    revoked_at TIMESTAMPTZ,

    -- Constraints
    CONSTRAINT api_keys_name_length CHECK (char_length(name) >= 1),
    CONSTRAINT api_keys_hashed_key_unique UNIQUE (hashed_key)
);

-- Index for key lookup and user
CREATE INDEX IF NOT EXISTS idx_api_keys_user_id ON api_keys(user_id);
CREATE INDEX IF NOT EXISTS idx_api_keys_hashed_key ON api_keys(hashed_key);

-- Row Level Security
ALTER TABLE api_keys ENABLE ROW LEVEL SECURITY;

-- Users can only see their own API keys
CREATE POLICY "Users can view own api keys"
    ON api_keys FOR SELECT
    USING (auth.uid() = user_id);

-- Users can only insert their own API keys
CREATE POLICY "Users can insert own api keys"
    ON api_keys FOR INSERT
    WITH CHECK (auth.uid() = user_id);

-- Users can update their own API keys (for revocation)
CREATE POLICY "Users can update own api keys"
    ON api_keys FOR UPDATE
    USING (auth.uid() = user_id);

-- Users can delete their own API keys
CREATE POLICY "Users can delete own api keys"
    ON api_keys FOR DELETE
    USING (auth.uid() = user_id);


-- ============================================
-- Table: api_usage
-- Tracks API usage for rate limiting and analytics
-- ============================================
CREATE TABLE IF NOT EXISTS api_usage (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    user_id UUID REFERENCES auth.users(id) ON DELETE SET NULL,
    api_key_id UUID REFERENCES api_keys(id) ON DELETE SET NULL,
    endpoint VARCHAR(255) NOT NULL,
    method VARCHAR(10) NOT NULL,
    status_code INTEGER NOT NULL,
    latency_ms FLOAT NOT NULL,
    request_size_bytes INTEGER,
    response_size_bytes INTEGER,
    ip_address INET,
    user_agent TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Index for analytics queries
CREATE INDEX IF NOT EXISTS idx_api_usage_user_id ON api_usage(user_id);
CREATE INDEX IF NOT EXISTS idx_api_usage_created_at ON api_usage(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_api_usage_endpoint ON api_usage(endpoint);

-- Row Level Security (admins only, or service role)
ALTER TABLE api_usage ENABLE ROW LEVEL SECURITY;

-- Users can view their own usage
CREATE POLICY "Users can view own api usage"
    ON api_usage FOR SELECT
    USING (auth.uid() = user_id);


-- ============================================
-- Function: Update last_used_at on API key usage
-- ============================================
CREATE OR REPLACE FUNCTION update_api_key_last_used()
RETURNS TRIGGER AS $$
BEGIN
    IF NEW.api_key_id IS NOT NULL THEN
        UPDATE api_keys
        SET last_used_at = NOW()
        WHERE id = NEW.api_key_id;
    END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql SECURITY DEFINER;

CREATE TRIGGER trigger_update_api_key_last_used
    AFTER INSERT ON api_usage
    FOR EACH ROW
    EXECUTE FUNCTION update_api_key_last_used();
