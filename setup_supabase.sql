-- Run this in Supabase SQL Editor (supabase.com > your project > SQL Editor)
CREATE TABLE live_predictions (
    event_id TEXT PRIMARY KEY,
    event_time TIMESTAMPTZ,
    user_id TEXT,
    user_session TEXT,
    category_code TEXT,
    brand TEXT,
    price DOUBLE PRECISION,
    event_type TEXT,
    prediction_probability DOUBLE PRECISION,
    predicted_class INTEGER,
    ingested_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX idx_ingested_at ON live_predictions (ingested_at DESC);
CREATE INDEX idx_user_session ON live_predictions (user_session);

ALTER TABLE live_predictions ENABLE ROW LEVEL SECURITY;

CREATE POLICY "Allow all operations" ON live_predictions
    FOR ALL USING (true) WITH CHECK (true);
