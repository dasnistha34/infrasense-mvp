CREATE EXTENSION IF NOT EXISTS postgis;

CREATE TABLE IF NOT EXISTS assets (
  id SERIAL PRIMARY KEY,
  category VARCHAR(32) NOT NULL CHECK (category IN ('drain', 'road', 'streetlight')),
  ward_code VARCHAR(32) NOT NULL,
  installed_year INT,
  geom GEOGRAPHY(Point, 4326) NOT NULL
);

CREATE TABLE IF NOT EXISTS complaints (
  id SERIAL PRIMARY KEY,
  asset_id INT REFERENCES assets(id) ON DELETE SET NULL,
  category VARCHAR(32) NOT NULL,
  description TEXT NOT NULL,
  status VARCHAR(24) NOT NULL DEFAULT 'open',
  estimated_cost NUMERIC(12, 2) NOT NULL DEFAULT 0,
  complaint_count INT NOT NULL DEFAULT 1,
  repeat_failures INT NOT NULL DEFAULT 0,
  rainfall_mm NUMERIC(6, 2) NOT NULL DEFAULT 0,
  near_school_or_hospital BOOLEAN NOT NULL DEFAULT FALSE,
  cluster_id INT,
  cascade_lift NUMERIC(5, 2) NOT NULL DEFAULT 0,
  risk_score NUMERIC(5, 2) NOT NULL DEFAULT 0,
  triage_status VARCHAR(20) NOT NULL DEFAULT 'watch',
  model_version VARCHAR(32) NOT NULL DEFAULT 'formula-baseline-v1',
  shap_json JSONB,
  approved_by VARCHAR(120),
  photo_url TEXT,
  proof_photo_url TEXT,
  geom GEOGRAPHY(Point, 4326) NOT NULL,
  created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_complaints_geom ON complaints USING GIST (geom);