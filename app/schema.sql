CREATE TABLE IF NOT EXISTS lab_schema_version (
    version integer PRIMARY KEY
);
CREATE TABLE IF NOT EXISTS assistant_users (
    user_id bigint PRIMARY KEY,
    mode text NOT NULL DEFAULT 'study' CHECK (mode IN ('study', 'translate', 'review')),
    temperature numeric(2,1) NOT NULL DEFAULT 0.3
        CHECK (temperature IN (0.0, 0.3, 0.7, 1.0))
);
CREATE TABLE IF NOT EXISTS assistant_turns (
    id bigserial PRIMARY KEY,
    user_id bigint NOT NULL REFERENCES assistant_users(user_id) ON DELETE CASCADE,
    user_text text NOT NULL,
    assistant_text text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS assistant_turns_user_order ON assistant_turns (user_id, id DESC);
ALTER TABLE assistant_users ADD COLUMN IF NOT EXISTS translation_language text
    CHECK (char_length(translation_language) BETWEEN 2 AND 40);
DELETE FROM lab_schema_version WHERE version=1;
INSERT INTO lab_schema_version (version) VALUES (2) ON CONFLICT DO NOTHING;

-- Additive tables for lab1-v3. The shared dialogue schema stays at v2.
CREATE TABLE IF NOT EXISTS lab1_inbox (
    seq bigserial PRIMARY KEY,
    bot bigint NOT NULL,
    update_id bigint NOT NULL,
    owner bigint NOT NULL,
    message_id bigint NOT NULL,
    body text,
    state text NOT NULL DEFAULT 'queued'
        CHECK(state IN ('queued','generating','ready','sending','done','failed')),
    payload jsonb,
    part integer NOT NULL DEFAULT 0 CHECK(part>=0),
    attempts integer NOT NULL DEFAULT 0,
    due timestamptz NOT NULL DEFAULT now(),
    created timestamptz NOT NULL DEFAULT now(),
    UNIQUE(bot,update_id)
);
CREATE INDEX IF NOT EXISTS lab1_work ON lab1_inbox(bot,owner,seq)
    WHERE state NOT IN ('done','failed');
CREATE TABLE IF NOT EXISTS lab1_calls (
    request bigint PRIMARY KEY REFERENCES lab1_inbox(seq) ON DELETE CASCADE,
    owner bigint NOT NULL,
    at_time timestamptz NOT NULL DEFAULT clock_timestamp()
);
CREATE INDEX IF NOT EXISTS lab1_calls_time ON lab1_calls(at_time);
CREATE TABLE IF NOT EXISTS lab1_cooldown (
    id integer PRIMARY KEY CHECK(id=1),
    until_time timestamptz NOT NULL
);
