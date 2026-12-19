CREATE TABLE delivery_jobs (
    seq bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    bot_id bigint NOT NULL CHECK (bot_id > 0),
    update_id bigint NOT NULL CHECK (update_id >= 0),
    owner_id bigint NOT NULL CHECK (owner_id > 0),
    message_id bigint NOT NULL,
    body text,
    callback_id text,
    state text NOT NULL DEFAULT 'queued'
        CHECK (state IN ('queued','working','ready','sending','failed','done')),
    payload jsonb,
    part integer NOT NULL DEFAULT 0 CHECK (part >= 0),
    attempts integer NOT NULL DEFAULT 0 CHECK (attempts >= 0),
    due timestamptz NOT NULL DEFAULT clock_timestamp(),
    created timestamptz NOT NULL DEFAULT clock_timestamp(),
    original_update bigint,
    UNIQUE (bot_id,update_id),
    CHECK ((state='queued') = (body IS NOT NULL)),
    CHECK ((state IN ('ready','sending','failed')) = (payload IS NOT NULL))
);

CREATE INDEX delivery_active ON delivery_jobs(bot_id,owner_id,seq)
    WHERE state NOT IN ('failed','done');
CREATE INDEX delivery_failed ON delivery_jobs(bot_id,owner_id,seq DESC)
    WHERE state='failed';
CREATE INDEX delivery_cleanup ON delivery_jobs(created);
ALTER TABLE agent_decisions ADD COLUMN update_id bigint,
    ADD COLUMN delivery text CHECK (delivery IN ('pending','sent','failed','interrupted'));
CREATE INDEX decision_update ON agent_decisions(bot_id,update_id) WHERE update_id IS NOT NULL;
