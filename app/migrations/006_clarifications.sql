ALTER TABLE assistant_users
    ADD COLUMN timezone_revision bigint NOT NULL DEFAULT 0 CHECK (timezone_revision >= 0);

CREATE TABLE agent_clarifications (
    bot_id bigint NOT NULL CHECK (bot_id > 0),
    owner_id bigint NOT NULL REFERENCES assistant_users(user_id) ON DELETE CASCADE,
    update_id bigint NOT NULL CHECK (update_id >= 0),
    request text NOT NULL CHECK (char_length(request) BETWEEN 1 AND 4096),
    question text NOT NULL CHECK (char_length(question) BETWEEN 1 AND 500),
    expires_at timestamptz NOT NULL,
    PRIMARY KEY (bot_id, owner_id)
);
