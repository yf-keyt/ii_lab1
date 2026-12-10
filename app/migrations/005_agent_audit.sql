CREATE TABLE agent_decisions (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    bot_id bigint NOT NULL CHECK (bot_id > 0),
    owner_id bigint NOT NULL REFERENCES assistant_users(user_id),
    observed_at timestamptz NOT NULL,
    duration_ms integer NOT NULL CHECK (duration_ms >= 0),
    action text NOT NULL CHECK (action IN ('respond','clarify','read','prepare','confirm','refused')),
    tools text[] NOT NULL CHECK (tools <@ ARRAY['get_weather','get_schedule','add_reminder']),
    arguments text NOT NULL CHECK (char_length(arguments) <= 300),
    verification text NOT NULL CHECK (verification IN ('passed','failed','not_required')),
    outcome text NOT NULL CHECK (outcome IN ('ok','pending','clarify','failed','unavailable','rejected')),
    reason text NOT NULL CHECK (char_length(reason) BETWEEN 1 AND 64)
);
CREATE INDEX agent_decisions_owner_latest ON agent_decisions (bot_id, owner_id, id DESC);

CREATE TABLE weather_choices (
    id uuid PRIMARY KEY,
    bot_id bigint NOT NULL CHECK (bot_id > 0),
    owner_id bigint NOT NULL REFERENCES assistant_users(user_id),
    city text NOT NULL CHECK (char_length(city) BETWEEN 1 AND 100),
    location_ids bigint[] NOT NULL CHECK (cardinality(location_ids) BETWEEN 2 AND 100),
    expires_at timestamptz NOT NULL,
    UNIQUE (bot_id, owner_id)
);
