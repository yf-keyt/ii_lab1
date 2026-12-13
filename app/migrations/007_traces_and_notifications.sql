CREATE TABLE traces (
    trace_id uuid PRIMARY KEY,
    request_id uuid NOT NULL UNIQUE,
    bot_id bigint NOT NULL CHECK (bot_id > 0),
    actor_id bigint NOT NULL REFERENCES assistant_users(user_id),
    started_at timestamptz NOT NULL,
    status text NOT NULL CHECK (status IN ('success','clarify','not_found','failed','cancelled'))
);
CREATE INDEX traces_owner_latest ON traces (bot_id, actor_id, started_at DESC, trace_id DESC);
CREATE INDEX traces_expiry ON traces (started_at, trace_id);

CREATE TABLE spans (
    trace_id uuid NOT NULL REFERENCES traces(trace_id) ON DELETE CASCADE,
    span_id uuid NOT NULL,
    parent_span_id uuid,
    position smallint NOT NULL CHECK (position BETWEEN 0 AND 63),
    component text NOT NULL CHECK (component IN (
        'assistant','supervisor','router','dialogue','schedule','knowledge','lifestyle','llm','mcp'
    )),
    operation text NOT NULL CHECK (operation IN (
        'request','route','answer','classify','complete','discover','call_tool','read_resource'
    )),
    started_at timestamptz NOT NULL,
    duration_ms bigint NOT NULL CHECK (duration_ms >= 0),
    status text NOT NULL CHECK (status IN ('success','clarify','not_found','failed','cancelled')),
    tool_name text CHECK (tool_name IN ('get_schedule','get_weather','search_materials','add_reminder')),
    model_name text CHECK (model_name ~ '^[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}$'),
    input_tokens bigint CHECK (input_tokens >= 0),
    output_tokens bigint CHECK (output_tokens >= 0),
    error_code text CHECK (error_code ~ '^[a-z][a-z0-9_]{0,63}$'),
    PRIMARY KEY (trace_id, span_id),
    UNIQUE (trace_id, position),
    FOREIGN KEY (trace_id, parent_span_id) REFERENCES spans (trace_id, span_id)
        DEFERRABLE INITIALLY DEFERRED
);

CREATE TABLE notification_preferences (
    bot_id bigint NOT NULL CHECK (bot_id > 0),
    actor_id bigint NOT NULL REFERENCES assistant_users(user_id),
    destination_chat_id bigint NOT NULL CHECK (destination_chat_id > 0),
    destination_observed_at timestamptz NOT NULL,
    destination_update_id bigint NOT NULL CHECK (destination_update_id >= 0),
    city_id bigint CHECK (city_id > 0),
    city_label text CHECK (char_length(city_label) BETWEEN 1 AND 640),
    latitude double precision CHECK (latitude BETWEEN -90 AND 90),
    longitude double precision CHECK (longitude BETWEEN -180 AND 180),
    briefing_enabled_at timestamptz,
    briefing_revision bigint NOT NULL DEFAULT 0 CHECK (briefing_revision >= 0),
    PRIMARY KEY (bot_id, actor_id),
    CHECK (num_nonnulls(city_id, city_label, latitude, longitude) IN (0, 4)),
    CHECK (briefing_enabled_at IS NULL OR city_id IS NOT NULL)
);

CREATE TABLE notification_city_choices (
    id uuid NOT NULL UNIQUE,
    bot_id bigint NOT NULL,
    actor_id bigint NOT NULL,
    destination_chat_id bigint NOT NULL CHECK (destination_chat_id > 0),
    query text NOT NULL CHECK (char_length(query) BETWEEN 1 AND 100),
    expires_at timestamptz NOT NULL,
    place_ids bigint[] NOT NULL DEFAULT '{}',
    place_labels text[] NOT NULL DEFAULT '{}',
    PRIMARY KEY (bot_id, actor_id),
    FOREIGN KEY (bot_id, actor_id) REFERENCES notification_preferences(bot_id, actor_id)
        ON DELETE CASCADE,
    CHECK (cardinality(place_ids) <= 8 AND cardinality(place_ids) = cardinality(place_labels))
);
CREATE INDEX notification_city_choices_expiry ON notification_city_choices (expires_at, id);
