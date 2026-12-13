ALTER TABLE outbound_events ALTER COLUMN reminder_id DROP NOT NULL;
ALTER TABLE outbound_events DROP CONSTRAINT outbound_events_kind_check;
ALTER TABLE outbound_events
    ADD COLUMN local_date date,
    ADD COLUMN briefing_timezone text,
    ADD COLUMN briefing_revision bigint,
    ADD CONSTRAINT outbound_kind_data CHECK (
        (kind = 'reminder' AND reminder_id IS NOT NULL
            AND num_nonnulls(local_date, briefing_timezone, briefing_revision) = 0)
        OR
        (kind = 'briefing' AND reminder_id IS NULL
            AND num_nonnulls(local_date, briefing_timezone, briefing_revision) = 3
            AND char_length(briefing_timezone) BETWEEN 1 AND 128
            AND briefing_revision >= 0)
    ),
    ADD UNIQUE (kind, bot_id, actor_id, local_date);

CREATE INDEX notification_briefing_enabled ON notification_preferences (bot_id, actor_id)
    WHERE briefing_enabled_at IS NOT NULL;
CREATE INDEX outbound_briefing_pending ON outbound_events (bot_id, actor_id, id)
    WHERE kind = 'briefing' AND status IN ('pending', 'retry_wait');
