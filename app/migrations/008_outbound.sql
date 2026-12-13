CREATE INDEX reminders_due ON reminders (remind_at, id);

CREATE TABLE outbound_events (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    kind text NOT NULL CHECK (kind = 'reminder'),
    reminder_id uuid NOT NULL REFERENCES reminders(id),
    bot_id bigint NOT NULL CHECK (bot_id > 0),
    actor_id bigint NOT NULL REFERENCES assistant_users(user_id),
    due_at timestamptz NOT NULL,
    deadline_at timestamptz NOT NULL CHECK (deadline_at >= due_at),
    next_attempt_at timestamptz NOT NULL CHECK (next_attempt_at >= due_at),
    status text NOT NULL CHECK (
        status IN ('pending', 'sending', 'retry_wait', 'sent', 'failed', 'missed', 'cancelled')
    ),
    attempts smallint NOT NULL DEFAULT 0 CHECK (attempts BETWEEN 0 AND 3),
    lease_owner uuid,
    lease_token uuid,
    lease_until timestamptz,
    sent_at timestamptz,
    telegram_message_id bigint CHECK (telegram_message_id > 0),
    error_code text CHECK (error_code ~ '^[a-z][a-z0-9_]{0,63}$'),
    UNIQUE (kind, reminder_id),
    CHECK (
        (status = 'sending' AND num_nonnulls(lease_owner, lease_token, lease_until) = 3)
        OR (status <> 'sending' AND num_nonnulls(lease_owner, lease_token, lease_until) = 0)
    ),
    CHECK (
        (status = 'sent' AND num_nonnulls(sent_at, telegram_message_id) = 2)
        OR (status <> 'sent' AND num_nonnulls(sent_at, telegram_message_id) = 0)
    )
);
CREATE INDEX outbound_ready ON outbound_events (bot_id, next_attempt_at, due_at, id)
    WHERE status IN ('pending', 'retry_wait');
CREATE INDEX outbound_deadline ON outbound_events (bot_id, deadline_at, id)
    WHERE status IN ('pending', 'retry_wait');
CREATE INDEX outbound_expired_lease ON outbound_events (bot_id, lease_until, id)
    WHERE status = 'sending';

CREATE TABLE outbound_attempts (
    event_id uuid NOT NULL REFERENCES outbound_events(id) ON DELETE CASCADE,
    number smallint NOT NULL CHECK (number BETWEEN 1 AND 3),
    token uuid NOT NULL UNIQUE,
    claimed_at timestamptz NOT NULL,
    send_started_at timestamptz,
    finished_at timestamptz,
    outcome text NOT NULL CHECK (
        outcome IN ('leased', 'sending', 'sent', 'retryable', 'permanent', 'unknown', 'skipped')
    ),
    error_code text CHECK (error_code ~ '^[a-z][a-z0-9_]{0,63}$'),
    PRIMARY KEY (event_id, number),
    CHECK ((outcome IN ('leased', 'sending')) = (finished_at IS NULL)),
    CHECK (outcome NOT IN ('sending', 'sent', 'retryable', 'permanent', 'unknown')
        OR send_started_at IS NOT NULL)
);
