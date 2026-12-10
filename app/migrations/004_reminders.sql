CREATE TABLE pending_reminders (
    id uuid PRIMARY KEY,
    bot_id bigint NOT NULL CHECK (bot_id > 0),
    update_id bigint NOT NULL CHECK (update_id >= 0),
    owner_id bigint NOT NULL REFERENCES assistant_users(user_id),
    text text NOT NULL CHECK (char_length(text) BETWEEN 1 AND 500),
    remind_at timestamptz NOT NULL,
    timezone text NOT NULL CHECK (char_length(timezone) BETWEEN 1 AND 128),
    expires_at timestamptz NOT NULL,
    state text NOT NULL DEFAULT 'pending'
        CHECK (state IN ('pending', 'confirmed', 'completed', 'cancelled', 'expired')),
    proof_hash text CHECK (proof_hash ~ '^[0-9a-f]{64}$'),
    UNIQUE (bot_id, update_id),
    UNIQUE (id, owner_id),
    CHECK ((state IN ('confirmed', 'completed')) = (proof_hash IS NOT NULL))
);
CREATE UNIQUE INDEX pending_reminders_one_proposal
    ON pending_reminders (bot_id, owner_id) WHERE state = 'pending';

CREATE TABLE reminders (
    id uuid PRIMARY KEY,
    action_id uuid NOT NULL UNIQUE,
    owner_id bigint NOT NULL,
    text text NOT NULL CHECK (char_length(text) BETWEEN 1 AND 500),
    remind_at timestamptz NOT NULL,
    timezone text NOT NULL,
    FOREIGN KEY (action_id, owner_id) REFERENCES pending_reminders (id, owner_id)
);
CREATE INDEX reminders_owner_time ON reminders (owner_id, remind_at);

CREATE FUNCTION public.consume_reminder(
    action uuid, presented_hash text, reminder_text text, requested_at timestamptz
) RETURNS TABLE (outcome text, reminder_id uuid, remind_at timestamptz, timezone text, created boolean)
LANGUAGE plpgsql SECURITY DEFINER
SET search_path = pg_catalog, pg_temp
AS $$
DECLARE
    proposal public.pending_reminders%ROWTYPE;
    saved public.reminders%ROWTYPE;
BEGIN
    SELECT p.* INTO proposal FROM public.pending_reminders p WHERE p.id = action FOR UPDATE;
    IF NOT FOUND OR proposal.proof_hash IS NULL OR presented_hash IS NULL
        OR proposal.proof_hash <> presented_hash
        OR proposal.text IS DISTINCT FROM reminder_text
        OR proposal.remind_at IS DISTINCT FROM requested_at THEN
        RETURN QUERY SELECT 'denied', NULL::uuid, NULL::timestamptz, NULL::text, false;
        RETURN;
    END IF;
    IF proposal.state = 'completed' THEN
        SELECT r.* INTO STRICT saved FROM public.reminders r WHERE r.action_id = action;
        RETURN QUERY SELECT 'ok', saved.id, saved.remind_at, saved.timezone, false;
        RETURN;
    END IF;
    IF proposal.state <> 'confirmed' THEN
        RETURN QUERY SELECT 'denied', NULL::uuid, NULL::timestamptz, NULL::text, false;
        RETURN;
    END IF;
    IF LEAST(proposal.expires_at, proposal.remind_at) <= clock_timestamp() THEN
        UPDATE public.pending_reminders SET state = 'expired', proof_hash = NULL WHERE id = action;
        RETURN QUERY SELECT 'expired', NULL::uuid, NULL::timestamptz, NULL::text, false;
        RETURN;
    END IF;
    INSERT INTO public.reminders (id, action_id, owner_id, text, remind_at, timezone)
        VALUES (gen_random_uuid(), action, proposal.owner_id, proposal.text,
                proposal.remind_at, proposal.timezone)
        RETURNING * INTO saved;
    UPDATE public.pending_reminders SET state = 'completed' WHERE id = action;
    RETURN QUERY SELECT 'ok', saved.id, saved.remind_at, saved.timezone, true;
END
$$;
REVOKE ALL ON FUNCTION public.consume_reminder(uuid, text, text, timestamptz) FROM PUBLIC;
