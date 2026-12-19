ALTER TABLE weather_choices
    DROP CONSTRAINT weather_choices_bot_id_owner_id_key,
    DROP CONSTRAINT weather_choices_location_ids_check,
    ADD COLUMN slot smallint NOT NULL DEFAULT 0 CHECK (slot IN (0,1)),
    ADD COLUMN labels text[],
    ADD COLUMN update_id bigint,
    ADD UNIQUE (bot_id, owner_id, slot),
    ADD CHECK (cardinality(location_ids) BETWEEN 1 AND 100),
    ADD CHECK (labels IS NULL OR cardinality(labels)=cardinality(location_ids));
