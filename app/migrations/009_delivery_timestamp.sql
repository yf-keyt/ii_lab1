-- Keep the source time separate from queue age and backoff deadlines.
-- Entries already persisted by Lab 2 retain their ingestion time as a fallback.
ALTER TABLE delivery_jobs ADD COLUMN message_date timestamptz;
-- Lab 2 accepted only private updates where chat and actor IDs matched.
ALTER TABLE delivery_jobs ADD COLUMN chat_id bigint CHECK (chat_id > 0);
