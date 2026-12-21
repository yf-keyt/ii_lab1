-- Старые уточнения без достоверной даты исходного сообщения не возобновляем.
-- Их обычный срок хранения остаётся прежним.
ALTER TABLE agent_clarifications ADD COLUMN reference_at timestamptz;
