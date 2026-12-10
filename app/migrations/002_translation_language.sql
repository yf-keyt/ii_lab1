ALTER TABLE assistant_users ADD COLUMN IF NOT EXISTS translation_language text
    CHECK (char_length(translation_language) BETWEEN 2 AND 40);
