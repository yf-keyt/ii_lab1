ALTER TABLE assistant_users ADD COLUMN timezone text
    CHECK (char_length(timezone) BETWEEN 1 AND 128);
