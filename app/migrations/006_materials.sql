CREATE TABLE public.material_index (
    singleton boolean PRIMARY KEY DEFAULT true CHECK (singleton),
    version text NOT NULL CHECK (version ~ '^[0-9a-f]{64}$')
);

CREATE TABLE public.material_sections (
    document_id text NOT NULL,
    section_id text NOT NULL,
    search_vector tsvector NOT NULL,
    PRIMARY KEY (document_id, section_id)
);

CREATE INDEX material_sections_search_idx ON public.material_sections USING gin (search_vector);

ALTER TABLE public.agent_decisions DROP CONSTRAINT agent_decisions_tools_check;
ALTER TABLE public.agent_decisions ADD CONSTRAINT agent_decisions_tools_check
    CHECK (tools <@ ARRAY['get_weather','get_schedule','add_reminder','search_materials']);
