CREATE TABLE notebook (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    name_key TEXT NOT NULL UNIQUE,
    embedding_model TEXT NOT NULL,
    collection TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL
);

CREATE TABLE source (
    id TEXT PRIMARY KEY,
    notebook_id TEXT NOT NULL REFERENCES notebook ON DELETE CASCADE,
    kind TEXT NOT NULL CHECK (kind = 'pdf'),
    filename TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    pages INTEGER NOT NULL,
    skipped_pages TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE (notebook_id, sha256)
);

CREATE TABLE message (
    id TEXT PRIMARY KEY,
    notebook_id TEXT NOT NULL REFERENCES notebook ON DELETE CASCADE,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    text TEXT NOT NULL,
    citations TEXT,
    model TEXT,
    created_at TEXT NOT NULL
);

CREATE INDEX source_notebook ON source(notebook_id);
CREATE INDEX message_notebook_time ON message(notebook_id, created_at);
