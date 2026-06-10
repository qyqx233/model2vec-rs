use std::{fs, path::Path};

use anyhow::Context;
use rusqlite::Connection;
use serde::Serialize;

pub fn create_hospital_catalog_schema(conn: &Connection) -> anyhow::Result<()> {
    conn.execute_batch(
        "
        CREATE TABLE IF NOT EXISTS hospital_documents (
            id TEXT PRIMARY KEY,
            canonical_name TEXT NOT NULL,
            province TEXT,
            city TEXT,
            district TEXT,
            type_ TEXT,
            tier TEXT,
            rating TEXT
        );

        CREATE INDEX IF NOT EXISTS idx_hospital_location
            ON hospital_documents (province, city, district);

        CREATE VIRTUAL TABLE IF NOT EXISTS hospital_documents_fts USING fts5(
            id UNINDEXED,
            canonical_terms,
            alias_terms,
            tokenize = 'unicode61 remove_diacritics 2'
        );

        CREATE TABLE IF NOT EXISTS hospital_aliases (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            hospital_id TEXT NOT NULL,
            alias_name TEXT NOT NULL,
            alias_type TEXT NOT NULL,
            is_active INTEGER NOT NULL DEFAULT 1,
            source TEXT NOT NULL,
            UNIQUE(hospital_id, alias_name)
        );

        CREATE INDEX IF NOT EXISTS idx_hospital_alias_lookup
            ON hospital_aliases (alias_name);

        CREATE INDEX IF NOT EXISTS idx_hospital_alias_hospital
            ON hospital_aliases (hospital_id);
        ",
    )
    .context("failed to create hospital catalog schema")
}

pub fn create_insurer_hospital_schema(conn: &Connection) -> anyhow::Result<()> {
    conn.execute_batch(
        "
        CREATE TABLE IF NOT EXISTS insurer_hospital_documents (
            id TEXT PRIMARY KEY,
            insurer_id TEXT NOT NULL,
            canonical_code TEXT NOT NULL,
            canonical_name TEXT NOT NULL,
            province TEXT,
            city TEXT,
            district TEXT,
            tier TEXT,
            rating TEXT,
            ownership TEXT,
            standard_hospital_id TEXT,
            standard_hospital_name TEXT,
            updated_at TEXT
        );

        CREATE INDEX IF NOT EXISTS idx_insurer_hospital_code
            ON insurer_hospital_documents (insurer_id, canonical_code);

        CREATE INDEX IF NOT EXISTS idx_insurer_hospital_location
            ON insurer_hospital_documents (insurer_id, province, city, district);

        CREATE INDEX IF NOT EXISTS idx_insurer_hospital_standard
            ON insurer_hospital_documents (standard_hospital_id);

        CREATE VIRTUAL TABLE IF NOT EXISTS insurer_hospital_documents_fts USING fts5(
            id UNINDEXED,
            canonical_terms,
            tokenize = 'unicode61 remove_diacritics 2'
        );

        CREATE TABLE IF NOT EXISTS insurer_hospital_answers (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            insurer_id TEXT NOT NULL,
            query_name TEXT NOT NULL,
            matched_insurer_hospital_id TEXT NOT NULL,
            matched_insurer_hospital_code TEXT NOT NULL,
            matched_insurer_hospital_name TEXT NOT NULL,
            standard_hospital_id TEXT,
            standard_hospital_name TEXT,
            answer_type TEXT NOT NULL,
            source TEXT NOT NULL,
            confidence INTEGER NOT NULL,
            UNIQUE(insurer_id, query_name)
        );

        CREATE INDEX IF NOT EXISTS idx_insurer_hospital_answers_lookup
            ON insurer_hospital_answers (insurer_id, query_name);

        CREATE INDEX IF NOT EXISTS idx_insurer_hospital_answers_target
            ON insurer_hospital_answers (matched_insurer_hospital_id);
        ",
    )
    .context("failed to create insurer hospital schema")
}

#[derive(Serialize)]
struct SqliteMeta<'a> {
    domain: &'a str,
    backend: &'a str,
    version: u32,
}

pub fn write_meta(path: &Path, domain: &str, backend: &str, version: u32) -> anyhow::Result<()> {
    let meta = SqliteMeta {
        domain,
        backend,
        version,
    };
    let json = serde_json::to_vec_pretty(&meta).context("failed to encode sqlite meta json")?;
    fs::write(path, json).with_context(|| format!("failed to write {}", path.display()))
}
