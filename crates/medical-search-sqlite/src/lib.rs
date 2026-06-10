mod schema;
mod tokenizer;

use std::{
    collections::HashSet,
    fs,
    io::{BufRead, BufReader},
    path::{Path, PathBuf},
    sync::{mpsc, Arc},
    thread,
};

use anyhow::{bail, Context};
use jieba_rs::Jieba;
use r2d2::{Pool, PooledConnection};
use r2d2_sqlite::SqliteConnectionManager;
use rusqlite::{params, params_from_iter, Connection, OptionalExtension, Transaction};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{
    schema::{create_hospital_catalog_schema, create_insurer_hospital_schema, write_meta},
    tokenizer::{
        build_match_query, compact_text, index_terms, index_terms_with_pretokenized, normalize_storage_text,
        query_terms, search_terms as build_search_terms,
    },
};

const SQLITE_FILE_NAME: &str = "index.sqlite3";
const SQLITE_META_NAME: &str = "meta.json";
const SQLITE_BACKEND_NAME: &str = "sqlite-fts5";
const SQLITE_BACKEND_VERSION: u32 = 1;
const DEFAULT_IMPORT_BATCH_SIZE: usize = 1_000;
const DEFAULT_SQLITE_POOL_MAX_SIZE: u32 = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SqliteDomain {
    Hospital,
    InsurerHospital,
}

impl SqliteDomain {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Hospital => "hospital",
            Self::InsurerHospital => "insurer-hospital",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SqliteDocument {
    pub id: String,
    pub canonical_name: String,
    #[serde(default)]
    pub aliases: Vec<String>,
    #[serde(default)]
    pub payload: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IndexedDocument {
    pub id: String,
    pub canonical_name: String,
    pub aliases: Vec<String>,
    pub payload: Value,
    pub canonical_name_raw: String,
    pub canonical_terms: Vec<String>,
    pub alias_terms: Vec<String>,
    pub search_terms: Vec<String>,
}

impl IndexedDocument {
    pub fn from_document(doc: SqliteDocument, jieba: &Jieba) -> Self {
        let canonical_name_raw = compact_text(&doc.canonical_name);
        let canonical_terms = index_terms(&doc.canonical_name, jieba);

        let mut alias_terms = Vec::new();
        let mut alias_seen = HashSet::new();
        for alias in &doc.aliases {
            for token in index_terms(alias, jieba) {
                if alias_seen.insert(token.clone()) {
                    alias_terms.push(token);
                }
            }
        }

        let search_terms = build_search_terms(&doc.canonical_name, &doc.aliases, jieba);

        Self {
            id: doc.id,
            canonical_name: doc.canonical_name,
            aliases: doc.aliases,
            payload: doc.payload,
            canonical_name_raw,
            canonical_terms,
            alias_terms,
            search_terms,
        }
    }

    pub fn document(&self) -> SqliteDocument {
        SqliteDocument {
            id: self.id.clone(),
            canonical_name: self.canonical_name.clone(),
            aliases: self.aliases.clone(),
            payload: self.payload.clone(),
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct SqliteSearchHit {
    pub id: String,
    pub canonical_name: String,
    pub score: f32,
    pub payload: Value,
}

#[derive(Debug, Clone, Serialize)]
pub struct SqliteSearchResult {
    pub domain: String,
    pub query: String,
    pub normalized_query: String,
    pub hits: Vec<SqliteSearchHit>,
}

#[derive(Debug, Clone, Serialize)]
pub struct SqliteIndexInfo {
    pub domain: String,
    pub index_dir: String,
    pub sqlite_path: String,
    pub backend: String,
    pub backend_version: u32,
    pub document_count: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct RebuildStats {
    pub rows_read: u64,
    pub rows_indexed: u64,
}

#[derive(Clone)]
pub struct SqliteDb {
    sqlite_path: PathBuf,
    pool: Pool<SqliteConnectionManager>,
    jieba: &'static Jieba,
}

pub struct HospitalStore {
    inner: StoreInner,
}

pub struct InsurerHospitalStore {
    inner: StoreInner,
}

struct StoreInner {
    domain: SqliteDomain,
    db: SqliteDb,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SqliteInsurerHospitalAnswer {
    pub insurer_id: String,
    pub query_name: String,
    pub matched_insurer_hospital_id: String,
    pub matched_insurer_hospital_code: String,
    pub matched_insurer_hospital_name: String,
    pub standard_hospital_id: Option<String>,
    pub standard_hospital_name: Option<String>,
    pub answer_type: String,
    pub source: String,
    pub confidence: i32,
}

impl SqliteDb {
    pub fn create_in_dir(dir: &Path) -> anyhow::Result<Self> {
        fs::create_dir_all(dir).with_context(|| format!("failed to create {}", dir.display()))?;
        let sqlite_path = dir.join(SQLITE_FILE_NAME);
        let pool = build_sqlite_pool(&sqlite_path)?;
        Ok(Self {
            sqlite_path,
            pool,
            jieba: tokenizer::hospital_jieba(),
        })
    }

    pub fn open_in_dir(dir: &Path) -> anyhow::Result<Self> {
        let sqlite_path = dir.join(SQLITE_FILE_NAME);
        let pool = build_sqlite_pool(&sqlite_path)?;
        let db = Self {
            sqlite_path,
            pool,
            jieba: tokenizer::hospital_jieba(),
        };
        if !db.sqlite_path.exists() {
            bail!("sqlite index does not exist at {}", db.sqlite_path.display());
        }
        Ok(db)
    }

    pub fn sqlite_path(&self) -> &Path {
        &self.sqlite_path
    }

    fn connect(&self) -> anyhow::Result<PooledConnection<SqliteConnectionManager>> {
        self.pool
            .get()
            .with_context(|| format!("failed to get sqlite connection for {}", self.sqlite_path.display()))
    }

    fn meta_path(&self) -> PathBuf {
        self.sqlite_path
            .parent()
            .unwrap_or_else(|| Path::new(""))
            .join(SQLITE_META_NAME)
    }
}

impl StoreInner {
    fn create_in_dir(domain: SqliteDomain, dir: &Path) -> anyhow::Result<Self> {
        let db = SqliteDb::create_in_dir(dir)?;
        let conn = db.connect()?;
        create_hospital_catalog_schema(&conn)?;
        create_insurer_hospital_schema(&conn)?;
        write_meta(
            &db.meta_path(),
            domain.as_str(),
            SQLITE_BACKEND_NAME,
            SQLITE_BACKEND_VERSION,
        )?;
        Ok(Self { domain, db })
    }

    fn open_in_dir(domain: SqliteDomain, dir: &Path) -> anyhow::Result<Self> {
        let db = SqliteDb::open_in_dir(dir)?;
        Ok(Self { domain, db })
    }

    pub fn sqlite_path(&self) -> &Path {
        self.db.sqlite_path()
    }

    pub fn tokenize_document(&self, doc: SqliteDocument) -> IndexedDocument {
        IndexedDocument::from_document(doc, &self.db.jieba)
    }

    pub fn rebuild_hospital_catalog_from_documents(&self, docs: &[SqliteDocument]) -> anyhow::Result<RebuildStats> {
        if self.domain != SqliteDomain::Hospital {
            bail!("hospital catalog rebuild is only supported for hospital domain");
        }

        let mut conn = self.connect()?;
        prepare_hospital_catalog_tables(&mut conn)?;
        let mut rows_indexed = 0_u64;
        let mut batch = Vec::with_capacity(DEFAULT_IMPORT_BATCH_SIZE.min(docs.len().max(1)));
        for doc in docs.iter().cloned() {
            batch.push(self.tokenize_document(doc));
            rows_indexed += 1;
            if batch.len() >= DEFAULT_IMPORT_BATCH_SIZE {
                insert_hospital_catalog_batch(&mut conn, &batch)?;
                batch.clear();
            }
        }
        if !batch.is_empty() {
            insert_hospital_catalog_batch(&mut conn, &batch)?;
        }

        Ok(RebuildStats {
            rows_read: docs.len() as u64,
            rows_indexed,
        })
    }

    pub fn rebuild_hospital_catalog_from_jsonl(&self, input_path: &Path) -> anyhow::Result<RebuildStats> {
        let workers = available_worker_count();
        self.rebuild_hospital_catalog_from_jsonl_parallel(input_path, workers, DEFAULT_IMPORT_BATCH_SIZE)
    }

    pub fn rebuild_hospital_catalog_from_jsonl_parallel(
        &self,
        input_path: &Path,
        worker_count: usize,
        batch_size: usize,
    ) -> anyhow::Result<RebuildStats> {
        if self.domain != SqliteDomain::Hospital {
            bail!("hospital catalog import is only supported for hospital domain");
        }
        if worker_count == 0 {
            bail!("worker_count must be greater than 0");
        }
        if batch_size == 0 {
            bail!("batch_size must be greater than 0");
        }

        let file = fs::File::open(input_path)
            .with_context(|| format!("failed to open hospital import file {}", input_path.display()))?;
        let mut conn = self.connect()?;
        prepare_hospital_catalog_tables(&mut conn)?;

        let worker_count = worker_count.max(1);
        let mut work_senders = Vec::with_capacity(worker_count);
        let (result_tx, result_rx) = mpsc::channel::<anyhow::Result<IndexedDocument>>();
        let mut handles = Vec::with_capacity(worker_count);

        for _ in 0..worker_count {
            let (work_tx, work_rx) = mpsc::sync_channel::<String>(batch_size.saturating_mul(2).max(64));
            work_senders.push(work_tx);

            let result_tx = result_tx.clone();
            let jieba = self.db.jieba;
            handles.push(thread::spawn(move || {
                while let Ok(line) = work_rx.recv() {
                    let indexed = parse_indexed_hospital_document(&line, &jieba);
                    if result_tx.send(indexed).is_err() {
                        break;
                    }
                }
            }));
        }
        drop(result_tx);

        let mut rows_read = 0_u64;
        let mut scheduled = 0_usize;
        for line in BufReader::new(file).lines() {
            let line = line.context("failed to read jsonl line")?;
            if line.trim().is_empty() {
                continue;
            }
            let sender = &work_senders[scheduled % worker_count];
            sender
                .send(line)
                .map_err(|_| anyhow::anyhow!("worker channel closed while scheduling hospital import"))?;
            scheduled += 1;
            rows_read += 1;
        }
        drop(work_senders);

        let mut batch = Vec::with_capacity(batch_size);
        let mut rows_indexed = 0_u64;
        let mut worker_error: Option<anyhow::Error> = None;
        for indexed in result_rx {
            match indexed {
                Ok(indexed) => {
                    batch.push(indexed);
                    rows_indexed += 1;
                    if batch.len() >= batch_size {
                        insert_hospital_catalog_batch(&mut conn, &batch)?;
                        batch.clear();
                    }
                }
                Err(err) => {
                    if worker_error.is_none() {
                        worker_error = Some(err);
                    }
                }
            }
        }
        if !batch.is_empty() {
            insert_hospital_catalog_batch(&mut conn, &batch)?;
        }

        for handle in handles {
            handle
                .join()
                .map_err(|_| anyhow::anyhow!("hospital import worker thread panicked"))?;
        }

        if let Some(err) = worker_error {
            return Err(err);
        }

        Ok(RebuildStats {
            rows_read,
            rows_indexed,
        })
    }

    pub fn rebuild_insurer_hospital_documents_from_jsonl(
        &self,
        input_path: &Path,
        insurer_id: &str,
    ) -> anyhow::Result<RebuildStats> {
        let workers = available_worker_count();
        self.rebuild_insurer_hospital_documents_from_jsonl_parallel(
            input_path,
            insurer_id,
            workers,
            DEFAULT_IMPORT_BATCH_SIZE,
        )
    }

    pub fn rebuild_insurer_hospital_documents_from_jsonl_parallel(
        &self,
        input_path: &Path,
        insurer_id: &str,
        worker_count: usize,
        batch_size: usize,
    ) -> anyhow::Result<RebuildStats> {
        if self.domain != SqliteDomain::InsurerHospital {
            bail!("insurer hospital import is only supported for insurer-hospital domain");
        }
        if insurer_id.trim().is_empty() {
            bail!("insurer_id is empty");
        }
        if worker_count == 0 {
            bail!("worker_count must be greater than 0");
        }
        if batch_size == 0 {
            bail!("batch_size must be greater than 0");
        }

        let file = fs::File::open(input_path)
            .with_context(|| format!("failed to open insurer hospital import file {}", input_path.display()))?;
        let mut lines = BufReader::new(file).lines();
        let header_line = lines
            .next()
            .transpose()
            .context("failed to read insurer hospital header line")?
            .ok_or_else(|| anyhow::anyhow!("insurer hospital import file is empty"))?;
        let columns = Arc::new(parse_insurer_hospital_sample_columns(&header_line)?);
        let ignore_embedded_tokens = should_ignore_insurer_embedded_tokens(input_path);

        let mut conn = self.connect()?;
        prepare_insurer_hospital_tables(&mut conn)?;

        let worker_count = worker_count.max(1);
        let mut work_senders = Vec::with_capacity(worker_count);
        let (result_tx, result_rx) = mpsc::channel::<anyhow::Result<IndexedDocument>>();
        let mut handles = Vec::with_capacity(worker_count);

        for _ in 0..worker_count {
            let (work_tx, work_rx) = mpsc::sync_channel::<String>(batch_size.saturating_mul(2).max(64));
            work_senders.push(work_tx);

            let result_tx = result_tx.clone();
            let jieba = self.db.jieba;
            let columns = Arc::clone(&columns);
            let insurer_id = insurer_id.trim().to_string();
            let ignore_embedded_tokens = ignore_embedded_tokens;
            handles.push(thread::spawn(move || {
                while let Ok(line) = work_rx.recv() {
                    let indexed = parse_indexed_insurer_hospital_document(
                        &line,
                        &insurer_id,
                        &columns,
                        &jieba,
                        ignore_embedded_tokens,
                    );
                    if result_tx.send(indexed).is_err() {
                        break;
                    }
                }
            }));
        }
        drop(result_tx);

        let mut rows_read = 0_u64;
        let mut scheduled = 0_usize;
        for line in lines {
            let line = line.context("failed to read insurer hospital jsonl line")?;
            if line.trim().is_empty() {
                continue;
            }
            let sender = &work_senders[scheduled % worker_count];
            sender
                .send(line)
                .map_err(|_| anyhow::anyhow!("worker channel closed while scheduling insurer hospital import"))?;
            scheduled += 1;
            rows_read += 1;
        }
        drop(work_senders);

        let tx = conn
            .transaction()
            .context("failed to start insurer hospital import transaction")?;
        let mut rows_indexed = 0_u64;
        let mut worker_error: Option<anyhow::Error> = None;
        for indexed in result_rx {
            match indexed {
                Ok(indexed) => {
                    insert_insurer_hospital_document(&tx, &indexed)?;
                    rows_indexed += 1;
                }
                Err(err) => {
                    if worker_error.is_none() {
                        worker_error = Some(err);
                    }
                }
            }
        }
        tx.commit()
            .context("failed to commit insurer hospital import transaction")?;

        for handle in handles {
            handle
                .join()
                .map_err(|_| anyhow::anyhow!("insurer hospital import worker thread panicked"))?;
        }

        if let Some(err) = worker_error {
            return Err(err);
        }

        Ok(RebuildStats {
            rows_read,
            rows_indexed,
        })
    }

    pub fn rebuild_insurer_hospital_documents_from_documents(
        &self,
        docs: &[SqliteDocument],
    ) -> anyhow::Result<RebuildStats> {
        if self.domain != SqliteDomain::InsurerHospital {
            bail!("insurer hospital rebuild is only supported for insurer-hospital domain");
        }
        let mut conn = self.connect()?;
        prepare_insurer_hospital_tables(&mut conn)?;
        let tx = conn
            .transaction()
            .context("failed to start insurer hospital rebuild transaction")?;
        let mut rows_indexed = 0_u64;
        for doc in docs {
            let indexed = self.tokenize_document(doc.clone());
            insert_insurer_hospital_document(&tx, &indexed)?;
            rows_indexed += 1;
        }
        tx.commit()
            .context("failed to commit insurer hospital rebuild transaction")?;

        Ok(RebuildStats {
            rows_read: docs.len() as u64,
            rows_indexed,
        })
    }

    pub fn upsert_insurer_hospital_document(&self, doc: SqliteDocument) -> anyhow::Result<()> {
        if self.domain != SqliteDomain::InsurerHospital {
            bail!("insurer hospital upsert is only supported for insurer-hospital domain");
        }
        let mut conn = self.connect()?;
        create_insurer_hospital_schema(&conn)?;
        let tx = conn
            .transaction()
            .context("failed to start insurer hospital upsert transaction")?;
        let indexed = self.tokenize_document(doc);
        insert_insurer_hospital_document(&tx, &indexed)?;
        tx.commit()
            .context("failed to commit insurer hospital upsert transaction")
    }

    pub fn get_insurer_hospital_document(&self, id: &str) -> anyhow::Result<Option<SqliteDocument>> {
        if self.domain != SqliteDomain::InsurerHospital {
            bail!("insurer hospital get_document is only supported for insurer-hospital domain");
        }
        let conn = self.connect()?;
        conn.query_row(
            "SELECT id, insurer_id, canonical_code, canonical_name,
                    province, city, district, tier, rating, ownership,
                    standard_hospital_id, standard_hospital_name, updated_at
             FROM insurer_hospital_documents
             WHERE id = ?1",
            [id],
            row_to_insurer_hospital_document,
        )
        .optional()
        .context("failed to fetch insurer hospital document by id")
    }

    pub fn all_insurer_hospital_documents(&self) -> anyhow::Result<Vec<SqliteDocument>> {
        if self.domain != SqliteDomain::InsurerHospital {
            bail!("insurer hospital all_documents is only supported for insurer-hospital domain");
        }
        let conn = self.connect()?;
        let mut stmt = conn
            .prepare(
                "SELECT id, insurer_id, canonical_code, canonical_name,
                        province, city, district, tier, rating, ownership,
                        standard_hospital_id, standard_hospital_name, updated_at
                 FROM insurer_hospital_documents
                 ORDER BY id",
            )
            .context("failed to prepare all insurer hospital documents query")?;
        let rows = stmt
            .query_map([], row_to_insurer_hospital_document)
            .context("failed to read insurer hospital documents")?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row.context("failed to decode insurer hospital document row")?);
        }
        Ok(out)
    }

    pub fn find_insurer_hospital_documents_by_name(
        &self,
        insurer_id: &str,
        canonical_name: &str,
    ) -> anyhow::Result<Vec<SqliteDocument>> {
        if self.domain != SqliteDomain::InsurerHospital {
            bail!("insurer hospital name lookup is only supported for insurer-hospital domain");
        }

        let canonical_name = normalize_storage_text(canonical_name);
        if canonical_name.is_empty() {
            return Ok(Vec::new());
        }

        let conn = self.connect()?;
        let mut stmt = conn
            .prepare(
                "SELECT id, insurer_id, canonical_code, canonical_name,
                        province, city, district, tier, rating, ownership,
                        standard_hospital_id, standard_hospital_name, updated_at
                 FROM insurer_hospital_documents
                 WHERE insurer_id = ?1 AND canonical_name = ?2
                 ORDER BY id",
            )
            .context("failed to prepare insurer hospital documents by name query")?;
        let rows = stmt
            .query_map(params![insurer_id, canonical_name], row_to_insurer_hospital_document)
            .context("failed to read insurer hospital documents by name")?;

        let mut out = Vec::new();
        for row in rows {
            out.push(row.context("failed to decode insurer hospital document by name row")?);
        }
        Ok(out)
    }

    pub fn get_insurer_hospital_documents_by_ids(&self, ids: &[String]) -> anyhow::Result<Vec<SqliteDocument>> {
        if self.domain != SqliteDomain::InsurerHospital {
            bail!("insurer hospital batch get is only supported for insurer-hospital domain");
        }
        if ids.is_empty() {
            return Ok(Vec::new());
        }

        let conn = self.connect()?;
        let placeholders = std::iter::repeat_n("?", ids.len()).collect::<Vec<_>>().join(", ");
        let sql = format!(
            "SELECT id, insurer_id, canonical_code, canonical_name,
                    province, city, district, tier, rating, ownership,
                    standard_hospital_id, standard_hospital_name, updated_at
             FROM insurer_hospital_documents
             WHERE id IN ({placeholders})"
        );
        let mut stmt = conn
            .prepare(&sql)
            .context("failed to prepare batch insurer hospital documents query")?;
        let rows = stmt
            .query_map(
                params_from_iter(ids.iter().map(|id| id.as_str())),
                row_to_insurer_hospital_document,
            )
            .context("failed to read batch insurer hospital documents")?;

        let mut docs_by_id = std::collections::HashMap::new();
        for row in rows {
            let doc = row.context("failed to decode batch insurer hospital document row")?;
            docs_by_id.insert(doc.id.clone(), doc);
        }

        Ok(ids.iter().filter_map(|id| docs_by_id.remove(id)).collect())
    }

    pub fn search_insurer_hospital_documents_bm25(
        &self,
        raw_query: &str,
        limit: usize,
    ) -> anyhow::Result<SqliteSearchResult> {
        if self.domain != SqliteDomain::InsurerHospital {
            bail!("insurer hospital bm25 search is only supported for insurer-hospital domain");
        }
        let normalized_query = compact_text(raw_query);
        if normalized_query.is_empty() {
            bail!("query is empty after normalization");
        }

        let query_terms = query_terms(raw_query, &self.db.jieba);
        if query_terms.is_empty() {
            bail!("query produced no fts tokens");
        }

        let match_query = build_match_query(&query_terms);
        let conn = self.connect()?;
        let mut stmt = conn
            .prepare(
                "SELECT d.id, d.insurer_id, d.canonical_code, d.canonical_name,
                        d.province, d.city, d.district, d.tier, d.rating, d.ownership,
                        d.standard_hospital_id, d.standard_hospital_name, d.updated_at,
                        bm25(insurer_hospital_documents_fts, 8.0) AS score
                 FROM insurer_hospital_documents_fts
                 JOIN insurer_hospital_documents d ON d.id = insurer_hospital_documents_fts.id
                 WHERE insurer_hospital_documents_fts MATCH ?1
                 ORDER BY score
                 LIMIT ?2",
            )
            .context("failed to prepare insurer hospital bm25 search")?;

        let rows = stmt
            .query_map(params![match_query, limit.max(1) as i64], |row| {
                let doc = row_to_insurer_hospital_document(row)?;
                let score: f64 = row.get(13)?;
                Ok((doc, score))
            })
            .context("failed to execute insurer hospital bm25 search")?;

        let mut hits = Vec::new();
        for row in rows {
            let (doc, score) = row.context("failed to decode insurer hospital bm25 row")?;
            hits.push(SqliteSearchHit {
                id: doc.id.clone(),
                canonical_name: doc.canonical_name.clone(),
                score: (-score) as f32,
                payload: doc.payload,
            });
        }

        Ok(SqliteSearchResult {
            domain: self.domain.as_str().to_string(),
            query: raw_query.to_string(),
            normalized_query,
            hits,
        })
    }

    pub fn upsert_insurer_hospital_answer(&self, answer: SqliteInsurerHospitalAnswer) -> anyhow::Result<()> {
        if self.domain != SqliteDomain::InsurerHospital {
            bail!("insurer hospital answers are only supported for insurer-hospital domain");
        }
        let conn = self.connect()?;
        let query_name = normalize_storage_text(&answer.query_name);
        conn.execute(
            "INSERT INTO insurer_hospital_answers (
                insurer_id, query_name, matched_insurer_hospital_id, matched_insurer_hospital_code,
                matched_insurer_hospital_name, standard_hospital_id, standard_hospital_name,
                answer_type, source, confidence
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)
            ON CONFLICT(insurer_id, query_name) DO UPDATE SET
                matched_insurer_hospital_id = excluded.matched_insurer_hospital_id,
                matched_insurer_hospital_code = excluded.matched_insurer_hospital_code,
                matched_insurer_hospital_name = excluded.matched_insurer_hospital_name,
                standard_hospital_id = excluded.standard_hospital_id,
                standard_hospital_name = excluded.standard_hospital_name,
                answer_type = excluded.answer_type,
                source = excluded.source,
                confidence = excluded.confidence",
            params![
                answer.insurer_id,
                query_name,
                answer.matched_insurer_hospital_id,
                answer.matched_insurer_hospital_code,
                answer.matched_insurer_hospital_name,
                answer.standard_hospital_id,
                answer.standard_hospital_name,
                answer.answer_type,
                answer.source,
                answer.confidence,
            ],
        )
        .context("failed to upsert insurer hospital answer")?;
        Ok(())
    }

    pub fn get_insurer_hospital_answer(
        &self,
        insurer_id: &str,
        query_name: &str,
    ) -> anyhow::Result<Option<SqliteInsurerHospitalAnswer>> {
        if self.domain != SqliteDomain::InsurerHospital {
            bail!("insurer hospital answers are only supported for insurer-hospital domain");
        }
        let conn = self.connect()?;
        conn.query_row(
            "SELECT insurer_id, query_name, matched_insurer_hospital_id, matched_insurer_hospital_code,
                    matched_insurer_hospital_name, standard_hospital_id, standard_hospital_name,
                    answer_type, source, confidence
             FROM insurer_hospital_answers
             WHERE insurer_id = ?1 AND query_name = ?2",
            params![insurer_id, normalize_storage_text(query_name)],
            |row| {
                Ok(SqliteInsurerHospitalAnswer {
                    insurer_id: row.get(0)?,
                    query_name: row.get(1)?,
                    matched_insurer_hospital_id: row.get(2)?,
                    matched_insurer_hospital_code: row.get(3)?,
                    matched_insurer_hospital_name: row.get(4)?,
                    standard_hospital_id: row.get(5)?,
                    standard_hospital_name: row.get(6)?,
                    answer_type: row.get(7)?,
                    source: row.get(8)?,
                    confidence: row.get(9)?,
                })
            },
        )
        .optional()
        .context("failed to fetch insurer hospital answer")
    }

    pub fn upsert_hospital_catalog_document(&self, doc: SqliteDocument) -> anyhow::Result<()> {
        if self.domain != SqliteDomain::Hospital {
            bail!("hospital catalog upsert is only supported for hospital domain");
        }
        let mut conn = self.connect()?;
        let tx = conn
            .transaction()
            .context("failed to start hospital catalog upsert transaction")?;
        let indexed = self.tokenize_document(doc);
        insert_hospital_catalog_document(&tx, &indexed)?;
        tx.commit()
            .context("failed to commit hospital catalog upsert transaction")
    }

    pub fn get_hospital_catalog_document(&self, id: &str) -> anyhow::Result<Option<SqliteDocument>> {
        if self.domain != SqliteDomain::Hospital {
            bail!("hospital catalog get_document is only supported for hospital domain");
        }
        let conn = self.connect()?;
        let row = conn
            .query_row(
                "SELECT id, canonical_name, province, city, district, type_, tier, rating
                 FROM hospital_documents
                 WHERE id = ?1",
                [id],
                |row| {
                    Ok((
                        row.get::<_, String>(0)?,
                        row.get::<_, String>(1)?,
                        row.get::<_, Option<String>>(2)?,
                        row.get::<_, Option<String>>(3)?,
                        row.get::<_, Option<String>>(4)?,
                        row.get::<_, Option<String>>(5)?,
                        row.get::<_, Option<String>>(6)?,
                        row.get::<_, Option<String>>(7)?,
                    ))
                },
            )
            .optional()
            .context("failed to fetch hospital catalog document by id")?;

        let Some((id, canonical_name, province, city, district, type_, tier, rating)) = row else {
            return Ok(None);
        };

        let aliases = hospital_aliases_for_ids(&conn, &[id.clone()])?
            .remove(&id)
            .unwrap_or_default();
        Ok(Some(SqliteDocument {
            id,
            canonical_name,
            aliases,
            payload: hospital_payload_value(province, city, district, type_, tier, rating),
        }))
    }

    pub fn get_hospital_catalog_documents_by_ids(&self, ids: &[String]) -> anyhow::Result<Vec<SqliteDocument>> {
        if self.domain != SqliteDomain::Hospital {
            bail!("hospital catalog batch get is only supported for hospital domain");
        }
        if ids.is_empty() {
            return Ok(Vec::new());
        }

        let conn = self.connect()?;
        let placeholders = std::iter::repeat_n("?", ids.len()).collect::<Vec<_>>().join(", ");
        let sql = format!(
            "SELECT id, canonical_name, province, city, district, type_, tier, rating
             FROM hospital_documents
             WHERE id IN ({placeholders})"
        );
        let mut stmt = conn
            .prepare(&sql)
            .context("failed to prepare batch hospital documents query")?;
        let rows = stmt
            .query_map(params_from_iter(ids.iter().map(|id| id.as_str())), |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, Option<String>>(2)?,
                    row.get::<_, Option<String>>(3)?,
                    row.get::<_, Option<String>>(4)?,
                    row.get::<_, Option<String>>(5)?,
                    row.get::<_, Option<String>>(6)?,
                    row.get::<_, Option<String>>(7)?,
                ))
            })
            .context("failed to read batch hospital documents")?;

        let mut docs_by_id = std::collections::HashMap::new();
        let aliases_by_id = hospital_aliases_for_ids(&conn, ids)?;
        for row in rows {
            let (id, canonical_name, province, city, district, type_, tier, rating) =
                row.context("failed to decode batch hospital document row")?;
            docs_by_id.insert(
                id.clone(),
                SqliteDocument {
                    aliases: aliases_by_id.get(&id).cloned().unwrap_or_default(),
                    id,
                    canonical_name,
                    payload: hospital_payload_value(province, city, district, type_, tier, rating),
                },
            );
        }

        Ok(ids.iter().filter_map(|id| docs_by_id.remove(id)).collect())
    }

    pub fn all_hospital_catalog_documents(&self) -> anyhow::Result<Vec<SqliteDocument>> {
        if self.domain != SqliteDomain::Hospital {
            bail!("hospital catalog all_documents is only supported for hospital domain");
        }
        let conn = self.connect()?;
        let mut stmt = conn
            .prepare(
                "SELECT id, canonical_name, province, city, district, type_, tier, rating
                 FROM hospital_documents
                 ORDER BY id",
            )
            .context("failed to prepare all hospital documents query")?;
        let rows = stmt
            .query_map([], |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, Option<String>>(2)?,
                    row.get::<_, Option<String>>(3)?,
                    row.get::<_, Option<String>>(4)?,
                    row.get::<_, Option<String>>(5)?,
                    row.get::<_, Option<String>>(6)?,
                    row.get::<_, Option<String>>(7)?,
                ))
            })
            .context("failed to read hospital documents")?;

        let mut docs = Vec::new();
        let mut ids = Vec::new();
        for row in rows {
            let row = row.context("failed to decode hospital document row")?;
            ids.push(row.0.clone());
            docs.push(row);
        }
        let aliases_by_id = hospital_aliases_for_ids(&conn, &ids)?;

        Ok(docs
            .into_iter()
            .map(
                |(id, canonical_name, province, city, district, type_, tier, rating)| SqliteDocument {
                    aliases: aliases_by_id.get(&id).cloned().unwrap_or_default(),
                    id,
                    canonical_name,
                    payload: hospital_payload_value(province, city, district, type_, tier, rating),
                },
            )
            .collect())
    }

    fn connect(&self) -> anyhow::Result<PooledConnection<SqliteConnectionManager>> {
        self.db.connect()
    }
}

impl HospitalStore {
    pub fn create_in_dir(dir: &Path) -> anyhow::Result<Self> {
        Ok(Self {
            inner: StoreInner::create_in_dir(SqliteDomain::Hospital, dir)?,
        })
    }

    pub fn open_in_dir(dir: &Path) -> anyhow::Result<Self> {
        Ok(Self {
            inner: StoreInner::open_in_dir(SqliteDomain::Hospital, dir)?,
        })
    }

    pub fn sqlite_path(&self) -> &Path {
        self.inner.sqlite_path()
    }

    pub fn rebuild_hospital_catalog_from_documents(&self, docs: &[SqliteDocument]) -> anyhow::Result<RebuildStats> {
        self.inner.rebuild_hospital_catalog_from_documents(docs)
    }

    pub fn rebuild_hospital_catalog_from_jsonl(&self, input_path: &Path) -> anyhow::Result<RebuildStats> {
        self.inner.rebuild_hospital_catalog_from_jsonl(input_path)
    }

    pub fn rebuild_hospital_catalog_from_jsonl_parallel(
        &self,
        input_path: &Path,
        worker_count: usize,
        batch_size: usize,
    ) -> anyhow::Result<RebuildStats> {
        self.inner
            .rebuild_hospital_catalog_from_jsonl_parallel(input_path, worker_count, batch_size)
    }

    pub fn upsert_hospital_catalog_document(&self, doc: SqliteDocument) -> anyhow::Result<()> {
        self.inner.upsert_hospital_catalog_document(doc)
    }

    pub fn get_hospital_catalog_document(&self, id: &str) -> anyhow::Result<Option<SqliteDocument>> {
        self.inner.get_hospital_catalog_document(id)
    }

    pub fn get_hospital_catalog_documents_by_ids(&self, ids: &[String]) -> anyhow::Result<Vec<SqliteDocument>> {
        self.inner.get_hospital_catalog_documents_by_ids(ids)
    }

    pub fn all_hospital_catalog_documents(&self) -> anyhow::Result<Vec<SqliteDocument>> {
        self.inner.all_hospital_catalog_documents()
    }
}

impl InsurerHospitalStore {
    pub fn create_in_dir(dir: &Path) -> anyhow::Result<Self> {
        Ok(Self {
            inner: StoreInner::create_in_dir(SqliteDomain::InsurerHospital, dir)?,
        })
    }

    pub fn open_in_dir(dir: &Path) -> anyhow::Result<Self> {
        Ok(Self {
            inner: StoreInner::open_in_dir(SqliteDomain::InsurerHospital, dir)?,
        })
    }

    pub fn sqlite_path(&self) -> &Path {
        self.inner.sqlite_path()
    }

    pub fn rebuild_insurer_hospital_documents_from_jsonl(
        &self,
        input_path: &Path,
        insurer_id: &str,
    ) -> anyhow::Result<RebuildStats> {
        self.inner
            .rebuild_insurer_hospital_documents_from_jsonl(input_path, insurer_id)
    }

    pub fn rebuild_insurer_hospital_documents_from_jsonl_parallel(
        &self,
        input_path: &Path,
        insurer_id: &str,
        worker_count: usize,
        batch_size: usize,
    ) -> anyhow::Result<RebuildStats> {
        self.inner.rebuild_insurer_hospital_documents_from_jsonl_parallel(
            input_path,
            insurer_id,
            worker_count,
            batch_size,
        )
    }

    pub fn rebuild_insurer_hospital_documents_from_documents(
        &self,
        docs: &[SqliteDocument],
    ) -> anyhow::Result<RebuildStats> {
        self.inner.rebuild_insurer_hospital_documents_from_documents(docs)
    }

    pub fn upsert_insurer_hospital_document(&self, doc: SqliteDocument) -> anyhow::Result<()> {
        self.inner.upsert_insurer_hospital_document(doc)
    }

    pub fn get_insurer_hospital_document(&self, id: &str) -> anyhow::Result<Option<SqliteDocument>> {
        self.inner.get_insurer_hospital_document(id)
    }

    pub fn all_insurer_hospital_documents(&self) -> anyhow::Result<Vec<SqliteDocument>> {
        self.inner.all_insurer_hospital_documents()
    }

    pub fn find_insurer_hospital_documents_by_name(
        &self,
        insurer_id: &str,
        canonical_name: &str,
    ) -> anyhow::Result<Vec<SqliteDocument>> {
        self.inner
            .find_insurer_hospital_documents_by_name(insurer_id, canonical_name)
    }

    pub fn get_insurer_hospital_documents_by_ids(&self, ids: &[String]) -> anyhow::Result<Vec<SqliteDocument>> {
        self.inner.get_insurer_hospital_documents_by_ids(ids)
    }

    pub fn search_insurer_hospital_documents_bm25(
        &self,
        raw_query: &str,
        limit: usize,
    ) -> anyhow::Result<SqliteSearchResult> {
        self.inner.search_insurer_hospital_documents_bm25(raw_query, limit)
    }

    pub fn upsert_insurer_hospital_answer(&self, answer: SqliteInsurerHospitalAnswer) -> anyhow::Result<()> {
        self.inner.upsert_insurer_hospital_answer(answer)
    }

    pub fn get_insurer_hospital_answer(
        &self,
        insurer_id: &str,
        query_name: &str,
    ) -> anyhow::Result<Option<SqliteInsurerHospitalAnswer>> {
        self.inner.get_insurer_hospital_answer(insurer_id, query_name)
    }
}

fn build_sqlite_pool(sqlite_path: &Path) -> anyhow::Result<Pool<SqliteConnectionManager>> {
    let manager = SqliteConnectionManager::file(sqlite_path).with_init(|_| Ok(()));

    Pool::builder()
        .max_size(DEFAULT_SQLITE_POOL_MAX_SIZE)
        .build(manager)
        .with_context(|| format!("failed to build sqlite pool for {}", sqlite_path.display()))
}

fn insert_hospital_catalog_document(tx: &Transaction<'_>, doc: &IndexedDocument) -> anyhow::Result<()> {
    let canonical_terms = doc.canonical_terms.join(" ");
    let alias_terms = doc.alias_terms.join(" ");
    let province = payload_text(&doc.payload, &["pv", "province"]);
    let city = payload_text(&doc.payload, &["ct", "city"]);
    let district = payload_text(&doc.payload, &["dt", "district"]);
    let type_ = payload_text(&doc.payload, &["type_", "type", "ow", "ownership"]);
    let tier = payload_text(&doc.payload, &["tier", "lv", "level"]);
    let rating = payload_text(&doc.payload, &["rating"]);
    let canonical_name = normalize_storage_text(&doc.canonical_name);

    tx.execute("DELETE FROM hospital_aliases WHERE hospital_id = ?1", [doc.id.as_str()])
        .context("failed to delete old hospital aliases")?;
    tx.execute("DELETE FROM hospital_documents_fts WHERE id = ?1", [doc.id.as_str()])
        .context("failed to delete old hospital fts row")?;
    tx.execute("DELETE FROM hospital_documents WHERE id = ?1", [doc.id.as_str()])
        .context("failed to delete old hospital document row")?;

    tx.execute(
        "INSERT INTO hospital_documents (
            id, canonical_name,
            province, city, district, type_, tier, rating
        ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
        params![doc.id, canonical_name, province, city, district, type_, tier, rating,],
    )
    .context("failed to insert hospital document row")?;

    tx.execute(
        "INSERT INTO hospital_documents_fts (id, canonical_terms, alias_terms)
         VALUES (?1, ?2, ?3)",
        params![doc.id, canonical_terms, alias_terms],
    )
    .context("failed to insert hospital fts row")?;

    tx.execute(
        "INSERT OR REPLACE INTO hospital_aliases (
            hospital_id, alias_name, alias_type, is_active, source
        ) VALUES (?1, ?2, 'canonical', 1, 'import')",
        params![doc.id, canonical_name],
    )
    .context("failed to insert canonical hospital alias")?;

    for alias in &doc.aliases {
        let alias_name = normalize_storage_text(alias);
        if alias_name.is_empty() {
            continue;
        }
        tx.execute(
            "INSERT OR REPLACE INTO hospital_aliases (
                hospital_id, alias_name, alias_type, is_active, source
            ) VALUES (?1, ?2, 'imported', 1, 'import')",
            params![doc.id, alias_name],
        )
        .context("failed to insert hospital alias row")?;
    }

    Ok(())
}

fn insert_insurer_hospital_document(tx: &Transaction<'_>, doc: &IndexedDocument) -> anyhow::Result<()> {
    let insurer_id = payload_text(&doc.payload, &["insurer_id"]);
    let canonical_code = payload_text(&doc.payload, &["insurer_hospital_code"])
        .or_else(|| split_insurer_doc_id(&doc.id).map(|(_, code)| code.to_string()))
        .unwrap_or_default();
    let province = payload_text(&doc.payload, &["pv", "province"]);
    let city = payload_text(&doc.payload, &["ct", "city"]);
    let district = payload_text(&doc.payload, &["dt", "district"]);
    let ownership = payload_text(&doc.payload, &["ow", "ownership"]);
    let updated_at = payload_text(&doc.payload, &["updated_at"]);
    let standard_hospital_id = insurer_standard_hospital_id(doc);
    let standard_hospital_name = insurer_standard_hospital_name(doc, standard_hospital_id.is_some());
    let (tier, rating) = insurer_tier_and_rating(&doc.payload);
    let canonical_name = normalize_storage_text(&doc.canonical_name);

    tx.execute(
        "DELETE FROM insurer_hospital_documents_fts WHERE id = ?1",
        [doc.id.as_str()],
    )
    .context("failed to delete old insurer hospital fts row")?;
    tx.execute(
        "DELETE FROM insurer_hospital_documents WHERE id = ?1",
        [doc.id.as_str()],
    )
    .context("failed to delete old insurer hospital document row")?;

    tx.execute(
        "INSERT INTO insurer_hospital_documents (
            id, insurer_id, canonical_code, canonical_name,
            province, city, district, tier, rating, ownership,
            standard_hospital_id, standard_hospital_name, updated_at
        ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13)",
        params![
            doc.id,
            insurer_id,
            canonical_code,
            canonical_name,
            province,
            city,
            district,
            tier,
            rating,
            ownership,
            standard_hospital_id,
            standard_hospital_name,
            updated_at,
        ],
    )
    .context("failed to insert insurer hospital document row")?;

    tx.execute(
        "INSERT INTO insurer_hospital_documents_fts (id, canonical_terms)
         VALUES (?1, ?2)",
        params![doc.id, doc.canonical_terms.join(" ")],
    )
    .context("failed to insert insurer hospital fts row")?;

    Ok(())
}

pub fn search_hospital_catalog(
    store: &HospitalStore,
    raw_query: &str,
    limit: usize,
) -> anyhow::Result<SqliteSearchResult> {
    let normalized_query = compact_text(raw_query);
    if normalized_query.is_empty() {
        bail!("query is empty after normalization");
    }

    let query_terms = query_terms(raw_query, &store.inner.db.jieba);
    if query_terms.is_empty() {
        bail!("query produced no fts tokens");
    }

    let match_query = build_match_query(&query_terms);
    let conn = store.inner.connect()?;
    let mut stmt = conn
        .prepare(
            "SELECT d.id, d.canonical_name, d.province, d.city, d.district, d.type_, d.tier, d.rating,
                    bm25(hospital_documents_fts, 8.0, 3.0) AS score
             FROM hospital_documents_fts
             JOIN hospital_documents d ON d.id = hospital_documents_fts.id
             WHERE hospital_documents_fts MATCH ?1
             ORDER BY score
             LIMIT ?2",
        )
        .context("failed to prepare hospital catalog bm25 search")?;

    let rows = stmt
        .query_map(params![match_query, limit.max(1) as i64], |row| {
            let id: String = row.get(0)?;
            let canonical_name: String = row.get(1)?;
            let province: Option<String> = row.get(2)?;
            let city: Option<String> = row.get(3)?;
            let district: Option<String> = row.get(4)?;
            let type_: Option<String> = row.get(5)?;
            let tier: Option<String> = row.get(6)?;
            let rating: Option<String> = row.get(7)?;
            let score: f64 = row.get(8)?;
            Ok(SqliteSearchHit {
                id,
                canonical_name,
                score: (-score) as f32,
                payload: serde_json::json!({
                    "province": province,
                    "city": city,
                    "district": district,
                    "type_": type_,
                    "tier": tier,
                    "rating": rating,
                }),
            })
        })
        .context("failed to execute hospital catalog bm25 search")?;

    let mut hits = Vec::new();
    for row in rows {
        hits.push(row.context("failed to decode hospital catalog bm25 row")?);
    }

    Ok(SqliteSearchResult {
        domain: SqliteDomain::Hospital.as_str().to_string(),
        query: raw_query.to_string(),
        normalized_query,
        hits,
    })
}

fn insert_hospital_catalog_batch(conn: &mut Connection, docs: &[IndexedDocument]) -> anyhow::Result<()> {
    let tx = conn
        .transaction()
        .context("failed to start hospital catalog batch transaction")?;
    for doc in docs {
        insert_hospital_catalog_document(&tx, doc)?;
    }
    tx.commit()
        .context("failed to commit hospital catalog batch transaction")
}

fn prepare_hospital_catalog_tables(conn: &mut Connection) -> anyhow::Result<()> {
    conn.execute_batch(
        "
        DROP TABLE IF EXISTS hospital_documents_fts;
        DROP TABLE IF EXISTS hospital_aliases;
        DROP TABLE IF EXISTS hospital_documents;
        ",
    )
    .context("failed to reset hospital catalog schema")?;
    create_hospital_catalog_schema(conn)?;
    Ok(())
}

fn prepare_insurer_hospital_tables(conn: &mut Connection) -> anyhow::Result<()> {
    conn.execute_batch(
        "
        DROP TABLE IF EXISTS insurer_hospital_documents_fts;
        DROP TABLE IF EXISTS insurer_hospital_documents;
        ",
    )
    .context("failed to reset insurer hospital schema")?;
    create_insurer_hospital_schema(conn)?;
    Ok(())
}

#[derive(Debug, Deserialize)]
struct InsurerHospitalSampleMeta {
    columns: Vec<InsurerHospitalSampleColumn>,
}

#[derive(Debug, Deserialize)]
struct InsurerHospitalSampleColumn {
    name: String,
}

#[derive(Debug, Clone)]
struct InsurerHospitalSampleColumns {
    canonical_name: usize,
    canonical_code: usize,
    province: usize,
    city: usize,
    district: usize,
    tier: usize,
    rating: usize,
    tokens: Option<usize>,
    ownership: Option<usize>,
}

fn parse_insurer_hospital_sample_columns(line: &str) -> anyhow::Result<InsurerHospitalSampleColumns> {
    let meta: InsurerHospitalSampleMeta =
        serde_json::from_str(line).context("failed to parse insurer hospital sample header json")?;
    let mut by_name = std::collections::HashMap::new();
    for (index, column) in meta.columns.into_iter().enumerate() {
        by_name.insert(column.name, index);
    }

    Ok(InsurerHospitalSampleColumns {
        canonical_name: *by_name
            .get("医院名称")
            .ok_or_else(|| anyhow::anyhow!("missing column 医院名称"))?,
        canonical_code: *by_name
            .get("医院代码")
            .ok_or_else(|| anyhow::anyhow!("missing column 医院代码"))?,
        province: *by_name.get("省").ok_or_else(|| anyhow::anyhow!("missing column 省"))?,
        city: *by_name.get("市").ok_or_else(|| anyhow::anyhow!("missing column 市"))?,
        district: *by_name.get("县").ok_or_else(|| anyhow::anyhow!("missing column 县"))?,
        tier: *by_name
            .get("医院等级")
            .ok_or_else(|| anyhow::anyhow!("missing column 医院等级"))?,
        rating: *by_name
            .get("甲乙丙")
            .ok_or_else(|| anyhow::anyhow!("missing column 甲乙丙"))?,
        tokens: by_name.get("分词").copied(),
        ownership: by_name.get("公私立").copied(),
    })
}

fn parse_indexed_hospital_document(line: &str, jieba: &Jieba) -> anyhow::Result<IndexedDocument> {
    let doc: SqliteDocument = serde_json::from_str(line).context("failed to parse hospital jsonl row")?;
    Ok(IndexedDocument::from_document(doc, jieba))
}

fn parse_indexed_insurer_hospital_document(
    line: &str,
    insurer_id: &str,
    columns: &InsurerHospitalSampleColumns,
    jieba: &Jieba,
    ignore_embedded_tokens: bool,
) -> anyhow::Result<IndexedDocument> {
    let row: Vec<Value> = serde_json::from_str(line).context("failed to parse insurer hospital sample row")?;
    let canonical_name =
        row_text_at(&row, columns.canonical_name).ok_or_else(|| anyhow::anyhow!("医院名称 is empty"))?;
    let canonical_code =
        row_text_at(&row, columns.canonical_code).ok_or_else(|| anyhow::anyhow!("医院代码 is empty"))?;
    let province = row_text_at(&row, columns.province);
    let city = row_text_at(&row, columns.city);
    let district = row_text_at(&row, columns.district);
    let tier = row_text_at(&row, columns.tier);
    let rating = row_text_at(&row, columns.rating);
    let ownership = columns.ownership.and_then(|index| row_text_at(&row, index));
    let pretokenized = if ignore_embedded_tokens {
        Vec::new()
    } else {
        columns
            .tokens
            .map(|index| row_string_list_at(&row, index))
            .transpose()?
            .unwrap_or_default()
    };
    let canonical_name_raw = compact_text(&canonical_name);
    let canonical_terms = index_terms_with_pretokenized(&canonical_name, &pretokenized, jieba);

    let doc = SqliteDocument {
        id: build_insurer_hospital_import_doc_id(
            insurer_id,
            &canonical_code,
            &canonical_name,
            &province,
            &city,
            &district,
        ),
        canonical_name,
        aliases: Vec::new(),
        payload: serde_json::json!({
            "insurer_id": insurer_id,
            "insurer_hospital_code": canonical_code,
            "pv": province,
            "ct": city,
            "dt": district,
            "tier": tier,
            "rating": rating,
            "ow": ownership,
        }),
    };

    Ok(IndexedDocument {
        id: doc.id,
        canonical_name: doc.canonical_name,
        aliases: Vec::new(),
        payload: doc.payload,
        canonical_name_raw,
        canonical_terms: canonical_terms.clone(),
        alias_terms: Vec::new(),
        search_terms: canonical_terms,
    })
}

fn should_ignore_insurer_embedded_tokens(input_path: &Path) -> bool {
    input_path
        .file_name()
        .and_then(|value| value.to_str())
        .map(|value| value.eq_ignore_ascii_case("zj.jsonl"))
        .unwrap_or(false)
}

fn row_to_insurer_hospital_document(row: &rusqlite::Row<'_>) -> rusqlite::Result<SqliteDocument> {
    let id: String = row.get(0)?;
    let insurer_id: String = row.get(1)?;
    let canonical_code: String = row.get(2)?;
    let canonical_name: String = row.get(3)?;
    let province: Option<String> = row.get(4)?;
    let city: Option<String> = row.get(5)?;
    let district: Option<String> = row.get(6)?;
    let tier: Option<String> = row.get(7)?;
    let rating: Option<String> = row.get(8)?;
    let ownership: Option<String> = row.get(9)?;
    let standard_hospital_id: Option<String> = row.get(10)?;
    let standard_hospital_name: Option<String> = row.get(11)?;
    let updated_at: Option<String> = row.get(12)?;

    Ok(SqliteDocument {
        id,
        canonical_name,
        aliases: Vec::new(),
        payload: insurer_hospital_payload_value(
            insurer_id,
            canonical_code,
            province,
            city,
            district,
            tier,
            rating,
            ownership,
            standard_hospital_id,
            standard_hospital_name,
            updated_at,
        ),
    })
}

fn insurer_hospital_payload_value(
    insurer_id: String,
    canonical_code: String,
    province: Option<String>,
    city: Option<String>,
    district: Option<String>,
    tier: Option<String>,
    rating: Option<String>,
    ownership: Option<String>,
    standard_hospital_id: Option<String>,
    standard_hospital_name: Option<String>,
    updated_at: Option<String>,
) -> Value {
    let combined_level = combine_tier_and_rating(tier.as_deref(), rating.as_deref());
    serde_json::json!({
        "insurer_id": insurer_id,
        "insurer_hospital_code": canonical_code,
        "pv": province.clone(),
        "province": province,
        "ct": city.clone(),
        "city": city,
        "dt": district.clone(),
        "district": district,
        "tier": tier.clone(),
        "rating": rating.clone(),
        "lv": combined_level.clone(),
        "level": combined_level,
        "ow": ownership.clone(),
        "ownership": ownership,
        "standard_hospital_id": standard_hospital_id,
        "standard_hospital_name": standard_hospital_name,
        "updated_at": updated_at,
    })
}

fn insurer_tier_and_rating(payload: &Value) -> (Option<String>, Option<String>) {
    let tier = payload_text(payload, &["tier"]);
    let rating = payload_text(payload, &["rating"]);
    if tier.is_some() || rating.is_some() {
        return (tier, rating);
    }
    split_level_and_rating(payload_text(payload, &["lv", "level"]).as_deref())
}

fn split_level_and_rating(level: Option<&str>) -> (Option<String>, Option<String>) {
    let Some(level) = level.map(str::trim).filter(|value| !value.is_empty()) else {
        return (None, None);
    };
    for suffix in ["甲等", "乙等", "丙等", "特等"] {
        if let Some(prefix) = level.strip_suffix(suffix) {
            let tier = prefix.trim();
            if tier.is_empty() {
                return (Some(level.to_string()), None);
            }
            return (Some(tier.to_string()), Some(suffix.to_string()));
        }
    }
    (Some(level.to_string()), None)
}

fn combine_tier_and_rating(tier: Option<&str>, rating: Option<&str>) -> Option<String> {
    match (
        tier.map(str::trim).filter(|value| !value.is_empty()),
        rating.map(str::trim).filter(|value| !value.is_empty()),
    ) {
        (Some(tier), Some(rating)) => Some(format!("{tier}{rating}")),
        (Some(tier), None) => Some(tier.to_string()),
        (None, Some(rating)) => Some(rating.to_string()),
        (None, None) => None,
    }
}

fn insurer_standard_hospital_name(doc: &IndexedDocument, has_standard_id: bool) -> Option<String> {
    let _ = has_standard_id;
    payload_text(&doc.payload, &["standard_hospital_name"])
}

fn insurer_standard_hospital_id(doc: &IndexedDocument) -> Option<String> {
    payload_text(&doc.payload, &["standard_hospital_id"])
}

fn split_insurer_doc_id(id: &str) -> Option<(&str, &str)> {
    let mut parts = id.splitn(3, '\t');
    let insurer_id = parts.next()?;
    let code = parts.next()?;
    if insurer_id.is_empty() || code.is_empty() {
        return None;
    }
    Some((insurer_id, code))
}

fn hospital_aliases_for_ids(
    conn: &Connection,
    ids: &[String],
) -> anyhow::Result<std::collections::HashMap<String, Vec<String>>> {
    let mut by_id = std::collections::HashMap::new();
    if ids.is_empty() {
        return Ok(by_id);
    }

    let placeholders = std::iter::repeat_n("?", ids.len()).collect::<Vec<_>>().join(", ");
    let sql = format!(
        "SELECT hospital_id, alias_name, alias_type
         FROM hospital_aliases
         WHERE hospital_id IN ({placeholders})
         ORDER BY hospital_id, CASE alias_type WHEN 'canonical' THEN 0 ELSE 1 END, id"
    );
    let mut stmt = conn.prepare(&sql).context("failed to prepare hospital aliases query")?;

    let rows = stmt
        .query_map(params_from_iter(ids.iter().map(|id| id.as_str())), |row| {
            Ok((
                row.get::<_, String>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, String>(2)?,
            ))
        })
        .context("failed to read hospital aliases")?;

    for row in rows {
        let (hospital_id, alias_name, alias_type) = row.context("failed to decode hospital alias row")?;
        if alias_type == "canonical" {
            continue;
        }
        let entry = by_id.entry(hospital_id).or_insert_with(Vec::new);
        if alias_name.is_empty() || entry.iter().any(|existing| existing == &alias_name) {
            continue;
        }
        entry.push(alias_name);
    }

    Ok(by_id)
}

fn hospital_payload_value(
    province: Option<String>,
    city: Option<String>,
    district: Option<String>,
    type_: Option<String>,
    tier: Option<String>,
    rating: Option<String>,
) -> Value {
    serde_json::json!({
        "pv": province.clone(),
        "province": province,
        "ct": city.clone(),
        "city": city,
        "dt": district.clone(),
        "district": district,
        "ow": type_.clone(),
        "type_": type_,
        "lv": tier.clone(),
        "tier": tier,
        "rating": rating,
    })
}

fn payload_text(payload: &Value, keys: &[&str]) -> Option<String> {
    for key in keys {
        let Some(value) = payload.get(*key) else {
            continue;
        };
        let text = match value {
            Value::String(text) => text.trim().to_string(),
            Value::Number(number) => number.to_string(),
            Value::Bool(boolean) => boolean.to_string(),
            _ => continue,
        };
        if !text.is_empty() {
            return Some(text);
        }
    }
    None
}

fn row_text_at(row: &[Value], index: usize) -> Option<String> {
    let value = row.get(index)?;
    let text = match value {
        Value::String(text) => text.trim().to_string(),
        Value::Number(number) => number.to_string(),
        Value::Bool(boolean) => boolean.to_string(),
        Value::Null => return None,
        _ => return None,
    };
    (!text.is_empty()).then_some(text)
}

fn row_string_list_at(row: &[Value], index: usize) -> anyhow::Result<Vec<String>> {
    let Some(value) = row.get(index) else {
        return Ok(Vec::new());
    };
    let Value::Array(values) = value else {
        if value.is_null() {
            return Ok(Vec::new());
        }
        bail!("expected token array at column index {index}");
    };

    let mut out = Vec::new();
    for value in values {
        match value {
            Value::String(text) => {
                let trimmed = text.trim();
                if !trimmed.is_empty() {
                    out.push(trimmed.to_string());
                }
            }
            Value::Null => {}
            other => bail!("expected string token, got {other}"),
        }
    }
    Ok(out)
}

fn build_insurer_hospital_import_doc_id(
    insurer_id: &str,
    canonical_code: &str,
    canonical_name: &str,
    province: &Option<String>,
    city: &Option<String>,
    district: &Option<String>,
) -> String {
    if canonical_code == "NO_HOSPITAL" {
        let suffix = [
            normalize_storage_text(canonical_name),
            province.clone().unwrap_or_default(),
            city.clone().unwrap_or_default(),
            district.clone().unwrap_or_default(),
        ]
        .join("\t");
        return format!("{insurer_id}\t{canonical_code}\t{suffix}");
    }
    format!("{insurer_id}\t{canonical_code}")
}

fn available_worker_count() -> usize {
    thread::available_parallelism().map(|count| count.get()).unwrap_or(1)
}

#[cfg(test)]
mod tests {
    use std::{fs, path::Path};

    use serde_json::{json, Value};
    use tempfile::tempdir;

    use super::{search_hospital_catalog, HospitalStore, InsurerHospitalStore, SqliteDocument};

    #[test]
    fn test_rebuild_creates_sqlite_schema_and_meta() {
        let dir = tempdir().unwrap();
        let index = HospitalStore::create_in_dir(dir.path()).unwrap();

        index
            .rebuild_hospital_catalog_from_documents(&[
                SqliteDocument {
                    id: "h1".to_string(),
                    canonical_name: "北京大学第三医院".to_string(),
                    aliases: vec!["北医三院".to_string()],
                    payload: json!({"city": "北京"}),
                },
                SqliteDocument {
                    id: "h2".to_string(),
                    canonical_name: "复旦大学附属中山医院".to_string(),
                    aliases: vec!["复旦中山医院".to_string()],
                    payload: json!({"city": "上海"}),
                },
            ])
            .unwrap();

        assert!(index.sqlite_path().exists());
        let meta_path = index.sqlite_path().parent().unwrap().join("meta.json");
        assert!(meta_path.exists());

        let meta: Value = serde_json::from_str(&fs::read_to_string(meta_path).unwrap()).unwrap();
        assert_eq!(meta["backend"], "sqlite-fts5");
    }

    #[test]
    fn test_search_hits_jieba_alias_and_ngrams() {
        let dir = tempdir().unwrap();
        let index = HospitalStore::create_in_dir(dir.path()).unwrap();
        index
            .rebuild_hospital_catalog_from_documents(&[
                SqliteDocument {
                    id: "h1".to_string(),
                    canonical_name: "北京大学第三医院".to_string(),
                    aliases: vec!["北医三院".to_string()],
                    payload: json!({}),
                },
                SqliteDocument {
                    id: "h2".to_string(),
                    canonical_name: "北京市昌平区延寿社区卫生服务中心".to_string(),
                    aliases: vec!["北京市昌平区延寿镇卫生院".to_string()],
                    payload: json!({}),
                },
            ])
            .unwrap();

        let alias_hit = search_hospital_catalog(&index, "北医三院", 5).unwrap();
        assert_eq!(alias_hit.hits[0].id, "h1");

        let fuzzy_hit = search_hospital_catalog(&index, "延寿社区卫生", 5).unwrap();
        assert_eq!(fuzzy_hit.hits[0].id, "h2");
    }

    #[test]
    fn test_hospital_catalog_import_populates_documents_and_aliases() {
        let dir = tempdir().unwrap();
        let index = HospitalStore::create_in_dir(dir.path()).unwrap();
        index
            .rebuild_hospital_catalog_from_documents(&[SqliteDocument {
                id: "91310115551571117Q".to_string(),
                canonical_name: "上海国际医学中心有限公司".to_string(),
                aliases: vec![
                    "上海国际医学中心投资管理有限公司".to_string(),
                    "上海国际医学中心".to_string(),
                ],
                payload: json!({
                    "pv": "上海市",
                    "ct": "上海市",
                    "dt": "浦东新区",
                    "ad": "上海市浦东新区康桥镇康新公路4358号",
                    "u": "https://example.test",
                    "st": "存续"
                }),
            }])
            .unwrap();

        let db = super::SqliteDb::open_in_dir(dir.path()).unwrap();
        let conn = db.connect().unwrap();
        let document_count: i64 = conn
            .query_row("SELECT COUNT(*) FROM hospital_documents", [], |row| row.get(0))
            .unwrap();
        let alias_count: i64 = conn
            .query_row("SELECT COUNT(*) FROM hospital_aliases", [], |row| row.get(0))
            .unwrap();
        let imported_alias_count: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM hospital_aliases WHERE alias_type = 'imported'",
                [],
                |row| row.get(0),
            )
            .unwrap();
        let city: String = conn
            .query_row(
                "SELECT city FROM hospital_documents WHERE id = ?1",
                ["91310115551571117Q"],
                |row| row.get(0),
            )
            .unwrap();

        assert_eq!(document_count, 1);
        assert_eq!(alias_count, 3);
        assert_eq!(imported_alias_count, 2);
        assert_eq!(city, "上海市");

        let mut columns = conn
            .prepare("PRAGMA table_info(hospital_documents)")
            .unwrap()
            .query_map([], |row| row.get::<_, String>(1))
            .unwrap()
            .collect::<Result<Vec<_>, _>>()
            .unwrap();
        columns.sort();
        assert!(!columns.iter().any(|name| name == "hospital_code"));
        assert!(!columns.iter().any(|name| name == "search_terms"));
    }

    #[test]
    fn test_hospital_catalog_bm25_search_hits_alias() {
        let dir = tempdir().unwrap();
        let index = HospitalStore::create_in_dir(dir.path()).unwrap();
        index
            .rebuild_hospital_catalog_from_documents(&[
                SqliteDocument {
                    id: "h1".to_string(),
                    canonical_name: "北京大学第三医院".to_string(),
                    aliases: vec!["北医三院".to_string()],
                    payload: json!({"pv": "北京市", "ct": "北京市"}),
                },
                SqliteDocument {
                    id: "h2".to_string(),
                    canonical_name: "复旦大学附属中山医院".to_string(),
                    aliases: vec!["复旦中山医院".to_string()],
                    payload: json!({"pv": "上海市", "ct": "上海市"}),
                },
            ])
            .unwrap();

        let result = search_hospital_catalog(&index, "北医三院", 5).unwrap();
        assert_eq!(result.hits[0].id, "h1");
        assert_eq!(result.hits[0].canonical_name, "北京大学第三医院");
        assert!(result.hits[0].score > 0.0);
    }

    #[test]
    fn test_hospital_catalog_bm25_search_debug_beijing_rehab_hospital() {
        let dir = tempdir().unwrap();
        let index = HospitalStore::create_in_dir(dir.path()).unwrap();
        index
            .rebuild_hospital_catalog_from_documents(&[
                SqliteDocument {
                    id: "h1".to_string(),
                    canonical_name: "北京工人疗养院(北京市西山医院、北京康复中心)".to_string(),
                    aliases: vec![
                        "北京康复中心".to_string(),
                        "北京市西山医院".to_string(),
                        "北京工人疗养院".to_string(),
                    ],
                    payload: json!({"pv": "北京市", "ct": "北京市", "dt": "石景山区"}),
                },
                SqliteDocument {
                    id: "h2".to_string(),
                    canonical_name: "首都医科大学附属北京康复医院".to_string(),
                    aliases: vec!["北京康复医院".to_string()],
                    payload: json!({"pv": "北京市", "ct": "北京市", "dt": "丰台区"}),
                },
                SqliteDocument {
                    id: "h3".to_string(),
                    canonical_name: "首都医科大学附属北京天坛医院".to_string(),
                    aliases: vec!["北京天坛医院".to_string()],
                    payload: json!({"pv": "北京市", "ct": "北京市", "dt": "丰台区"}),
                },
            ])
            .unwrap();

        let result = search_hospital_catalog(&index, "首都医科大学附属北京康复医院", 5).unwrap();
        println!(
            "rehab_query_hits={}",
            serde_json::to_string_pretty(&result.hits).unwrap()
        );

        assert!(!result.hits.is_empty());
    }

    #[test]
    #[ignore = "requires populated local/data/sqlite-hospital"]
    fn test_local_sqlite_hospital_recall_for_beijing_rehab_hospital() {
        let index_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../local/data/sqlite-hospital");
        assert!(index_dir.exists(), "missing {}", index_dir.display());

        let index = HospitalStore::open_in_dir(&index_dir).unwrap();
        let result = search_hospital_catalog(&index, "首都医科大学附属北京康复医院", 10).unwrap();
        println!(
            "local_sqlite_rehab_hits={}",
            serde_json::to_string_pretty(&result.hits).unwrap()
        );
        assert!(!result.hits.is_empty());
    }

    #[test]
    fn test_insurer_hospital_sample_jsonl_import() {
        let dir = tempdir().unwrap();
        let input_path = dir.path().join("zj.jsonl");
        fs::write(
            &input_path,
            concat!(
                "{\"columns\":[",
                "{\"name\":\"医院名称\",\"dtype\":\"string\"},",
                "{\"name\":\"医院代码\",\"dtype\":\"string\"},",
                "{\"name\":\"省\",\"dtype\":\"string\"},",
                "{\"name\":\"市\",\"dtype\":\"string\"},",
                "{\"name\":\"县\",\"dtype\":\"string\"},",
                "{\"name\":\"医院等级\",\"dtype\":\"string\"},",
                "{\"name\":\"甲乙丙\",\"dtype\":\"string\"},",
                "{\"name\":\"分词\",\"dtype\":\"list[string]\"},",
                "{\"name\":\"公私立\",\"dtype\":\"str\"}",
                "]}\n",
                "[\"上海中治职工医院\",\"0000001\",\"上海市\",\"上海市\",\"宝山区\",\"二级\",\"乙等\",[\"完全错误\",\"无关词\"],\"公立\"]\n",
                "[\"上海华顺医院\",\"0000002\",\"上海市\",\"上海市\",\"静安区\",null,null,[\"另一个错误词\"],\"未知\"]\n",
            ),
        )
        .unwrap();

        let index = InsurerHospitalStore::create_in_dir(dir.path()).unwrap();
        let stats = index
            .rebuild_insurer_hospital_documents_from_jsonl_parallel(&input_path, "zj", 2, 8)
            .unwrap();
        assert_eq!(stats.rows_read, 2);
        assert_eq!(stats.rows_indexed, 2);

        let docs = index.all_insurer_hospital_documents().unwrap();
        assert_eq!(docs.len(), 2);
        assert_eq!(docs[0].id, "zj\t0000001");
        assert_eq!(docs[0].payload["tier"], "二级");
        assert_eq!(docs[0].payload["rating"], "乙等");
        assert_eq!(docs[0].payload["ownership"], "公立");

        let result = index
            .search_insurer_hospital_documents_bm25("上海中治职工医院", 5)
            .unwrap();
        assert_eq!(result.hits[0].id, "zj\t0000001");
    }

    #[test]
    fn test_find_insurer_hospital_documents_by_name_normalized_exact_match() {
        let dir = tempdir().unwrap();
        let index = InsurerHospitalStore::create_in_dir(dir.path()).unwrap();
        index
            .rebuild_insurer_hospital_documents_from_documents(&[
                SqliteDocument {
                    id: "zj\t001".to_string(),
                    canonical_name: "北京工人疗养院".to_string(),
                    aliases: Vec::new(),
                    payload: json!({
                        "insurer_id": "zj",
                        "insurer_hospital_code": "001",
                    }),
                },
                SqliteDocument {
                    id: "zj\t002".to_string(),
                    canonical_name: "北京工人疗养院 ".to_string(),
                    aliases: Vec::new(),
                    payload: json!({
                        "insurer_id": "zj",
                        "insurer_hospital_code": "002",
                    }),
                },
                SqliteDocument {
                    id: "abc\t001".to_string(),
                    canonical_name: "北京工人疗养院".to_string(),
                    aliases: Vec::new(),
                    payload: json!({
                        "insurer_id": "abc",
                        "insurer_hospital_code": "001",
                    }),
                },
            ])
            .unwrap();

        let hits = index
            .find_insurer_hospital_documents_by_name("zj", " 北京工人疗养院 ")
            .unwrap();
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].id, "zj\t001");
        assert_eq!(hits[1].id, "zj\t002");

        let other = index
            .find_insurer_hospital_documents_by_name("abc", "北京工人疗养院")
            .unwrap();
        assert_eq!(other.len(), 1);
        assert_eq!(other[0].id, "abc\t001");
    }
}
