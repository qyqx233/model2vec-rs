use std::{
    collections::HashMap,
    fs,
    path::{Path, PathBuf},
    sync::{Arc, RwLock},
};

use anyhow::{anyhow, bail, Context};
use serde::Serialize;
use serde_json::Value;
use tantivy::{
    collector::{Count, TopDocs},
    query::{AllQuery, BooleanQuery, BoostQuery, FuzzyTermQuery, Occur, Query, QueryParser, TermQuery},
    schema::{
        document::{TantivyDocument, Value as _},
        Field, IndexRecordOption, Schema, TextFieldIndexing, TextOptions, STORED, STRING, TEXT,
    },
    tokenizer::NgramTokenizer,
    Index, IndexReader, IndexWriter, Term,
};

use crate::search::{
    document_import::{DocumentStream, ImportStats, InputFormat, SearchDocument},
    domain::SearchDomain,
    query_normalize::{normalize_document, normalize_query, query_variants},
    settings::{replace_dir_atomically, SearchSettings},
    sqlite_backend,
};

#[derive(Debug, Clone)]
pub struct Bm25Fields {
    pub id: Field,
    pub domain: Field,
    pub canonical_name: Field,
    pub canonical_name_raw: Field,
    pub aliases: Field,
    pub search_text: Field,
    pub payload: Field,
}

pub struct Bm25Index {
    pub domain: SearchDomain,
    pub index_dir: PathBuf,
    pub index: Index,
    pub reader: IndexReader,
    pub schema: Schema,
    pub fields: Bm25Fields,
}

#[derive(Debug, Clone)]
pub struct SearchQuery {
    pub raw_query: String,
    pub limit: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct SearchHit {
    pub id: String,
    pub canonical_name: String,
    pub score: f32,
    pub payload: Value,
}

#[derive(Debug, Clone, Serialize)]
pub struct SearchResult {
    pub domain: String,
    pub query: String,
    pub normalized_query: String,
    pub hits: Vec<SearchHit>,
}

#[derive(Debug, Clone, Serialize)]
pub struct AgentSearchHit {
    pub score: f32,
    pub document: SearchDocument,
}

#[derive(Debug, Clone, Serialize)]
pub struct AgentSearchResult {
    pub domain: String,
    pub query: String,
    pub normalized_query: String,
    pub hits: Vec<AgentSearchHit>,
}

#[derive(Debug, Clone)]
pub struct RebuildResult {
    pub domain: SearchDomain,
    pub index_dir: PathBuf,
    pub stats: ImportStats,
}

#[derive(Debug, Clone, Serialize)]
pub struct IndexInfo {
    pub domain: String,
    pub index_dir: String,
    pub loaded: bool,
    pub present_on_disk: bool,
}

pub struct SearchService {
    settings: SearchSettings,
    indexes: RwLock<HashMap<SearchDomain, Arc<Bm25Index>>>,
}

impl Bm25Index {
    pub fn create_in_dir(domain: SearchDomain, dir: &Path) -> anyhow::Result<Self> {
        fs::create_dir_all(dir).with_context(|| format!("failed to create {}", dir.display()))?;
        let (schema, fields) = Self::build_schema();
        let index = Index::create_in_dir(dir, schema.clone())
            .with_context(|| format!("failed to create index in {}", dir.display()))?;
        Self::register_tokenizers(&index)?;
        let reader = index.reader().context("failed to create index reader")?;
        Ok(Self {
            domain,
            index_dir: dir.to_path_buf(),
            index,
            reader,
            schema,
            fields,
        })
    }

    pub fn open_in_dir(domain: SearchDomain, dir: &Path) -> anyhow::Result<Self> {
        let index = Index::open_in_dir(dir).with_context(|| format!("failed to open index in {}", dir.display()))?;
        Self::register_tokenizers(&index)?;
        let schema = index.schema();
        let fields = Self::resolve_fields(&schema)?;
        let reader = index.reader().context("failed to create index reader")?;
        Ok(Self {
            domain,
            index_dir: dir.to_path_buf(),
            index,
            reader,
            schema,
            fields,
        })
    }

    pub fn build_schema() -> (Schema, Bm25Fields) {
        let mut builder = Schema::builder();

        let id = builder.add_text_field("id", STRING | STORED);
        let domain = builder.add_text_field("domain", STRING | STORED);
        let canonical_name = builder.add_text_field("canonical_name", TEXT | STORED);
        let canonical_name_raw = builder.add_text_field("canonical_name_raw", STRING | STORED);
        let aliases = builder.add_text_field("aliases", TEXT | STORED);

        let search_text = builder.add_text_field(
            "search_text",
            TextOptions::default().set_indexing_options(
                TextFieldIndexing::default()
                    .set_tokenizer("ngram_2_3")
                    .set_index_option(IndexRecordOption::WithFreqsAndPositions),
            ),
        );

        let payload = builder.add_text_field("payload", TextOptions::default().set_stored());
        let schema = builder.build();

        (
            schema,
            Bm25Fields {
                id,
                domain,
                canonical_name,
                canonical_name_raw,
                aliases,
                search_text,
                payload,
            },
        )
    }

    pub fn register_tokenizers(index: &Index) -> anyhow::Result<()> {
        let ngram = NgramTokenizer::new(2, 3, false).context("failed to build ngram tokenizer")?;
        index.tokenizers().register("ngram_2_3", ngram);
        Ok(())
    }

    pub fn reload(&self) -> anyhow::Result<()> {
        self.reader.reload().context("failed to reload index reader")
    }

    pub fn search(&self, query: &SearchQuery) -> anyhow::Result<SearchResult> {
        let limit = query.limit.min(self.domain.config().max_limit).max(1);
        let (normalized_query, built_query) = self.build_query(&query.raw_query)?;
        let searcher = self.reader.searcher();
        let top_docs = searcher
            .search(built_query.as_ref(), &TopDocs::with_limit(limit))
            .context("search execution failed")?;

        let mut hits = Vec::with_capacity(top_docs.len());
        for (score, address) in top_docs {
            let doc: TantivyDocument = searcher.doc(address).context("failed to fetch stored document")?;
            let id = get_text(&doc, self.fields.id, "id")?;
            let canonical_name = get_text(&doc, self.fields.canonical_name, "canonical_name")?;
            let payload = get_payload(&doc, self.fields.payload)?;
            hits.push(SearchHit {
                id,
                canonical_name,
                score,
                payload,
            });
        }

        Ok(SearchResult {
            domain: self.domain.as_str().to_string(),
            query: query.raw_query.clone(),
            normalized_query,
            hits,
        })
    }

    fn build_query(&self, raw_query: &str) -> anyhow::Result<(String, Box<dyn Query>)> {
        let normalized_query = normalize_query(self.domain, raw_query);
        if normalized_query.is_empty() {
            bail!("query is empty after normalization");
        }
        let variants = query_variants(self.domain, raw_query);

        let boosts = self.domain.config().boosts;
        let mut parser = QueryParser::for_index(
            &self.index,
            vec![self.fields.canonical_name, self.fields.aliases, self.fields.search_text],
        );
        parser.set_conjunction_by_default();
        parser.set_field_boost(self.fields.canonical_name, boosts.canonical_name);
        parser.set_field_boost(self.fields.aliases, boosts.aliases);
        parser.set_field_boost(self.fields.search_text, boosts.search_text);

        let mut clauses = Vec::new();
        for variant in variants {
            let parsed_query = parser
                .parse_query(&variant)
                .with_context(|| format!("failed to build search query from {variant}"))?;
            clauses.push((Occur::Should, parsed_query));

            let exact_term = Term::from_field_text(self.fields.canonical_name_raw, &variant);
            let exact_query: Box<dyn Query> = Box::new(BoostQuery::new(
                Box::new(TermQuery::new(exact_term, IndexRecordOption::Basic)),
                boosts.exact_name,
            ));
            clauses.push((Occur::Should, exact_query));

            if self.domain.config().enable_fuzzy {
                if let Some(distance) = fuzzy_distance(&variant) {
                    let fuzzy_term = Term::from_field_text(self.fields.canonical_name_raw, &variant);
                    let fuzzy_query: Box<dyn Query> = Box::new(BoostQuery::new(
                        Box::new(FuzzyTermQuery::new(fuzzy_term, distance, true)),
                        boosts.canonical_name,
                    ));
                    clauses.push((Occur::Should, fuzzy_query));
                }
            }
        }

        Ok((normalized_query, Box::new(BooleanQuery::new(clauses))))
    }

    fn replace_document(&self, id: &str, doc: SearchDocument) -> anyhow::Result<()> {
        let mut writer = self.index.writer(50_000_000).context("failed to create index writer")?;
        let term = Term::from_field_text(self.fields.id, id);
        writer.delete_term(term);
        self.add_document(&mut writer, doc)?;
        writer.commit().context("failed to commit updated document")?;
        self.reload()?;
        Ok(())
    }

    fn replace_documents(&self, docs: &[SearchDocument]) -> anyhow::Result<()> {
        let mut writer = self.index.writer(50_000_000).context("failed to create index writer")?;
        for doc in docs {
            let term = Term::from_field_text(self.fields.id, &doc.id);
            writer.delete_term(term);
            self.add_document(&mut writer, doc.clone())?;
        }
        writer.commit().context("failed to commit updated documents")?;
        self.reload()?;
        Ok(())
    }

    fn add_document(&self, writer: &mut IndexWriter, doc: SearchDocument) -> anyhow::Result<()> {
        let normalized = normalize_document(self.domain, &doc.canonical_name, &doc.aliases);
        let mut tantivy_doc = TantivyDocument::default();
        tantivy_doc.add_text(self.fields.id, doc.id);
        tantivy_doc.add_text(self.fields.domain, doc.domain.as_str());
        tantivy_doc.add_text(self.fields.canonical_name, doc.canonical_name);
        tantivy_doc.add_text(self.fields.canonical_name_raw, normalized.canonical_name_raw);
        for alias in doc.aliases {
            tantivy_doc.add_text(self.fields.aliases, alias);
        }
        for text in normalized.aliases {
            tantivy_doc.add_text(self.fields.aliases, text);
        }
        for text in normalized.search_texts {
            tantivy_doc.add_text(self.fields.search_text, text);
        }
        let payload = serde_json::to_string(&doc.payload).context("failed to encode payload")?;
        tantivy_doc.add_text(self.fields.payload, payload);
        writer
            .add_document(tantivy_doc)
            .context("failed to add document to index")?;
        Ok(())
    }

    fn get_document(&self, id: &str) -> anyhow::Result<Option<SearchDocument>> {
        let searcher = self.reader.searcher();
        let term = Term::from_field_text(self.fields.id, id);
        let query = TermQuery::new(term, IndexRecordOption::Basic);
        let top_docs = searcher
            .search(&query, &TopDocs::with_limit(1))
            .context("failed to fetch document by id")?;
        let Some((_, address)) = top_docs.into_iter().next() else {
            return Ok(None);
        };
        let doc: TantivyDocument = searcher.doc(address).context("failed to fetch stored document")?;
        Ok(Some(self.search_document_from_tantivy(&doc)?))
    }

    fn all_documents(&self) -> anyhow::Result<Vec<SearchDocument>> {
        let searcher = self.reader.searcher();
        let all = AllQuery;
        let count = searcher
            .search(&all, &Count)
            .context("failed to count index documents")?;
        if count == 0 {
            return Ok(Vec::new());
        }

        let top_docs = searcher
            .search(&all, &TopDocs::with_limit(count))
            .context("failed to enumerate index documents")?;
        let mut docs = Vec::with_capacity(top_docs.len());
        for (_, address) in top_docs {
            let doc: TantivyDocument = searcher.doc(address).context("failed to fetch stored document")?;
            docs.push(self.search_document_from_tantivy(&doc)?);
        }
        Ok(docs)
    }

    fn search_document_from_tantivy(&self, doc: &TantivyDocument) -> anyhow::Result<SearchDocument> {
        Ok(SearchDocument {
            id: get_text(doc, self.fields.id, "id")?,
            domain: self.domain,
            canonical_name: get_text(doc, self.fields.canonical_name, "canonical_name")?,
            aliases: get_texts(doc, self.fields.aliases),
            payload: get_payload(doc, self.fields.payload)?,
        })
    }

    fn resolve_fields(schema: &Schema) -> anyhow::Result<Bm25Fields> {
        Ok(Bm25Fields {
            id: schema.get_field("id").context("missing field id")?,
            domain: schema.get_field("domain").context("missing field domain")?,
            canonical_name: schema
                .get_field("canonical_name")
                .context("missing field canonical_name")?,
            canonical_name_raw: schema
                .get_field("canonical_name_raw")
                .context("missing field canonical_name_raw")?,
            aliases: schema.get_field("aliases").context("missing field aliases")?,
            search_text: schema.get_field("search_text").context("missing field search_text")?,
            payload: schema.get_field("payload").context("missing field payload")?,
        })
    }
}

fn fuzzy_distance(value: &str) -> Option<u8> {
    let chars = value.chars().count();
    if chars < 4 {
        None
    } else if chars < 8 {
        Some(1)
    } else {
        Some(2)
    }
}

impl SearchService {
    pub fn new(settings: SearchSettings) -> Self {
        Self {
            settings,
            indexes: RwLock::new(HashMap::new()),
        }
    }

    pub fn load_existing(&self) -> anyhow::Result<()> {
        self.settings.ensure_dirs()?;
        let mut indexes = self.indexes.write().expect("search index lock poisoned");
        indexes.clear();

        for domain in SearchDomain::all() {
            if uses_sqlite_backend(&self.settings, domain) {
                continue;
            }
            let index_dir = self.settings.current_index_dir(domain);
            if index_dir.join("meta.json").exists() {
                let index = Bm25Index::open_in_dir(domain, &index_dir)?;
                indexes.insert(domain, Arc::new(index));
            }
        }

        Ok(())
    }

    pub fn loaded_domains(&self) -> Vec<SearchDomain> {
        let indexes = self.indexes.read().expect("search index lock poisoned");
        let mut domains: Vec<SearchDomain> = indexes.keys().copied().collect();
        for domain in SearchDomain::all() {
            if uses_sqlite_backend(&self.settings, domain) && !domains.contains(&domain) {
                let present = sqlite_backend::present_on_disk(&self.settings, domain);
                if present {
                    domains.push(domain);
                }
            }
        }
        domains.sort_by_key(|domain| domain.as_str());
        domains
    }

    pub fn is_loaded(&self, domain: SearchDomain) -> bool {
        if uses_sqlite_backend(&self.settings, domain) {
            return sqlite_backend::present_on_disk(&self.settings, domain);
        }
        let indexes = self.indexes.read().expect("search index lock poisoned");
        indexes.contains_key(&domain)
    }

    pub fn settings(&self) -> &SearchSettings {
        &self.settings
    }

    pub fn index_info(&self) -> Vec<IndexInfo> {
        let indexes = self.indexes.read().expect("search index lock poisoned");
        SearchDomain::all()
            .into_iter()
            .map(|domain| {
                if uses_sqlite_backend(&self.settings, domain) {
                    return sqlite_backend::index_info(&self.settings, domain);
                }
                let index_dir = self.settings.current_index_dir(domain);
                IndexInfo {
                    domain: domain.as_str().to_string(),
                    index_dir: index_dir.display().to_string(),
                    loaded: indexes.contains_key(&domain),
                    present_on_disk: index_dir.join("meta.json").exists(),
                }
            })
            .collect()
    }

    pub fn search(&self, domain: SearchDomain, query: SearchQuery) -> anyhow::Result<SearchResult> {
        if uses_sqlite_backend(&self.settings, domain) {
            return sqlite_backend::search(&self.settings, domain, query);
        }
        let index = {
            let indexes = self.indexes.read().expect("search index lock poisoned");
            indexes
                .get(&domain)
                .cloned()
                .ok_or_else(|| anyhow!("index is not loaded for domain {}", domain.as_str()))?
        };

        index.search(&query)
    }

    pub fn is_store_loaded(&self, domain: SearchDomain) -> bool {
        self.is_loaded(domain)
    }

    pub fn get_document(&self, domain: SearchDomain, id: &str) -> anyhow::Result<Option<SearchDocument>> {
        if uses_sqlite_backend(&self.settings, domain) {
            return sqlite_backend::get_document(&self.settings, domain, id);
        }
        let index = {
            let indexes = self.indexes.read().expect("search index lock poisoned");
            indexes
                .get(&domain)
                .cloned()
                .ok_or_else(|| anyhow!("index is not loaded for domain {}", domain.as_str()))?
        };

        index.get_document(id)
    }

    pub fn all_documents(&self, domain: SearchDomain) -> anyhow::Result<Vec<SearchDocument>> {
        if uses_sqlite_backend(&self.settings, domain) {
            return sqlite_backend::all_documents(&self.settings, domain);
        }
        let index = {
            let indexes = self.indexes.read().expect("search index lock poisoned");
            indexes
                .get(&domain)
                .cloned()
                .ok_or_else(|| anyhow!("index is not loaded for domain {}", domain.as_str()))?
        };

        index.all_documents()
    }

    pub fn update_document(&self, doc: SearchDocument) -> anyhow::Result<Option<SearchDocument>> {
        if uses_sqlite_backend(&self.settings, doc.domain) {
            return sqlite_backend::update_document(&self.settings, doc);
        }
        let index = {
            let indexes = self.indexes.read().expect("search index lock poisoned");
            indexes
                .get(&doc.domain)
                .cloned()
                .ok_or_else(|| anyhow!("index is not loaded for domain {}", doc.domain.as_str()))?
        };

        let existing = index.get_document(&doc.id)?;
        if existing.is_none() {
            return Ok(None);
        }

        index.replace_document(&doc.id, doc.clone())?;
        index.get_document(&doc.id)
    }

    pub fn upsert_document(&self, doc: SearchDocument) -> anyhow::Result<SearchDocument> {
        if uses_sqlite_backend(&self.settings, doc.domain) {
            return sqlite_backend::upsert_document(&self.settings, doc);
        }
        self.settings.ensure_dirs()?;
        let domain = doc.domain;
        let doc_id = doc.id.clone();
        let index = self.index_for_write(domain)?;
        index.replace_document(&doc_id, doc)?;
        index.get_document(&doc_id)?.ok_or_else(|| {
            anyhow!(
                "document {doc_id} is missing from index for domain {} after upsert",
                domain.as_str()
            )
        })
    }

    pub fn update_documents(&self, docs: Vec<SearchDocument>) -> anyhow::Result<Option<Vec<SearchDocument>>> {
        let Some(first) = docs.first() else {
            return Ok(Some(Vec::new()));
        };
        if uses_sqlite_backend(&self.settings, first.domain) {
            return sqlite_backend::update_documents(&self.settings, docs);
        }
        let domain = first.domain;
        if docs.iter().any(|doc| doc.domain != domain) {
            bail!("all documents in a batch update must belong to the same domain");
        }

        let index = {
            let indexes = self.indexes.read().expect("search index lock poisoned");
            indexes
                .get(&domain)
                .cloned()
                .ok_or_else(|| anyhow!("index is not loaded for domain {}", domain.as_str()))?
        };

        for doc in &docs {
            if index.get_document(&doc.id)?.is_none() {
                return Ok(None);
            }
        }

        index.replace_documents(&docs)?;

        let mut updated = Vec::with_capacity(docs.len());
        for doc in docs {
            let refreshed = index.get_document(&doc.id)?.ok_or_else(|| {
                anyhow!(
                    "document {} is missing from index for domain {} after batch update",
                    doc.id,
                    domain.as_str()
                )
            })?;
            updated.push(refreshed);
        }
        Ok(Some(updated))
    }

    pub fn search_for_agent(&self, domain: SearchDomain, query: SearchQuery) -> anyhow::Result<AgentSearchResult> {
        if uses_sqlite_backend(&self.settings, domain) {
            return sqlite_backend::search_for_agent(&self.settings, domain, query);
        }

        let result = self.search(domain, query)?;
        let mut hits = Vec::with_capacity(result.hits.len());
        for hit in result.hits {
            let doc = self.get_document(domain, &hit.id)?.ok_or_else(|| {
                anyhow!(
                    "document {} is missing from index for domain {}",
                    hit.id,
                    domain.as_str()
                )
            })?;
            hits.push(AgentSearchHit {
                score: hit.score,
                document: doc,
            });
        }

        Ok(AgentSearchResult {
            domain: result.domain,
            query: result.query,
            normalized_query: result.normalized_query,
            hits,
        })
    }

    pub fn rebuild_from_file(
        &self,
        domain: SearchDomain,
        input_path: &Path,
        format: Option<InputFormat>,
    ) -> anyhow::Result<RebuildResult> {
        if uses_sqlite_backend(&self.settings, domain) {
            return sqlite_backend::rebuild_from_file(&self.settings, domain, input_path, format);
        }
        self.settings.ensure_dirs()?;
        let staging_dir = self.settings.next_staging_dir(domain);
        if staging_dir.exists() {
            fs::remove_dir_all(&staging_dir).context("failed to clean staging directory")?;
        }
        let staging_index_dir = staging_dir.join("index");

        let mut stream = DocumentStream::open(input_path, domain, format)?;
        let mut stats = ImportStats::default();

        {
            let index = Bm25Index::create_in_dir(domain, &staging_index_dir)?;
            let mut writer = index
                .index
                .writer(50_000_000)
                .context("failed to create index writer")?;
            while let Some(doc) = stream.next_document()? {
                stats.rows_read += 1;
                index.add_document(&mut writer, doc)?;
                stats.rows_indexed += 1;
            }
            writer.commit().context("failed to commit rebuilt index")?;
            index.reload()?;
        }

        let live_domain_dir = self.settings.current_domain_dir(domain);
        replace_dir_atomically(&staging_dir, &live_domain_dir)?;
        let live_index = Bm25Index::open_in_dir(domain, &self.settings.current_index_dir(domain))?;
        let index_dir = live_index.index_dir.clone();
        self.swap_index(domain, live_index)?;

        Ok(RebuildResult {
            domain,
            index_dir,
            stats,
        })
    }

    pub fn rebuild_from_documents(
        &self,
        domain: SearchDomain,
        docs: Vec<SearchDocument>,
    ) -> anyhow::Result<RebuildResult> {
        if uses_sqlite_backend(&self.settings, domain) {
            return sqlite_backend::rebuild_from_documents(&self.settings, domain, docs);
        }
        self.settings.ensure_dirs()?;
        let staging_dir = self.settings.next_staging_dir(domain);
        if staging_dir.exists() {
            fs::remove_dir_all(&staging_dir).context("failed to clean staging directory")?;
        }
        let staging_index_dir = staging_dir.join("index");
        let mut stats = ImportStats::default();

        {
            let index = Bm25Index::create_in_dir(domain, &staging_index_dir)?;
            let mut writer = index
                .index
                .writer(50_000_000)
                .context("failed to create index writer")?;
            for doc in docs {
                if doc.domain != domain {
                    bail!(
                        "document {} belongs to {}, expected {}",
                        doc.id,
                        doc.domain.as_str(),
                        domain.as_str()
                    );
                }
                stats.rows_read += 1;
                index.add_document(&mut writer, doc)?;
                stats.rows_indexed += 1;
            }
            writer.commit().context("failed to commit rebuilt index")?;
            index.reload()?;
        }

        let live_domain_dir = self.settings.current_domain_dir(domain);
        replace_dir_atomically(&staging_dir, &live_domain_dir)?;
        let live_index = Bm25Index::open_in_dir(domain, &self.settings.current_index_dir(domain))?;
        let index_dir = live_index.index_dir.clone();
        self.swap_index(domain, live_index)?;

        Ok(RebuildResult {
            domain,
            index_dir,
            stats,
        })
    }

    fn swap_index(&self, domain: SearchDomain, new_index: Bm25Index) -> anyhow::Result<()> {
        let mut indexes = self.indexes.write().expect("search index lock poisoned");
        indexes.insert(domain, Arc::new(new_index));
        Ok(())
    }

    fn index_for_write(&self, domain: SearchDomain) -> anyhow::Result<Arc<Bm25Index>> {
        if let Some(index) = {
            let indexes = self.indexes.read().expect("search index lock poisoned");
            indexes.get(&domain).cloned()
        } {
            return Ok(index);
        }

        let index_dir = self.settings.current_index_dir(domain);
        let index = if index_dir.join("meta.json").exists() {
            Bm25Index::open_in_dir(domain, &index_dir)?
        } else {
            Bm25Index::create_in_dir(domain, &index_dir)?
        };
        self.swap_index(domain, index)?;

        let indexes = self.indexes.read().expect("search index lock poisoned");
        indexes
            .get(&domain)
            .cloned()
            .ok_or_else(|| anyhow!("index is not loaded for domain {}", domain.as_str()))
    }
}

fn uses_sqlite_backend(settings: &SearchSettings, domain: SearchDomain) -> bool {
    matches!(domain, SearchDomain::Hospital | SearchDomain::InsurerHospital) && settings.use_sqlite_backend(domain)
}

fn get_text(doc: &TantivyDocument, field: Field, field_name: &str) -> anyhow::Result<String> {
    doc.get_first(field)
        .and_then(|value| value.as_str())
        .map(str::to_string)
        .ok_or_else(|| anyhow!("missing stored field {field_name}"))
}

fn get_payload(doc: &TantivyDocument, field: Field) -> anyhow::Result<Value> {
    let raw = get_text(doc, field, "payload")?;
    serde_json::from_str(&raw).context("failed to parse stored payload")
}

fn get_texts(doc: &TantivyDocument, field: Field) -> Vec<String> {
    let mut values = Vec::new();
    for value in doc.get_all(field).filter_map(|value| value.as_str()) {
        if !values.iter().any(|existing| existing == value) {
            values.push(value.to_string());
        }
    }
    values
}
