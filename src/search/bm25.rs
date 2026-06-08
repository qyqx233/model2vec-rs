use std::path::{Path, PathBuf};

use anyhow::Context;
use serde::Serialize;
use serde_json::Value;

use crate::search::{
    document_import::{ImportStats, InputFormat, SearchDocument},
    domain::SearchDomain,
    settings::SearchSettings,
    sqlite_backend,
};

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
}

impl SearchService {
    pub fn new(settings: SearchSettings) -> Self {
        Self { settings }
    }

    pub fn load_existing(&self) -> anyhow::Result<()> {
        self.settings.ensure_dirs()
    }

    pub fn loaded_domains(&self) -> Vec<SearchDomain> {
        let mut domains = SearchDomain::all()
            .into_iter()
            .filter(|domain| sqlite_backend::present_on_disk(&self.settings, *domain))
            .collect::<Vec<_>>();
        domains.sort_by_key(|domain| domain.as_str());
        domains
    }

    pub fn is_loaded(&self, domain: SearchDomain) -> bool {
        sqlite_backend::present_on_disk(&self.settings, domain)
    }

    pub fn settings(&self) -> &SearchSettings {
        &self.settings
    }

    pub fn index_info(&self) -> Vec<IndexInfo> {
        SearchDomain::all()
            .into_iter()
            .map(|domain| sqlite_backend::index_info(&self.settings, domain))
            .collect()
    }

    pub fn search(&self, domain: SearchDomain, query: SearchQuery) -> anyhow::Result<SearchResult> {
        sqlite_backend::search(&self.settings, domain, query)
    }

    pub fn is_store_loaded(&self, domain: SearchDomain) -> bool {
        self.is_loaded(domain)
    }

    pub fn get_document(&self, domain: SearchDomain, id: &str) -> anyhow::Result<Option<SearchDocument>> {
        sqlite_backend::get_document(&self.settings, domain, id)
    }

    pub fn all_documents(&self, domain: SearchDomain) -> anyhow::Result<Vec<SearchDocument>> {
        sqlite_backend::all_documents(&self.settings, domain)
    }

    pub fn update_document(&self, doc: SearchDocument) -> anyhow::Result<Option<SearchDocument>> {
        sqlite_backend::update_document(&self.settings, doc)
    }

    pub fn upsert_document(&self, doc: SearchDocument) -> anyhow::Result<SearchDocument> {
        sqlite_backend::upsert_document(&self.settings, doc)
    }

    pub fn update_documents(&self, docs: Vec<SearchDocument>) -> anyhow::Result<Option<Vec<SearchDocument>>> {
        sqlite_backend::update_documents(&self.settings, docs)
    }

    pub fn search_for_agent(&self, domain: SearchDomain, query: SearchQuery) -> anyhow::Result<AgentSearchResult> {
        sqlite_backend::search_for_agent(&self.settings, domain, query)
    }

    pub fn rebuild_from_file(
        &self,
        domain: SearchDomain,
        input_path: &Path,
        format: Option<InputFormat>,
    ) -> anyhow::Result<RebuildResult> {
        self.settings
            .ensure_dirs()
            .context("failed to prepare sqlite search directories")?;
        sqlite_backend::rebuild_from_file(&self.settings, domain, input_path, format)
    }

    pub fn rebuild_from_documents(
        &self,
        domain: SearchDomain,
        docs: Vec<SearchDocument>,
    ) -> anyhow::Result<RebuildResult> {
        self.settings
            .ensure_dirs()
            .context("failed to prepare sqlite search directories")?;
        sqlite_backend::rebuild_from_documents(&self.settings, domain, docs)
    }
}
