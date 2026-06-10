use std::{
    collections::HashMap,
    fs,
    path::Path,
    path::PathBuf,
    sync::{Arc, Mutex, OnceLock},
};

use anyhow::{anyhow, bail, Context};
use medical_search_sqlite::{HospitalStore, InsurerHospitalStore, SqliteDocument};

use crate::search::{
    bm25::{IndexInfo, RebuildResult},
    document_import::{DocumentStream, ImportStats, InputFormat, SearchDocument},
    domain::SearchDomain,
    settings::{replace_dir_atomically, SearchSettings},
};

use super::convert::{search_document_from_sqlite, sqlite_document_from_search};

#[derive(Clone)]
pub(super) enum SqliteStore {
    Hospital(Arc<HospitalStore>),
    Insurer(Arc<InsurerHospitalStore>),
}

type SqliteStoreCache = HashMap<(SearchDomain, PathBuf), SqliteStore>;

pub(crate) fn present_on_disk(settings: &SearchSettings, domain: SearchDomain) -> bool {
    sqlite_db_path(settings, domain).exists()
}

pub(crate) fn index_info(settings: &SearchSettings, domain: SearchDomain) -> IndexInfo {
    let index_dir = settings.sqlite_index_dir(domain);
    IndexInfo {
        domain: domain.as_str().to_string(),
        index_dir: index_dir.display().to_string(),
        loaded: present_on_disk(settings, domain),
        present_on_disk: present_on_disk(settings, domain),
    }
}

pub(crate) fn get_document(
    settings: &SearchSettings,
    domain: SearchDomain,
    id: &str,
) -> anyhow::Result<Option<SearchDocument>> {
    let store = open_existing_store(settings, domain)?;
    let doc = match store {
        SqliteStore::Hospital(store) => store.get_hospital_catalog_document(id)?,
        SqliteStore::Insurer(store) => store.get_insurer_hospital_document(id)?,
    };
    Ok(doc.map(|doc| search_document_from_sqlite(domain, doc)))
}

pub(crate) fn all_documents(settings: &SearchSettings, domain: SearchDomain) -> anyhow::Result<Vec<SearchDocument>> {
    let store = open_existing_store(settings, domain)?;
    let docs = match store {
        SqliteStore::Hospital(store) => store.all_hospital_catalog_documents()?,
        SqliteStore::Insurer(store) => store.all_insurer_hospital_documents()?,
    };
    Ok(docs
        .into_iter()
        .map(|doc| search_document_from_sqlite(domain, doc))
        .collect())
}

pub(crate) fn update_document(
    settings: &SearchSettings,
    doc: SearchDocument,
) -> anyhow::Result<Option<SearchDocument>> {
    let domain = doc.domain;
    let store = open_existing_store(settings, domain)?;
    let doc_id = doc.id.clone();

    let exists = match &store {
        SqliteStore::Hospital(store) => store.get_hospital_catalog_document(&doc_id)?.is_some(),
        SqliteStore::Insurer(store) => store.get_insurer_hospital_document(&doc_id)?.is_some(),
    };
    if !exists {
        return Ok(None);
    }

    match store {
        SqliteStore::Hospital(store) => store.upsert_hospital_catalog_document(sqlite_document_from_search(doc))?,
        SqliteStore::Insurer(store) => store.upsert_insurer_hospital_document(sqlite_document_from_search(doc))?,
    }

    get_document(settings, domain, &doc_id)
}

pub(crate) fn upsert_document(settings: &SearchSettings, doc: SearchDocument) -> anyhow::Result<SearchDocument> {
    let domain = doc.domain;
    let doc_id = doc.id.clone();
    let store = open_or_create_store(settings, domain)?;

    match store {
        SqliteStore::Hospital(store) => store.upsert_hospital_catalog_document(sqlite_document_from_search(doc))?,
        SqliteStore::Insurer(store) => store.upsert_insurer_hospital_document(sqlite_document_from_search(doc))?,
    }

    get_document(settings, domain, &doc_id)?.ok_or_else(|| anyhow!("document {doc_id} is missing after sqlite upsert"))
}

pub(crate) fn update_documents(
    settings: &SearchSettings,
    docs: Vec<SearchDocument>,
) -> anyhow::Result<Option<Vec<SearchDocument>>> {
    let Some(first) = docs.first() else {
        return Ok(Some(Vec::new()));
    };
    let domain = first.domain;
    if docs.iter().any(|doc| doc.domain != domain) {
        bail!("all documents in a batch update must belong to the same domain");
    }

    let store = open_existing_store(settings, domain)?;
    for doc in &docs {
        let exists = match &store {
            SqliteStore::Hospital(store) => store.get_hospital_catalog_document(&doc.id)?.is_some(),
            SqliteStore::Insurer(store) => store.get_insurer_hospital_document(&doc.id)?.is_some(),
        };
        if !exists {
            return Ok(None);
        }
    }

    let mut updated = Vec::with_capacity(docs.len());
    match store {
        SqliteStore::Hospital(store) => {
            for doc in docs {
                let doc_id = doc.id.clone();
                store.upsert_hospital_catalog_document(sqlite_document_from_search(doc))?;
                let refreshed = store
                    .get_hospital_catalog_document(&doc_id)?
                    .map(|doc| search_document_from_sqlite(domain, doc))
                    .ok_or_else(|| anyhow!("document {doc_id} is missing after sqlite batch update"))?;
                updated.push(refreshed);
            }
        }
        SqliteStore::Insurer(store) => {
            for doc in docs {
                let doc_id = doc.id.clone();
                store.upsert_insurer_hospital_document(sqlite_document_from_search(doc))?;
                let refreshed = store
                    .get_insurer_hospital_document(&doc_id)?
                    .map(|doc| search_document_from_sqlite(domain, doc))
                    .ok_or_else(|| anyhow!("document {doc_id} is missing after sqlite batch update"))?;
                updated.push(refreshed);
            }
        }
    }
    Ok(Some(updated))
}

pub(crate) fn rebuild_from_file(
    settings: &SearchSettings,
    domain: SearchDomain,
    input_path: &Path,
    format: Option<InputFormat>,
) -> anyhow::Result<RebuildResult> {
    let mut stream = DocumentStream::open(input_path, domain, format)?;
    let mut docs = Vec::new();
    let mut stats = ImportStats::default();
    while let Some(doc) = stream.next_document()? {
        stats.rows_read += 1;
        stats.rows_indexed += 1;
        docs.push(doc);
    }
    rebuild_from_documents_inner(settings, domain, docs, stats)
}

pub(crate) fn rebuild_from_documents(
    settings: &SearchSettings,
    domain: SearchDomain,
    docs: Vec<SearchDocument>,
) -> anyhow::Result<RebuildResult> {
    let mut stats = ImportStats::default();
    for doc in &docs {
        if doc.domain != domain {
            bail!(
                "document {} belongs to {}, expected {}",
                doc.id,
                doc.domain.as_str(),
                domain.as_str()
            );
        }
        stats.rows_read += 1;
        stats.rows_indexed += 1;
    }
    rebuild_from_documents_inner(settings, domain, docs, stats)
}

fn rebuild_from_documents_inner(
    settings: &SearchSettings,
    domain: SearchDomain,
    docs: Vec<SearchDocument>,
    stats: ImportStats,
) -> anyhow::Result<RebuildResult> {
    settings.ensure_dirs()?;
    let staging_dir = settings.next_staging_dir(domain);
    if staging_dir.exists() {
        fs::remove_dir_all(&staging_dir).context("failed to clean sqlite staging directory")?;
    }
    let staging_index_dir = staging_dir.join("sqlite");
    let sqlite_docs: Vec<SqliteDocument> = docs.into_iter().map(sqlite_document_from_search).collect();

    match domain {
        SearchDomain::Hospital => {
            let store = HospitalStore::create_in_dir(&staging_index_dir)?;
            store.rebuild_hospital_catalog_from_documents(&sqlite_docs)?;
        }
        SearchDomain::InsurerHospital => {
            let store = InsurerHospitalStore::create_in_dir(&staging_index_dir)?;
            store.rebuild_insurer_hospital_documents_from_documents(&sqlite_docs)?;
        }
    }

    let live_index_dir = settings.sqlite_index_dir(domain);
    replace_dir_atomically(&staging_index_dir, &live_index_dir)?;
    invalidate_cached_stores_for_sqlite_path(&sqlite_db_path(settings, domain));
    if staging_dir.exists() {
        fs::remove_dir_all(&staging_dir).context("failed to remove sqlite staging root")?;
    }

    Ok(RebuildResult {
        domain,
        index_dir: live_index_dir,
        stats,
    })
}

pub(super) fn open_existing_store(settings: &SearchSettings, domain: SearchDomain) -> anyhow::Result<SqliteStore> {
    let sqlite_path = sqlite_db_path(settings, domain);
    if !sqlite_path.exists() {
        bail!("sqlite index is not loaded for domain {}", domain.as_str());
    }

    let key = (domain, sqlite_path);
    let cache = sqlite_store_cache();
    {
        let guard = cache.lock().expect("sqlite store cache lock poisoned");
        if let Some(store) = guard.get(&key) {
            return Ok(store.clone());
        }
    }

    let index_dir = settings.sqlite_index_dir(domain);
    let store = match domain {
        SearchDomain::Hospital => SqliteStore::Hospital(Arc::new(HospitalStore::open_in_dir(&index_dir)?)),
        SearchDomain::InsurerHospital => SqliteStore::Insurer(Arc::new(InsurerHospitalStore::open_in_dir(&index_dir)?)),
    };

    let mut guard = cache.lock().expect("sqlite store cache lock poisoned");
    Ok(guard.entry(key).or_insert_with(|| store.clone()).clone())
}

pub(crate) fn open_existing_insurer_store(settings: &SearchSettings) -> anyhow::Result<Arc<InsurerHospitalStore>> {
    match open_existing_store(settings, SearchDomain::InsurerHospital)? {
        SqliteStore::Insurer(store) => Ok(store),
        SqliteStore::Hospital(_) => bail!("unexpected hospital store for insurer-hospital domain"),
    }
}

fn open_or_create_store(settings: &SearchSettings, domain: SearchDomain) -> anyhow::Result<SqliteStore> {
    let sqlite_path = sqlite_db_path(settings, domain);
    if sqlite_path.exists() {
        return open_existing_store(settings, domain);
    }

    let key = (domain, sqlite_path);
    let cache = sqlite_store_cache();
    {
        let guard = cache.lock().expect("sqlite store cache lock poisoned");
        if let Some(store) = guard.get(&key) {
            return Ok(store.clone());
        }
    }

    let index_dir = settings.sqlite_index_dir(domain);
    let store = match domain {
        SearchDomain::Hospital => SqliteStore::Hospital(Arc::new(HospitalStore::create_in_dir(&index_dir)?)),
        SearchDomain::InsurerHospital => {
            SqliteStore::Insurer(Arc::new(InsurerHospitalStore::create_in_dir(&index_dir)?))
        }
    };

    let mut guard = cache.lock().expect("sqlite store cache lock poisoned");
    Ok(guard.entry(key).or_insert_with(|| store.clone()).clone())
}

pub(crate) fn open_or_create_insurer_store(settings: &SearchSettings) -> anyhow::Result<Arc<InsurerHospitalStore>> {
    match open_or_create_store(settings, SearchDomain::InsurerHospital)? {
        SqliteStore::Insurer(store) => Ok(store),
        SqliteStore::Hospital(_) => bail!("unexpected hospital store for insurer-hospital domain"),
    }
}

fn sqlite_db_path(settings: &SearchSettings, domain: SearchDomain) -> PathBuf {
    settings.sqlite_index_dir(domain).join("index.sqlite3")
}

fn sqlite_store_cache() -> &'static Mutex<SqliteStoreCache> {
    static CACHE: OnceLock<Mutex<SqliteStoreCache>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn invalidate_cached_stores_for_sqlite_path(sqlite_path: &Path) {
    let cache = sqlite_store_cache();
    let mut guard = cache.lock().expect("sqlite store cache lock poisoned");
    guard.retain(|(_, path), _| path != sqlite_path);
}

#[cfg(test)]
mod tests {
    use tempfile::tempdir;

    use super::*;
    use crate::search::{bm25::SearchService, settings::SearchSettings};

    #[test]
    fn test_open_existing_store_reuses_cached_store_instances() {
        let temp = tempdir().unwrap();
        let settings = SearchSettings::new(temp.path().to_path_buf());
        let service = SearchService::new(settings.clone());
        service.load_existing().unwrap();

        let hospital_doc = SearchDocument {
            id: "h1".to_string(),
            domain: SearchDomain::Hospital,
            canonical_name: "测试医院".to_string(),
            aliases: vec!["测试医院".to_string()],
            payload: serde_json::json!({}),
        };
        let insurer_doc = SearchDocument {
            id: "zj\tA001".to_string(),
            domain: SearchDomain::InsurerHospital,
            canonical_name: "测试保司医院".to_string(),
            aliases: Vec::new(),
            payload: serde_json::json!({"insurer_id":"zj"}),
        };

        service.upsert_document(hospital_doc).unwrap();
        service.upsert_document(insurer_doc).unwrap();

        let first_hospital = open_existing_store(&settings, SearchDomain::Hospital).unwrap();
        let second_hospital = open_existing_store(&settings, SearchDomain::Hospital).unwrap();
        let first_insurer = open_existing_store(&settings, SearchDomain::InsurerHospital).unwrap();
        let second_insurer = open_existing_store(&settings, SearchDomain::InsurerHospital).unwrap();

        match (first_hospital, second_hospital) {
            (SqliteStore::Hospital(left), SqliteStore::Hospital(right)) => assert!(Arc::ptr_eq(&left, &right)),
            _ => panic!("unexpected hospital store variants"),
        }

        match (first_insurer, second_insurer) {
            (SqliteStore::Insurer(left), SqliteStore::Insurer(right)) => assert!(Arc::ptr_eq(&left, &right)),
            _ => panic!("unexpected insurer store variants"),
        }
    }

    #[test]
    fn test_invalidate_cached_stores_for_sqlite_path_drops_existing_entries() {
        let temp = tempdir().unwrap();
        let settings = SearchSettings::new(temp.path().to_path_buf());
        let service = SearchService::new(settings.clone());
        service.load_existing().unwrap();

        service
            .upsert_document(SearchDocument {
                id: "h1".to_string(),
                domain: SearchDomain::Hospital,
                canonical_name: "测试医院".to_string(),
                aliases: vec!["测试医院".to_string()],
                payload: serde_json::json!({}),
            })
            .unwrap();

        let sqlite_path = sqlite_db_path(&settings, SearchDomain::Hospital);
        let first = open_existing_store(&settings, SearchDomain::Hospital).unwrap();
        invalidate_cached_stores_for_sqlite_path(&sqlite_path);
        let second = open_existing_store(&settings, SearchDomain::Hospital).unwrap();

        match (first, second) {
            (SqliteStore::Hospital(left), SqliteStore::Hospital(right)) => assert!(!Arc::ptr_eq(&left, &right)),
            _ => panic!("unexpected hospital store variants"),
        }
    }
}
