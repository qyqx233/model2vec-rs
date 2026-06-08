use std::collections::HashMap;

use anyhow::anyhow;

use crate::search::{
    bm25::{AgentSearchHit, AgentSearchResult, SearchHit, SearchQuery, SearchResult},
    domain::SearchDomain,
    settings::SearchSettings,
};

use super::{
    convert::search_document_from_sqlite,
    storage::{open_existing_store, SqliteStore},
};

pub(crate) fn search(
    settings: &SearchSettings,
    domain: SearchDomain,
    query: SearchQuery,
) -> anyhow::Result<SearchResult> {
    let store = open_existing_store(settings, domain)?;
    match store {
        SqliteStore::Hospital(store) => {
            let result = medical_search_sqlite::search_hospital_catalog(&store, &query.raw_query, query.limit)?;
            Ok(SearchResult {
                domain: result.domain,
                query: result.query,
                normalized_query: result.normalized_query,
                hits: result
                    .hits
                    .into_iter()
                    .map(|hit| SearchHit {
                        id: hit.id,
                        canonical_name: hit.canonical_name,
                        score: hit.score,
                        payload: hit.payload,
                    })
                    .collect(),
            })
        }
        SqliteStore::Insurer(store) => {
            let result = store.search_insurer_hospital_documents_bm25(&query.raw_query, query.limit)?;
            Ok(SearchResult {
                domain: result.domain,
                query: result.query,
                normalized_query: result.normalized_query,
                hits: result
                    .hits
                    .into_iter()
                    .map(|hit| SearchHit {
                        id: hit.id,
                        canonical_name: hit.canonical_name,
                        score: hit.score,
                        payload: hit.payload,
                    })
                    .collect(),
            })
        }
    }
}

pub(crate) fn search_for_agent(
    settings: &SearchSettings,
    domain: SearchDomain,
    query: SearchQuery,
) -> anyhow::Result<AgentSearchResult> {
    #[cfg(debug_assertions)]
    let open_t0 = std::time::Instant::now();
    let store = open_existing_store(settings, domain)?;
    #[cfg(debug_assertions)]
    eprintln!(
        "[sqlite_search_for_agent] domain={} query={:?} open_store_elapsed={:.3}s",
        domain.as_str(),
        query.raw_query,
        open_t0.elapsed().as_secs_f64()
    );
    match store {
        SqliteStore::Hospital(store) => {
            #[cfg(debug_assertions)]
            let bm25_t0 = std::time::Instant::now();
            let result = medical_search_sqlite::search_hospital_catalog(&store, &query.raw_query, query.limit)?;
            #[cfg(debug_assertions)]
            eprintln!(
                "[sqlite_search_for_agent] domain={} query={:?} bm25_elapsed={:.3}s raw_hits={}",
                domain.as_str(),
                query.raw_query,
                bm25_t0.elapsed().as_secs_f64(),
                result.hits.len()
            );
            let ids: Vec<String> = result.hits.iter().map(|hit| hit.id.clone()).collect();
            #[cfg(debug_assertions)]
            let docs_t0 = std::time::Instant::now();
            let docs = store.get_hospital_catalog_documents_by_ids(&ids)?;
            #[cfg(debug_assertions)]
            eprintln!(
                "[sqlite_search_for_agent] domain={} query={:?} get_docs_elapsed={:.3}s ids={}",
                domain.as_str(),
                query.raw_query,
                docs_t0.elapsed().as_secs_f64(),
                ids.len()
            );
            let docs_by_id = docs
                .into_iter()
                .map(|doc| (doc.id.clone(), search_document_from_sqlite(domain, doc)))
                .collect::<HashMap<_, _>>();

            let mut hits = Vec::with_capacity(result.hits.len());
            for hit in result.hits {
                let document = docs_by_id
                    .get(&hit.id)
                    .cloned()
                    .ok_or_else(|| anyhow!("document {} is missing from sqlite hospital index", hit.id))?;
                hits.push(AgentSearchHit {
                    score: hit.score,
                    document,
                });
            }

            Ok(AgentSearchResult {
                domain: result.domain,
                query: result.query,
                normalized_query: result.normalized_query,
                hits,
            })
        }
        SqliteStore::Insurer(store) => {
            #[cfg(debug_assertions)]
            let bm25_t0 = std::time::Instant::now();
            let result = store.search_insurer_hospital_documents_bm25(&query.raw_query, query.limit)?;
            #[cfg(debug_assertions)]
            eprintln!(
                "[sqlite_search_for_agent] domain={} query={:?} bm25_elapsed={:.3}s raw_hits={}",
                domain.as_str(),
                query.raw_query,
                bm25_t0.elapsed().as_secs_f64(),
                result.hits.len()
            );
            let ids: Vec<String> = result.hits.iter().map(|hit| hit.id.clone()).collect();
            #[cfg(debug_assertions)]
            let docs_t0 = std::time::Instant::now();
            let docs = store.get_insurer_hospital_documents_by_ids(&ids)?;
            #[cfg(debug_assertions)]
            eprintln!(
                "[sqlite_search_for_agent] domain={} query={:?} get_docs_elapsed={:.3}s ids={}",
                domain.as_str(),
                query.raw_query,
                docs_t0.elapsed().as_secs_f64(),
                ids.len()
            );
            let docs_by_id = docs
                .into_iter()
                .map(|doc| (doc.id.clone(), search_document_from_sqlite(domain, doc)))
                .collect::<HashMap<_, _>>();

            let mut hits = Vec::with_capacity(result.hits.len());
            for hit in result.hits {
                let document = docs_by_id
                    .get(&hit.id)
                    .cloned()
                    .ok_or_else(|| anyhow!("document {} is missing from sqlite insurer hospital index", hit.id))?;
                hits.push(AgentSearchHit {
                    score: hit.score,
                    document,
                });
            }

            Ok(AgentSearchResult {
                domain: result.domain,
                query: result.query,
                normalized_query: result.normalized_query,
                hits,
            })
        }
    }
}
