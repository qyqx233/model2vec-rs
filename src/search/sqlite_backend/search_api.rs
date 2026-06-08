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
    let store = open_existing_store(settings, domain)?;
    match store {
        SqliteStore::Hospital(store) => {
            let result = medical_search_sqlite::search_hospital_catalog(&store, &query.raw_query, query.limit)?;
            let ids: Vec<String> = result.hits.iter().map(|hit| hit.id.clone()).collect();
            let docs = store.get_hospital_catalog_documents_by_ids(&ids)?;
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
            let result = store.search_insurer_hospital_documents_bm25(&query.raw_query, query.limit)?;
            let ids: Vec<String> = result.hits.iter().map(|hit| hit.id.clone()).collect();
            let docs = store.get_insurer_hospital_documents_by_ids(&ids)?;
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
