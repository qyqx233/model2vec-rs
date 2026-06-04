use std::collections::{HashMap, HashSet};

use anyhow::{anyhow, bail};

use crate::search::{
    bm25::SearchService, document_import::SearchDocument, domain::SearchDomain, settings::SearchSettings,
};

use super::{
    ids::{is_no_hospital_code, map_doc_id, now_iso, text_value},
    import::{build_document, build_no_hospital_document, record_from_document, source_from_document},
    model::{
        InsurerHospitalMapLookup, ManualConfirmRequest, UpsertNoHospitalBatchRequest, UpsertNoHospitalBatchResponse,
        UpsertNoHospitalRequest,
    },
    NO_HOSPITAL_CODE,
};

pub(crate) fn existing_records(search_service: &SearchService) -> anyhow::Result<HashMap<String, SearchDocument>> {
    if !search_service.is_store_loaded(SearchDomain::InsurerHospital) {
        return Ok(HashMap::new());
    }

    let docs = search_service.all_documents(SearchDomain::InsurerHospital)?;
    Ok(docs.into_iter().map(|doc| (doc.id.clone(), doc)).collect())
}

pub(crate) fn hospital_doc(
    search_service: &SearchService,
    standard_hospital_id: &str,
) -> anyhow::Result<SearchDocument> {
    search_service
        .get_document(SearchDomain::Hospital, standard_hospital_id)?
        .ok_or_else(|| anyhow!("standard hospital {standard_hospital_id} was not found"))
}

pub fn lookup(
    _settings: &SearchSettings,
    search_service: &SearchService,
    insurer_id: &str,
    code: &str,
) -> anyhow::Result<Option<InsurerHospitalMapLookup>> {
    if !search_service.is_store_loaded(SearchDomain::InsurerHospital) {
        return Ok(None);
    }

    let doc_id = map_doc_id(insurer_id, code);
    let Some(doc) = search_service.get_document(SearchDomain::InsurerHospital, &doc_id)? else {
        return Ok(None);
    };
    Ok(Some(InsurerHospitalMapLookup {
        map: record_from_document(&doc)?,
    }))
}

fn normalized_no_hospital_ids<I>(insurer_ids: I) -> anyhow::Result<Vec<String>>
where
    I: IntoIterator,
    I::Item: AsRef<str>,
{
    let mut seen = HashSet::new();
    let mut normalized = Vec::new();
    for insurer_id in insurer_ids {
        let insurer_id = text_value(insurer_id);
        if insurer_id.is_empty() {
            bail!("insurer_id is empty");
        }
        if seen.insert(insurer_id.clone()) {
            normalized.push(insurer_id);
        }
    }
    if normalized.is_empty() {
        bail!("insurer_ids is empty");
    }
    Ok(normalized)
}

fn upsert_no_hospital_documents(
    search_service: &SearchService,
    insurer_ids: Vec<String>,
) -> anyhow::Result<Vec<SearchDocument>> {
    let mut docs_by_id = existing_records(search_service)?;
    let updated_at = now_iso();
    let mut doc_ids = Vec::with_capacity(insurer_ids.len());

    for insurer_id in insurer_ids {
        let doc_id = map_doc_id(&insurer_id, NO_HOSPITAL_CODE);
        let doc = build_no_hospital_document(&insurer_id, &updated_at);
        docs_by_id.insert(doc_id.clone(), doc);
        doc_ids.push(doc_id);
    }

    let docs: Vec<SearchDocument> = docs_by_id.into_values().collect();
    search_service.rebuild_from_documents(SearchDomain::InsurerHospital, docs)?;

    let mut updated = Vec::with_capacity(doc_ids.len());
    for doc_id in doc_ids {
        let doc = search_service
            .get_document(SearchDomain::InsurerHospital, &doc_id)?
            .ok_or_else(|| anyhow!("insurer hospital map not found for {doc_id} after rebuild"))?;
        updated.push(doc);
    }

    Ok(updated)
}

pub fn upsert_no_hospital(
    _settings: &SearchSettings,
    search_service: &SearchService,
    req: UpsertNoHospitalRequest,
) -> anyhow::Result<InsurerHospitalMapLookup> {
    let insurer_ids = normalized_no_hospital_ids([req.insurer_id])?;
    let mut updated = upsert_no_hospital_documents(search_service, insurer_ids)?;
    let doc = updated
        .pop()
        .ok_or_else(|| anyhow!("missing rebuilt {NO_HOSPITAL_CODE} document"))?;
    Ok(InsurerHospitalMapLookup {
        map: record_from_document(&doc)?,
    })
}

pub fn upsert_no_hospital_batch(
    _settings: &SearchSettings,
    search_service: &SearchService,
    req: UpsertNoHospitalBatchRequest,
) -> anyhow::Result<UpsertNoHospitalBatchResponse> {
    let insurer_ids = normalized_no_hospital_ids(req.insurer_ids)?;
    let updated = upsert_no_hospital_documents(search_service, insurer_ids.clone())?;
    Ok(UpsertNoHospitalBatchResponse {
        updated: updated.len(),
        insurer_ids,
    })
}

pub fn manual_confirm(
    _settings: &SearchSettings,
    search_service: &SearchService,
    insurer_id: &str,
    code: &str,
    req: ManualConfirmRequest,
) -> anyhow::Result<InsurerHospitalMapLookup> {
    if is_no_hospital_code(code) {
        bail!("{NO_HOSPITAL_CODE} cannot be manually confirmed");
    }
    if req.standard_hospital_id.trim().is_empty() {
        bail!("standard_hospital_id is empty");
    }
    let standard_doc = hospital_doc(search_service, req.standard_hospital_id.trim())?;

    let doc_id = map_doc_id(insurer_id, code);
    let Some(existing) = search_service.get_document(SearchDomain::InsurerHospital, &doc_id)? else {
        return Err(anyhow!("insurer hospital map not found for {insurer_id}/{code}"));
    };
    let source = source_from_document(&existing)?;
    let updated_doc = build_document(&source, Some(&standard_doc), &now_iso());
    let updated = search_service
        .update_document(updated_doc)?
        .ok_or_else(|| anyhow!("insurer hospital map not found for {insurer_id}/{code}"))?;

    Ok(InsurerHospitalMapLookup {
        map: record_from_document(&updated)?,
    })
}
