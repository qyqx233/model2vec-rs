use std::collections::HashMap;

use anyhow::{anyhow, bail};
use medical_search_sqlite::SqliteInsurerHospitalAnswer;

use crate::search::{
    bm25::SearchService,
    document_import::SearchDocument,
    domain::SearchDomain,
    hospital_resolver::{normalize_hospital, HospitalNormalizeRequest},
    settings::SearchSettings,
    sqlite_backend::{open_existing_insurer_store, open_or_create_insurer_store},
};

use super::{
    ids::{is_no_hospital_code, map_doc_id, now_iso, text_value},
    import::{build_document, record_from_document, source_from_document},
    model::{
        CreateMissingHospitalRequest, InsurerHospitalAnswerUpsertResponse, InsurerHospitalMapLookup,
        ManualConfirmRequest, StandardHospitalMatchRecord, UpsertInsurerHospitalAnswerRequest,
    },
    NO_HOSPITAL_CODE,
};

const OTHER_HOSPITAL_NAMES: [&str; 2] = ["其他医院", "其它医院"];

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

pub fn create_missing_hospital(
    _settings: &SearchSettings,
    search_service: &SearchService,
    req: CreateMissingHospitalRequest,
) -> anyhow::Result<InsurerHospitalMapLookup> {
    let insurer_id = text_value(&req.insurer_id);
    if insurer_id.is_empty() {
        bail!("insurer_id is empty");
    }

    let insurer_hospital_code = text_value(&req.insurer_hospital_code);
    if insurer_hospital_code.is_empty() {
        bail!("insurer_hospital_code is empty");
    }
    if insurer_hospital_code != NO_HOSPITAL_CODE {
        bail!("insurer_hospital_code must be {NO_HOSPITAL_CODE}");
    }

    let insurer_hospital_name = text_value(&req.insurer_hospital_name);
    if insurer_hospital_name.is_empty() {
        bail!("insurer_hospital_name is empty");
    }

    let standard_doc = match req.standard_hospital_id.as_deref().map(text_value) {
        Some(standard_hospital_id) if !standard_hospital_id.is_empty() => {
            Some(hospital_doc(search_service, &standard_hospital_id)?)
        }
        _ => None,
    };

    let source = super::model::SourceRecord {
        insurer_id,
        insurer_hospital_code,
        insurer_hospital_name,
        province: req.province.as_deref().map(text_value).unwrap_or_default(),
        city: req.city.as_deref().map(text_value).unwrap_or_default(),
        district: req.district.as_deref().map(text_value).unwrap_or_default(),
        level: req.lv.as_deref().map(text_value).unwrap_or_default(),
        ownership: req.ow.as_deref().map(text_value).unwrap_or_default(),
    };
    let doc = build_document(&source, standard_doc.as_ref(), &now_iso());
    let created = search_service.upsert_document(doc)?;

    Ok(InsurerHospitalMapLookup {
        map: record_from_document(&created)?,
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

pub fn upsert_insurer_hospital_answer(
    settings: &SearchSettings,
    search_service: &SearchService,
    req: UpsertInsurerHospitalAnswerRequest,
) -> anyhow::Result<InsurerHospitalAnswerUpsertResponse> {
    let insurer_id = text_value(&req.insurer_id);
    if insurer_id.is_empty() {
        bail!("insurer_id is empty");
    }

    let query_hospital_name = text_value(&req.query_hospital_name);
    if query_hospital_name.is_empty() {
        bail!("query_hospital_name is empty");
    }

    let insurer_hospital_name = text_value(&req.insurer_hospital_name);
    if insurer_hospital_name.is_empty() {
        bail!("insurer_hospital_name is empty");
    }
    let source = match req.source.as_deref().map(text_value) {
        Some(source) if !source.is_empty() => source,
        _ => "admin_api".to_string(),
    };

    let store = if is_no_hospital_placeholder(&insurer_hospital_name) {
        open_or_create_insurer_store(settings)?
    } else {
        open_existing_insurer_store(settings)?
    };
    if is_no_hospital_placeholder(&insurer_hospital_name) {
        let answer = SqliteInsurerHospitalAnswer {
            insurer_id: insurer_id.clone(),
            query_name: query_hospital_name.clone(),
            matched_insurer_hospital_id: format!("{insurer_id}\t{NO_HOSPITAL_CODE}\t{query_hospital_name}"),
            matched_insurer_hospital_code: NO_HOSPITAL_CODE.to_string(),
            matched_insurer_hospital_name: query_hospital_name.clone(),
            standard_hospital_id: None,
            standard_hospital_name: None,
            answer_type: "missing_hospital".to_string(),
            source: source.clone(),
            confidence: 100,
        };

        store.upsert_insurer_hospital_answer(answer)?;
        let stored = store
            .get_insurer_hospital_answer(&insurer_id, &query_hospital_name)?
            .ok_or_else(|| anyhow!("insurer hospital answer is missing after upsert"))?;

        return Ok(InsurerHospitalAnswerUpsertResponse {
            answer: stored,
            standard_hospital_match: None,
        });
    }

    let matches = store.find_insurer_hospital_documents_by_name(&insurer_id, &insurer_hospital_name)?;
    let matched_doc = match matches.len() {
        0 => bail!("insurer_hospital_name was not found by normalized exact name"),
        1 => matches
            .into_iter()
            .next()
            .expect("single insurer hospital match must exist"),
        count => bail!("insurer_hospital_name matched {count} insurer hospital rows by normalized exact name"),
    };

    let standard_match = standard_hospital_match(search_service, &query_hospital_name)?;
    let answer = SqliteInsurerHospitalAnswer {
        insurer_id: insurer_id.clone(),
        query_name: query_hospital_name.clone(),
        matched_insurer_hospital_id: matched_doc.id.clone(),
        matched_insurer_hospital_code: text_value(
            &super::payload_text(&matched_doc.payload, &["insurer_hospital_code"]).unwrap_or_default(),
        ),
        matched_insurer_hospital_name: matched_doc.canonical_name.clone(),
        standard_hospital_id: standard_match.as_ref().map(|candidate| candidate.id.clone()),
        standard_hospital_name: standard_match.as_ref().map(|candidate| candidate.name.clone()),
        answer_type: "manual".to_string(),
        source,
        confidence: 100,
    };

    store.upsert_insurer_hospital_answer(answer)?;
    let stored = store
        .get_insurer_hospital_answer(&insurer_id, &query_hospital_name)?
        .ok_or_else(|| anyhow!("insurer hospital answer is missing after upsert"))?;

    Ok(InsurerHospitalAnswerUpsertResponse {
        answer: stored,
        standard_hospital_match: standard_match.map(|candidate| StandardHospitalMatchRecord {
            id: candidate.id,
            name: candidate.name,
            score: candidate.score,
            reasons: candidate.reasons,
        }),
    })
}

fn is_no_hospital_placeholder(value: &str) -> bool {
    OTHER_HOSPITAL_NAMES.contains(&value.trim())
}

fn standard_hospital_match(
    search_service: &SearchService,
    query_hospital_name: &str,
) -> anyhow::Result<Option<crate::search::hospital_resolver::HospitalCandidate>> {
    let response = normalize_hospital(
        search_service,
        HospitalNormalizeRequest {
            name: query_hospital_name.to_string(),
            province: None,
            city: None,
            district: None,
            limit: Some(1),
        },
    )?;
    let Some(candidate) = response.candidates.into_iter().next() else {
        return Ok(None);
    };

    let is_clear_match = candidate.score >= 90
        || candidate.confidence >= 0.9
        || candidate
            .reasons
            .iter()
            .any(|reason| matches!(reason.as_str(), "variant_exact" | "name_exact" | "alias_exact"));

    Ok(is_clear_match.then_some(candidate))
}
