use std::collections::HashMap;

use anyhow::{anyhow, bail};

use crate::search::{
    bm25::SearchService, document_import::SearchDocument, domain::SearchDomain, settings::SearchSettings,
};

use super::{
    ids::{is_no_hospital_code, map_doc_id, now_iso, text_value},
    import::{build_document, record_from_document, source_from_document},
    model::{CreateMissingHospitalRequest, InsurerHospitalMapLookup, ManualConfirmRequest},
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
