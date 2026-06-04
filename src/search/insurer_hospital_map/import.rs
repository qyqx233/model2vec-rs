use std::{
    collections::HashMap,
    fs::File,
    io::{BufRead, BufReader, Lines},
    path::Path,
};

use anyhow::{anyhow, bail, Context};
use serde::Deserialize;
use serde_json::{json, Value};

use crate::search::{
    bm25::SearchService,
    document_import::{InputFormat, SearchDocument},
    domain::SearchDomain,
    settings::SearchSettings,
};

use super::{
    ids::{map_doc_id, now_iso, payload_text, split_doc_id, text_value},
    model::{
        InsurerHospitalMapImportRequest, InsurerHospitalMapImportResponse, InsurerHospitalMapRecord, SourceRecord,
    },
    NO_HOSPITAL_CODE, NO_HOSPITAL_NAME,
};

enum SourceRows {
    Csv(csv::DeserializeRecordsIntoIter<File, SourceCsvRow>),
    Jsonl(Lines<BufReader<File>>),
}

#[derive(Debug, Deserialize)]
struct SourceCsvRow {
    #[serde(flatten)]
    fields: HashMap<String, String>,
}

pub(crate) struct InsurerHospitalSourceStream {
    rows: SourceRows,
}

impl InsurerHospitalSourceStream {
    fn open(path: &Path, format: Option<InputFormat>) -> anyhow::Result<Self> {
        let format = format.unwrap_or(InputFormat::detect(path)?);
        let file = File::open(path).with_context(|| format!("failed to open {}", path.display()))?;
        let rows = match format {
            InputFormat::Csv => {
                let reader = csv::ReaderBuilder::new().flexible(true).from_reader(file);
                SourceRows::Csv(reader.into_deserialize())
            }
            InputFormat::Jsonl => SourceRows::Jsonl(BufReader::new(file).lines()),
        };
        Ok(Self { rows })
    }

    fn next_row(&mut self) -> anyhow::Result<Option<HashMap<String, String>>> {
        match &mut self.rows {
            SourceRows::Csv(rows) => match rows.next() {
                Some(row) => {
                    let row: SourceCsvRow = row.context("failed to parse source csv row")?;
                    Ok(Some(row.fields))
                }
                None => Ok(None),
            },
            SourceRows::Jsonl(lines) => loop {
                match lines.next() {
                    Some(line) => {
                        let line = line.context("failed to read source jsonl line")?;
                        if line.trim().is_empty() {
                            continue;
                        }
                        let value: Value = serde_json::from_str(&line).context("failed to parse source jsonl row")?;
                        let Some(obj) = value.as_object() else {
                            bail!("source jsonl row must be an object");
                        };
                        let mapped = obj
                            .iter()
                            .map(|(k, v)| {
                                let s = match v {
                                    Value::Null => String::new(),
                                    Value::String(s) => s.clone(),
                                    _ => v.to_string(),
                                };
                                (k.clone(), s)
                            })
                            .collect();
                        return Ok(Some(mapped));
                    }
                    None => return Ok(None),
                }
            },
        }
    }
}

fn get_required_field(row: &HashMap<String, String>, key: &str) -> anyhow::Result<String> {
    let value = row.get(key).map_or(String::new(), |v| text_value(v));
    if value.is_empty() {
        bail!("required source field is empty: {key}");
    }
    Ok(value)
}

fn get_optional_field(row: &HashMap<String, String>, key: &str) -> String {
    row.get(key).map_or(String::new(), |v| text_value(v))
}

pub(crate) fn build_source_record(
    row: HashMap<String, String>,
    req: &InsurerHospitalMapImportRequest,
) -> anyhow::Result<SourceRecord> {
    Ok(SourceRecord {
        insurer_id: get_required_field(&row, &req.insurer_id_key)?,
        insurer_hospital_code: get_required_field(&row, &req.code_key)?,
        insurer_hospital_name: get_required_field(&row, &req.name_key)?,
        province: get_optional_field(&row, &req.province_key),
        city: get_optional_field(&row, &req.city_key),
        district: get_optional_field(&row, &req.district_key),
        level: get_optional_field(&row, &req.level_key),
        ownership: get_optional_field(&row, &req.ownership_key),
    })
}

pub(crate) fn source_from_document(doc: &SearchDocument) -> anyhow::Result<SourceRecord> {
    let insurer_id = payload_text(&doc.payload, &["insurer_id"]).or_else(|| split_doc_id(&doc.id).map(|(id, _)| id));
    let insurer_hospital_code = split_doc_id(&doc.id).map(|(_, code)| code);
    let insurer_hospital_name = doc.canonical_name.clone();

    Ok(SourceRecord {
        insurer_id: insurer_id.ok_or_else(|| anyhow!("missing insurer_id for {}", doc.id))?,
        insurer_hospital_code: insurer_hospital_code
            .ok_or_else(|| anyhow!("missing insurer_hospital_code for {}", doc.id))?,
        insurer_hospital_name,
        province: payload_text(&doc.payload, &["pv", "province"]).unwrap_or_default(),
        city: payload_text(&doc.payload, &["ct", "city"]).unwrap_or_default(),
        district: payload_text(&doc.payload, &["dt", "district"]).unwrap_or_default(),
        level: payload_text(&doc.payload, &["lv", "level"]).unwrap_or_default(),
        ownership: payload_text(&doc.payload, &["ow", "ownership"]).unwrap_or_default(),
    })
}

pub(crate) fn record_from_document(doc: &SearchDocument) -> anyhow::Result<InsurerHospitalMapRecord> {
    let source = source_from_document(doc)?;
    Ok(InsurerHospitalMapRecord {
        insurer_id: source.insurer_id,
        insurer_hospital_code: source.insurer_hospital_code,
        insurer_hospital_name: source.insurer_hospital_name,
        standard_hospital_id: super::standard_hospital_id_from_doc(doc),
        standard_hospital_name: super::standard_hospital_name_from_doc(doc),
        updated_at: payload_text(&doc.payload, &["updated_at"]).unwrap_or_default(),
        payload: doc.payload.clone(),
    })
}

pub(crate) fn build_payload(source: &SourceRecord, hospital_doc: Option<&SearchDocument>, updated_at: &str) -> Value {
    let _ = hospital_doc;
    json!({
        "insurer_id": source.insurer_id,
        "pv": source.province,
        "ct": source.city,
        "dt": source.district,
        "lv": source.level,
        "ow": source.ownership,
        "updated_at": updated_at,
    })
}

fn build_aliases(hospital_doc: Option<&SearchDocument>) -> Vec<String> {
    let Some(hospital_doc) = hospital_doc else {
        return Vec::new();
    };
    let alias = text_value(&hospital_doc.canonical_name);
    let marker = format!("{}{}", super::STANDARD_HOSPITAL_ID_ALIAS_PREFIX, hospital_doc.id);
    if alias.is_empty() {
        vec![marker]
    } else {
        vec![alias, marker]
    }
}

pub(crate) fn no_hospital_source_record(insurer_id: &str) -> SourceRecord {
    SourceRecord {
        insurer_id: insurer_id.to_string(),
        insurer_hospital_code: NO_HOSPITAL_CODE.to_string(),
        insurer_hospital_name: NO_HOSPITAL_NAME.to_string(),
        province: String::new(),
        city: String::new(),
        district: String::new(),
        level: String::new(),
        ownership: String::new(),
    }
}

pub(crate) fn build_no_hospital_document(insurer_id: &str, updated_at: &str) -> SearchDocument {
    let source = no_hospital_source_record(insurer_id);
    build_document(&source, None, updated_at)
}

pub(crate) fn build_document(
    source: &SourceRecord,
    hospital_doc: Option<&SearchDocument>,
    updated_at: &str,
) -> SearchDocument {
    SearchDocument {
        id: map_doc_id(&source.insurer_id, &source.insurer_hospital_code),
        domain: SearchDomain::InsurerHospital,
        canonical_name: source.insurer_hospital_name.clone(),
        aliases: build_aliases(hospital_doc),
        payload: build_payload(source, hospital_doc, updated_at),
    }
}

pub(crate) fn build_document_with_existing_mapping(
    source: &SourceRecord,
    existing_doc: &SearchDocument,
    updated_at: &str,
) -> SearchDocument {
    let aliases = existing_doc.aliases.clone();

    let payload = json!({
        "insurer_id": source.insurer_id,
        "pv": source.province,
        "ct": source.city,
        "dt": source.district,
        "lv": source.level,
        "ow": source.ownership,
        "updated_at": updated_at,
    });

    SearchDocument {
        id: map_doc_id(&source.insurer_id, &source.insurer_hospital_code),
        domain: SearchDomain::InsurerHospital,
        canonical_name: source.insurer_hospital_name.clone(),
        aliases,
        payload,
    }
}

pub fn import_from_file(
    _settings: &SearchSettings,
    search_service: &SearchService,
    req: InsurerHospitalMapImportRequest,
) -> anyhow::Result<InsurerHospitalMapImportResponse> {
    if req.auto_match {
        if !search_service.is_loaded(SearchDomain::Hospital) {
            bail!("hospital index is not loaded");
        }
        if !search_service.is_store_loaded(SearchDomain::Hospital) {
            bail!("hospital document store is not loaded");
        }
    }
    if req.input_path.trim().is_empty() {
        bail!("input_path is empty");
    }

    let input_path = Path::new(req.input_path.trim());
    let format = req
        .format
        .as_deref()
        .map(str::parse::<InputFormat>)
        .transpose()
        .context("invalid import format")?;
    let mut stream = InsurerHospitalSourceStream::open(input_path, format)?;
    let existing = super::store::existing_records(search_service)?;
    let updated_at = now_iso();

    let mut docs_by_id: HashMap<String, SearchDocument> = existing;
    let mut rows_read = 0_u64;
    let confirmed = 0_u64;
    let unresolved = 0_u64;
    let mut preserved_manual = 0_u64;

    while let Some(row) = stream.next_row()? {
        rows_read += 1;
        let source = build_source_record(row, &req)?;
        let doc_id = map_doc_id(&source.insurer_id, &source.insurer_hospital_code);
        let existing_doc = docs_by_id.get(&doc_id).cloned();

        let doc = if req.preserve_manual
            && existing_doc
                .as_ref()
                .map(|doc| !doc.aliases.is_empty())
                .unwrap_or(false)
        {
            preserved_manual += 1;
            build_document_with_existing_mapping(&source, existing_doc.as_ref().expect("checked above"), &updated_at)
        } else {
            build_document(&source, None, &updated_at)
        };
        docs_by_id.insert(doc_id, doc);
    }

    let docs: Vec<SearchDocument> = docs_by_id.into_values().collect();
    search_service.rebuild_from_documents(SearchDomain::InsurerHospital, docs)?;

    Ok(InsurerHospitalMapImportResponse {
        rows_read,
        confirmed,
        unresolved,
        preserved_manual,
    })
}
