use std::{
    collections::{HashMap, HashSet},
    fs::File,
    io::{BufRead, BufReader, Lines},
    path::Path,
    time::{SystemTime, UNIX_EPOCH},
};

use anyhow::{anyhow, bail, Context};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::search::{
    bm25::{SearchQuery, SearchService},
    document_import::{InputFormat, SearchDocument},
    domain::SearchDomain,
    hospital_normalize::{match_score, normalized_tokens},
    hospital_resolver::{normalize_hospital, HospitalCandidate, HospitalNormalizeRequest, HospitalNormalizeResponse},
    query_normalize::normalize_query,
    settings::SearchSettings,
};

pub const NO_HOSPITAL_CODE: &str = "NO_HOSPITAL";
pub const NO_HOSPITAL_NAME: &str = "医院不存在";
pub const INSURER_CANDIDATE_SOURCE_STANDARD_MAPPING: &str = "standard_mapping";
pub const INSURER_CANDIDATE_SOURCE_NAME_SEARCH: &str = "name_search";
pub const INSURER_CANDIDATE_SOURCE_STANDARD_NAME_SEARCH: &str = "standard_name_search";
pub const INSURER_CANDIDATE_SOURCE_NO_HOSPITAL: &str = "no_hospital";
const CURRENT_NAME_SEARCH_LIMIT: usize = 20;
const ADMIN_TOKEN_SUFFIXES: [&str; 11] = [
    "特别行政区",
    "自治区",
    "自治州",
    "自治县",
    "地区",
    "新区",
    "街道",
    "省",
    "市",
    "区",
    "县",
];
const GENERIC_NAME_SEARCH_TOKENS: [&str; 14] = [
    "医院",
    "大学",
    "学院",
    "医学院",
    "附属",
    "附院",
    "大学医院",
    "附属医院",
    "人民",
    "人民医院",
    "中医",
    "中医院",
    "中医医院",
    "医疗",
];
const BRANCH_LOCATION_VETO_KEYWORDS: [&str; 8] = [
    "分院",
    "分部",
    "院区",
    "门诊部",
    "社区卫生服务站",
    "社区卫生服务中心",
    "卫生服务站",
    "卫生服务中心",
];
const MAIN_BRANCH_PREFERENCE_MARKERS: [&str; 3] = ["本部", "总院", "总院区"];
const BRANCH_NAME_SUFFIXES: [&str; 11] = [
    "总院区",
    "总院",
    "院区",
    "分院",
    "门诊部",
    "门诊",
    "本部",
    "东区",
    "西区",
    "南区",
    "北区",
];
const PRIMARY_CARE_QUERY_SUFFIXES: [&str; 5] =
    ["社区卫生服务中心", "社区卫生服务站", "中心卫生院", "卫生院", "地段医院"];
const GROUP_EDIT_STATIC_PHRASES: [&str; 14] = [
    "社区卫生服务中心",
    "社区卫生服务站",
    "中心卫生院",
    "卫生院",
    "地段医院",
    "附属医院",
    "分院",
    "院区",
    "门诊部",
    "中医院",
    "中医医院",
    "人民医院",
    "妇幼保健院",
    "儿童医院",
];
const GROUP_EDIT_GENERIC_PHRASES: [&str; 23] = [
    "医院",
    "中心",
    "社区卫生",
    "服务中心",
    "服务站",
    "卫生服务中心",
    "卫生服务站",
    "社区卫生服务中心",
    "社区卫生服务站",
    "中心卫生院",
    "卫生院",
    "地段医院",
    "门诊部",
    "诊所",
    "医学中心",
    "保健院",
    "大学",
    "学院",
    "医学院",
    "公司",
    "有限公司",
    "有限责任公司",
    "股份有限公司",
];
const GROUP_EDIT_LOCATION_MARKERS: [&str; 12] = [
    "路", "街", "巷", "胡同", "社区", "村", "镇", "乡", "桥", "里", "大道", "道",
];
const GROUP_EDIT_ADMIN_SUFFIXES: [&str; 8] = ["省", "市", "区", "县", "镇", "乡", "街道", "新区"];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InsurerHospitalMapRecord {
    pub insurer_id: String,
    pub insurer_hospital_code: String,
    pub insurer_hospital_name: String,
    pub standard_hospital_id: Option<String>,
    pub standard_hospital_name: Option<String>,
    pub updated_at: String,
    pub payload: Value,
}

#[derive(Debug, Clone, Serialize)]
pub struct InsurerHospitalMapLookup {
    pub map: InsurerHospitalMapRecord,
}

#[derive(Debug, Clone, Deserialize)]
pub struct InsurerHospitalMapImportRequest {
    pub input_path: String,
    #[serde(default)]
    pub format: Option<String>,
    #[serde(default = "default_insurer_id_key")]
    pub insurer_id_key: String,
    #[serde(default = "default_code_key")]
    pub code_key: String,
    #[serde(default = "default_name_key")]
    pub name_key: String,
    #[serde(default = "default_province_key")]
    pub province_key: String,
    #[serde(default = "default_city_key")]
    pub city_key: String,
    #[serde(default = "default_district_key")]
    pub district_key: String,
    #[serde(default = "default_true")]
    pub preserve_manual: bool,
    #[serde(default)]
    pub auto_match: bool,
    #[serde(default)]
    pub limit: Option<usize>,
}

#[derive(Debug, Clone, Serialize)]
pub struct InsurerHospitalMapImportResponse {
    pub rows_read: u64,
    pub confirmed: u64,
    pub unresolved: u64,
    pub preserved_manual: u64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct UpsertNoHospitalRequest {
    pub insurer_id: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct UpsertNoHospitalBatchRequest {
    pub insurer_ids: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct UpsertNoHospitalBatchResponse {
    pub updated: usize,
    pub insurer_ids: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ManualConfirmRequest {
    pub standard_hospital_id: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct InsurerHospitalSearchRequest {
    pub insurer_id: String,
    pub name: String,
    #[serde(default)]
    pub province: Option<String>,
    #[serde(default)]
    pub city: Option<String>,
    #[serde(default)]
    pub district: Option<String>,
    #[serde(default)]
    pub limit: Option<usize>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct InsurerHospitalCurrentNameSearchRequest {
    pub insurer_id: String,
    pub name: String,
    #[serde(default)]
    pub province: Option<String>,
    #[serde(default)]
    pub city: Option<String>,
    #[serde(default)]
    pub district: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct InsurerHospitalResolveRequest {
    pub insurer_id: String,
    pub name: String,
    #[serde(default)]
    pub province: Option<String>,
    #[serde(default)]
    pub city: Option<String>,
    #[serde(default)]
    pub district: Option<String>,
    #[serde(default)]
    pub limit: Option<usize>,
}

#[derive(Debug, Clone, Serialize)]
pub struct InsurerHospitalSearchResponse {
    pub insurer_id: String,
    pub query: String,
    pub normalized_query: String,
    pub candidates: Vec<InsurerHospitalSearchCandidate>,
}

#[derive(Debug, Clone, Serialize)]
pub struct InsurerHospitalResolveResponse {
    pub insurer_id: String,
    pub query: String,
    pub fallback_used: bool,
    pub hospital: HospitalNormalizeResponse,
    pub insurer_hospital: InsurerHospitalSearchResponse,
}

#[derive(Debug, Clone, Serialize)]
pub struct InsurerHospitalSearchCandidate {
    pub id: String,
    pub insurer_hospital_code: String,
    pub insurer_hospital_name: String,
    pub standard_hospital_id: Option<String>,
    pub standard_hospital_name: Option<String>,
    pub source: String,
    pub score: f32,
    pub payload: Value,
}

#[derive(Debug)]
struct SourceRecord {
    insurer_id: String,
    insurer_hospital_code: String,
    insurer_hospital_name: String,
    province: String,
    city: String,
    district: String,
}

#[derive(Debug, Clone, Default)]
struct PreferredContext {
    preferred_name: String,
    preferred_district: Option<String>,
    preferred_locations: HashSet<String>,
    preferred_groups: Vec<String>,
    primary_queries: Vec<String>,
    secondary_queries: Vec<String>,
}

enum SourceRows {
    Csv(csv::DeserializeRecordsIntoIter<File, SourceCsvRow>),
    Jsonl(Lines<BufReader<File>>),
}

#[derive(Debug, Deserialize)]
struct SourceCsvRow {
    #[serde(flatten)]
    fields: HashMap<String, String>,
}

struct InsurerHospitalSourceStream {
    rows: SourceRows,
}

fn default_true() -> bool {
    true
}

fn default_insurer_id_key() -> String {
    "insurer_id".to_string()
}

fn default_code_key() -> String {
    "insurer_hospital_code".to_string()
}

fn default_name_key() -> String {
    "insurer_hospital_name".to_string()
}

fn default_province_key() -> String {
    "province".to_string()
}

fn default_city_key() -> String {
    "city".to_string()
}

fn default_district_key() -> String {
    "district".to_string()
}

fn text_value(value: impl AsRef<str>) -> String {
    value.as_ref().trim().to_string()
}

fn now_iso() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    chrono_like_iso(secs)
}

fn chrono_like_iso(secs: u64) -> String {
    use std::fmt::Write as _;
    let ts = secs as i64;
    let days = ts.div_euclid(86_400);
    let secs_of_day = ts.rem_euclid(86_400);
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = mp + if mp < 10 { 3 } else { -9 };
    let year = y + if month <= 2 { 1 } else { 0 };

    let hour = (secs_of_day / 3_600) as u32;
    let minute = ((secs_of_day % 3_600) / 60) as u32;
    let second = (secs_of_day % 60) as u32;

    let mut out = String::with_capacity(19);
    let _ = write!(
        out,
        "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}",
        year, month, day, hour, minute, second
    );
    out
}

fn map_doc_id(insurer_id: &str, code: &str) -> String {
    format!("{insurer_id}\t{code}")
}

fn is_no_hospital_code(code: &str) -> bool {
    code.trim() == NO_HOSPITAL_CODE
}

fn split_doc_id(id: &str) -> Option<(String, String)> {
    let (insurer_id, code) = id.split_once('\t')?;
    Some((insurer_id.to_string(), code.to_string()))
}

fn normalize_text(value: &str) -> String {
    let mut normalized = String::with_capacity(value.len());
    for ch in value.trim().chars() {
        let ch = match ch {
            '（' | '[' | '【' => '(',
            '）' | ']' | '】' => ')',
            '\u{3000}' | '\u{00a0}' | ' ' | '/' | '\\' | '·' => continue,
            '\u{FF01}'..='\u{FF5E}' => char::from_u32((ch as u32) - 0xFEE0).unwrap_or(ch),
            _ => ch,
        };
        normalized.extend(ch.to_lowercase());
    }
    normalized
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

fn build_source_record(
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
    })
}

fn payload_text(payload: &Value, keys: &[&str]) -> Option<String> {
    keys.iter().find_map(|key| {
        payload.get(*key).and_then(|value| match value {
            Value::String(s) if !s.trim().is_empty() => Some(s.trim().to_string()),
            Value::Number(n) => Some(n.to_string()),
            Value::Bool(b) => Some(b.to_string()),
            _ => None,
        })
    })
}

fn source_from_document(doc: &SearchDocument) -> anyhow::Result<SourceRecord> {
    let insurer_id = payload_text(&doc.payload, &["insurer_id"]).or_else(|| split_doc_id(&doc.id).map(|(id, _)| id));
    let insurer_hospital_code =
        payload_text(&doc.payload, &["insurer_hospital_code"]).or_else(|| split_doc_id(&doc.id).map(|(_, code)| code));
    let insurer_hospital_name = payload_text(&doc.payload, &["insurer_hospital_name"])
        .filter(|value| !value.is_empty())
        .unwrap_or_else(|| doc.canonical_name.clone());

    Ok(SourceRecord {
        insurer_id: insurer_id.ok_or_else(|| anyhow!("missing insurer_id for {}", doc.id))?,
        insurer_hospital_code: insurer_hospital_code
            .ok_or_else(|| anyhow!("missing insurer_hospital_code for {}", doc.id))?,
        insurer_hospital_name,
        province: payload_text(&doc.payload, &["pv", "province"]).unwrap_or_default(),
        city: payload_text(&doc.payload, &["ct", "city"]).unwrap_or_default(),
        district: payload_text(&doc.payload, &["dt", "district"]).unwrap_or_default(),
    })
}

fn record_from_document(doc: &SearchDocument) -> anyhow::Result<InsurerHospitalMapRecord> {
    let source = source_from_document(doc)?;
    Ok(InsurerHospitalMapRecord {
        insurer_id: source.insurer_id,
        insurer_hospital_code: source.insurer_hospital_code,
        insurer_hospital_name: source.insurer_hospital_name,
        standard_hospital_id: payload_text(&doc.payload, &["standard_hospital_id"]),
        standard_hospital_name: payload_text(&doc.payload, &["standard_hospital_name"]),
        updated_at: payload_text(&doc.payload, &["updated_at"]).unwrap_or_default(),
        payload: doc.payload.clone(),
    })
}

fn existing_records(search_service: &SearchService) -> anyhow::Result<HashMap<String, SearchDocument>> {
    if !search_service.is_store_loaded(SearchDomain::InsurerHospital) {
        return Ok(HashMap::new());
    }

    let docs = search_service.all_documents(SearchDomain::InsurerHospital)?;
    Ok(docs.into_iter().map(|doc| (doc.id.clone(), doc)).collect())
}

fn matches_location(source: &SourceRecord, candidate: &HospitalCandidate) -> bool {
    let province_ok = source.province.is_empty()
        || payload_text(&candidate.payload, &["pv", "province"])
            .map(|value| normalize_text(&value) == normalize_text(&source.province))
            .unwrap_or(false);
    let city_ok = source.city.is_empty()
        || payload_text(&candidate.payload, &["ct", "city"])
            .map(|value| normalize_text(&value) == normalize_text(&source.city))
            .unwrap_or(false);
    let district_ok = source.district.is_empty()
        || payload_text(&candidate.payload, &["dt", "district"])
            .map(|value| normalize_text(&value) == normalize_text(&source.district))
            .unwrap_or(false);
    province_ok && city_ok && district_ok
}

fn auto_confirm(source: &SourceRecord, candidate: Option<&HospitalCandidate>) -> bool {
    let Some(candidate) = candidate else {
        return false;
    };
    if !matches_location(source, candidate) {
        return false;
    }

    let source_name = normalize_text(&source.insurer_hospital_name);
    let matched_name = normalize_text(&candidate.name);
    let reasons: std::collections::HashSet<&str> = candidate.reasons.iter().map(String::as_str).collect();
    source_name == matched_name || reasons.contains("alias_exact")
}

fn hospital_doc(search_service: &SearchService, standard_hospital_id: &str) -> anyhow::Result<SearchDocument> {
    search_service
        .get_document(SearchDomain::Hospital, standard_hospital_id)?
        .ok_or_else(|| anyhow!("standard hospital {standard_hospital_id} was not found"))
}

fn merged_location(source_value: &str, hospital_payload: Option<&Value>, keys: &[&str]) -> String {
    if !source_value.is_empty() {
        source_value.to_string()
    } else {
        hospital_payload
            .and_then(|payload| payload_text(payload, keys))
            .unwrap_or_default()
    }
}

fn merged_hospital_value(hospital_payload: Option<&Value>, keys: &[&str]) -> String {
    hospital_payload
        .and_then(|payload| payload_text(payload, keys))
        .unwrap_or_default()
}

fn build_payload(source: &SourceRecord, hospital_doc: Option<&SearchDocument>, updated_at: &str) -> Value {
    let hospital_payload = hospital_doc.map(|doc| &doc.payload);
    let standard_hospital_id = hospital_doc
        .map(|doc| Value::String(doc.id.clone()))
        .unwrap_or(Value::Null);
    let standard_hospital_name = hospital_doc
        .map(|doc| Value::String(doc.canonical_name.clone()))
        .unwrap_or(Value::Null);

    json!({
        "insurer_id": source.insurer_id,
        "insurer_hospital_code": source.insurer_hospital_code,
        "insurer_hospital_name": source.insurer_hospital_name,
        "standard_hospital_id": standard_hospital_id,
        "standard_hospital_name": standard_hospital_name,
        "pv": merged_location(&source.province, hospital_payload, &["pv", "province"]),
        "ct": merged_location(&source.city, hospital_payload, &["ct", "city"]),
        "dt": merged_location(&source.district, hospital_payload, &["dt", "district"]),
        "lv": merged_hospital_value(hospital_payload, &["lv", "level"]),
        "ow": merged_hospital_value(hospital_payload, &["ow", "ownership"]),
        "updated_at": updated_at,
    })
}

fn build_aliases(hospital_doc: Option<&SearchDocument>) -> Vec<String> {
    let Some(hospital_doc) = hospital_doc else {
        return Vec::new();
    };
    let alias = text_value(&hospital_doc.canonical_name);
    if alias.is_empty() {
        Vec::new()
    } else {
        vec![alias]
    }
}

fn no_hospital_source_record(insurer_id: &str) -> SourceRecord {
    SourceRecord {
        insurer_id: insurer_id.to_string(),
        insurer_hospital_code: NO_HOSPITAL_CODE.to_string(),
        insurer_hospital_name: NO_HOSPITAL_NAME.to_string(),
        province: String::new(),
        city: String::new(),
        district: String::new(),
    }
}

fn build_no_hospital_document(insurer_id: &str, updated_at: &str) -> SearchDocument {
    let source = no_hospital_source_record(insurer_id);
    build_document(&source, None, updated_at)
}

fn build_document(source: &SourceRecord, hospital_doc: Option<&SearchDocument>, updated_at: &str) -> SearchDocument {
    SearchDocument {
        id: map_doc_id(&source.insurer_id, &source.insurer_hospital_code),
        domain: SearchDomain::InsurerHospital,
        canonical_name: source.insurer_hospital_name.clone(),
        aliases: build_aliases(hospital_doc),
        payload: build_payload(source, hospital_doc, updated_at),
    }
}

fn build_document_with_existing_mapping(
    source: &SourceRecord,
    existing_doc: &SearchDocument,
    updated_at: &str,
) -> SearchDocument {
    let standard_hospital_id = payload_text(&existing_doc.payload, &["standard_hospital_id"]);
    let standard_hospital_name = payload_text(&existing_doc.payload, &["standard_hospital_name"]);
    let aliases = existing_doc.aliases.clone();

    let payload = json!({
        "insurer_id": source.insurer_id,
        "insurer_hospital_code": source.insurer_hospital_code,
        "insurer_hospital_name": source.insurer_hospital_name,
        "standard_hospital_id": standard_hospital_id,
        "standard_hospital_name": standard_hospital_name,
        "pv": merged_location(&source.province, Some(&existing_doc.payload), &["pv", "province"]),
        "ct": merged_location(&source.city, Some(&existing_doc.payload), &["ct", "city"]),
        "dt": merged_location(&source.district, Some(&existing_doc.payload), &["dt", "district"]),
        "lv": merged_hospital_value(Some(&existing_doc.payload), &["lv", "level"]),
        "ow": merged_hospital_value(Some(&existing_doc.payload), &["ow", "ownership"]),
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

fn insurer_id_matches(input: &str, payload: &Value) -> bool {
    payload_text(payload, &["insurer_id"])
        .map(|value| value == input)
        .unwrap_or(false)
}

fn context_matches(input: Option<&str>, payload: &Value, keys: &[&str]) -> bool {
    let Some(input) = input.map(str::trim).filter(|value| !value.is_empty()) else {
        return true;
    };
    payload_text(payload, keys)
        .map(|value| normalize_text(&value) == normalize_text(input))
        .unwrap_or(false)
}

fn filtered_candidate(hit_score: f32, doc: SearchDocument, source: &str) -> InsurerHospitalSearchCandidate {
    InsurerHospitalSearchCandidate {
        id: doc.id,
        insurer_hospital_code: payload_text(&doc.payload, &["insurer_hospital_code"]).unwrap_or_default(),
        insurer_hospital_name: payload_text(&doc.payload, &["insurer_hospital_name"])
            .unwrap_or_else(|| doc.canonical_name.clone()),
        standard_hospital_id: payload_text(&doc.payload, &["standard_hospital_id"]),
        standard_hospital_name: payload_text(&doc.payload, &["standard_hospital_name"]),
        source: source.to_string(),
        score: hit_score,
        payload: doc.payload,
    }
}

fn push_unique_query(values: &mut Vec<String>, value: &str) {
    let trimmed = value.trim();
    if trimmed.is_empty() || values.iter().any(|existing| existing == trimmed) {
        return;
    }
    values.push(trimmed.to_string());
}

fn push_narrow_name_search_variants(values: &mut Vec<String>, value: &str) {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        return;
    }
    if trimmed.contains("大学院附属医院") {
        push_unique_query(values, &trimmed.replace("大学院附属医院", "大学附属医院"));
        push_unique_query(values, &trimmed.replace("大学院附属医院", "大学医院"));
    }
    if trimmed.contains("大学附属医院") {
        push_unique_query(values, &trimmed.replace("大学附属医院", "大学医院"));
    }
}

fn has_hospital_like_tail(value: &str) -> bool {
    [
        "医院",
        "卫生院",
        "保健院",
        "医学中心",
        "门诊部",
        "诊所",
        "社区卫生服务站",
        "社区卫生服务中心",
        "卫生服务站",
        "卫生服务中心",
    ]
    .iter()
    .any(|suffix| value.contains(suffix))
}

fn strip_leading_admin_segments(value: &str) -> Vec<String> {
    let mut values = Vec::new();
    let mut current = value.trim().to_string();
    let mut seen = HashSet::new();
    'outer: loop {
        for prefix in ["北京市", "北京", "上海市", "上海", "天津市", "天津", "重庆市", "重庆"] {
            if let Some(rest) = current.strip_prefix(prefix) {
                let rest = rest.trim();
                if !rest.is_empty() && has_hospital_like_tail(rest) && seen.insert(rest.to_string()) {
                    values.push(rest.to_string());
                    current = rest.to_string();
                    continue 'outer;
                }
            }
        }
        let mut next = None;
        for (idx, ch) in current.char_indices() {
            if !matches!(ch, '省' | '市' | '区' | '县') {
                continue;
            }
            let rest = current[idx + ch.len_utf8()..].trim();
            if !rest.is_empty() && has_hospital_like_tail(rest) {
                next = Some(rest.to_string());
                break;
            }
        }
        let Some(rest) = next else {
            break;
        };
        if !seen.insert(rest.clone()) {
            break;
        }
        values.push(rest.clone());
        current = rest;
    }
    values
}

fn split_query_chunks(value: &str) -> Vec<String> {
    value
        .split(|ch| matches!(ch, ',' | '，' | '、' | ';' | '；'))
        .map(str::trim)
        .filter(|chunk| !chunk.is_empty())
        .map(ToString::to_string)
        .collect()
}

fn split_trailing_parenthesized_segment(value: &str) -> Option<(String, String)> {
    if !value.ends_with(')') {
        return None;
    }

    let mut depth = 0usize;
    for (idx, ch) in value.char_indices().rev() {
        match ch {
            ')' => depth += 1,
            '(' => {
                depth = depth.checked_sub(1)?;
                if depth == 0 {
                    let outer = value[..idx].trim().to_string();
                    let inner = value[idx + '('.len_utf8()..value.len() - ')'.len_utf8()]
                        .trim()
                        .to_string();
                    return Some((outer, inner));
                }
            }
            _ => {}
        }
    }

    None
}

fn is_branch_name_suffix(value: &str) -> bool {
    let normalized = normalize_text(value);
    BRANCH_NAME_SUFFIXES
        .iter()
        .map(|suffix| normalize_text(suffix))
        .any(|suffix| normalized == suffix)
}

fn branch_base_name(value: &str) -> String {
    let normalized = normalize_text(value);
    if let Some((outer, inner)) = split_trailing_parenthesized_segment(&normalized) {
        if !outer.is_empty() && is_branch_name_suffix(&inner) {
            return outer;
        }
    }

    for suffix in BRANCH_NAME_SUFFIXES
        .iter()
        .map(|suffix| normalize_text(suffix))
        .collect::<Vec<_>>()
    {
        if normalized.ends_with(&suffix) && normalized.len() > suffix.len() {
            return normalized[..normalized.len() - suffix.len()].to_string();
        }
    }

    normalized
}

fn branch_detail_name(value: &str) -> Option<String> {
    let normalized = normalize_text(value);
    let base = branch_base_name(&normalized);
    if base == normalized {
        return None;
    }
    if let Some((outer, inner)) = split_trailing_parenthesized_segment(&normalized) {
        if outer == base && is_branch_name_suffix(&inner) {
            return Some(inner);
        }
    }
    Some(normalized[base.len()..].to_string())
}

fn is_main_branch_detail(value: &str) -> bool {
    let normalized = normalize_text(value);
    MAIN_BRANCH_PREFERENCE_MARKERS
        .iter()
        .map(|marker| normalize_text(marker))
        .any(|marker| normalized == marker)
}

fn apply_main_branch_preference(query: &str, candidates: &mut Vec<InsurerHospitalSearchCandidate>) {
    if candidates.len() < 2 {
        return;
    }

    let query_base = branch_base_name(query);
    if query_base != normalize_text(query) {
        return;
    }

    let ranks = candidates
        .iter()
        .map(|candidate| {
            let candidate_base = branch_base_name(&candidate.insurer_hospital_name);
            if candidate_base != query_base {
                return 3_u8;
            }
            match branch_detail_name(&candidate.insurer_hospital_name) {
                Some(detail) if is_main_branch_detail(&detail) => 0,
                None => 1,
                Some(_) => 2,
            }
        })
        .collect::<Vec<_>>();

    let same_base_count = ranks.iter().filter(|rank| **rank < 3).count();
    let has_main_branch = ranks.contains(&0);
    if same_base_count < 2 || !has_main_branch {
        return;
    }

    let mut indexed = candidates
        .drain(..)
        .enumerate()
        .map(|(idx, candidate)| (ranks[idx], idx, candidate))
        .collect::<Vec<_>>();
    indexed.sort_by(|left, right| left.0.cmp(&right.0).then_with(|| left.1.cmp(&right.1)));
    *candidates = indexed.into_iter().map(|(_, _, candidate)| candidate).collect();
}

fn split_primary_care_compound_queries(value: &str) -> Vec<String> {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }

    let mut matches = Vec::new();
    let mut cursor = 0usize;
    while cursor < trimmed.len() {
        let mut best: Option<(usize, usize)> = None;
        for suffix in PRIMARY_CARE_QUERY_SUFFIXES {
            if let Some(relative) = trimmed[cursor..].find(suffix) {
                let start = cursor + relative;
                let end = start + suffix.len();
                match best {
                    Some((best_start, best_end)) if start > best_start || (start == best_start && end <= best_end) => {}
                    _ => best = Some((start, end)),
                }
            }
        }
        let Some((start, end)) = best else {
            break;
        };
        matches.push((start, end));
        cursor = end;
    }

    if matches.len() < 2 {
        return Vec::new();
    }

    let mut segments = Vec::new();
    let mut previous_end = 0usize;
    for (index, (_, end)) in matches.iter().enumerate() {
        let segment = if index == 0 {
            trimmed[..*end].trim()
        } else {
            trimmed[previous_end..*end]
                .trim_start_matches(|ch: char| ch.is_whitespace() || matches!(ch, ',' | '，' | '、' | ';' | '；'))
                .trim()
        };
        if !segment.is_empty() {
            segments.push(segment.to_string());
        }
        previous_end = *end;
    }
    segments
}

fn parenthesized_query_parts(value: &str) -> (String, Vec<String>) {
    let mut outer = String::new();
    let mut inners = Vec::new();
    let mut cursor = 0usize;
    let mut active: Option<(usize, usize)> = None;
    for (idx, ch) in value.char_indices() {
        if active.is_none() {
            if matches!(ch, '(' | '（') {
                outer.push_str(&value[cursor..idx]);
                active = Some((idx, idx + ch.len_utf8()));
                cursor = idx + ch.len_utf8();
            }
        } else if matches!(ch, ')' | '）') {
            let (_open_idx, content_start) = active.take().expect("checked above");
            inners.push(value[content_start..idx].to_string());
            cursor = idx + ch.len_utf8();
        }
    }
    if let Some((open_idx, _)) = active {
        outer.push_str(&value[open_idx..]);
    } else {
        outer.push_str(&value[cursor..]);
    }
    (outer.trim().to_string(), inners)
}

fn is_complete_hospital_name(value: &str) -> bool {
    let trimmed = value.trim();
    !trimmed.is_empty() && has_hospital_like_tail(trimmed) && !distinctive_name_search_tokens(trimmed).is_empty()
}

#[derive(Debug, Clone)]
struct ResolveQueryGroup {
    priority: u8,
    name: String,
}

fn push_resolve_query_group(groups: &mut Vec<ResolveQueryGroup>, priority: u8, value: &str) {
    let trimmed = value.trim();
    if !is_complete_hospital_name(trimmed) {
        return;
    }
    if groups.iter().any(|existing| existing.name == trimmed) {
        return;
    }
    groups.push(ResolveQueryGroup {
        priority,
        name: trimmed.to_string(),
    });
}

fn append_parenthesized_group_queries(
    groups: &mut Vec<ResolveQueryGroup>,
    value: &str,
    whole_priority: u8,
    outer_priority: u8,
    inner_priority: u8,
) {
    push_resolve_query_group(groups, whole_priority, value);
    let (outer, inners) = parenthesized_query_parts(value);
    if !outer.is_empty() && outer != value.trim() {
        push_resolve_query_group(groups, outer_priority, &outer);
    }
    for inner in inners {
        for chunk in split_query_chunks(&inner) {
            push_resolve_query_group(groups, inner_priority, &chunk);
        }
    }
}

fn resolve_query_groups(name: &str, preferred_context: Option<&PreferredContext>) -> Vec<ResolveQueryGroup> {
    let mut groups = Vec::new();
    append_parenthesized_group_queries(&mut groups, name, 0, 1, 2);
    if let Some(preferred) = preferred_context {
        for query in &preferred.primary_queries {
            append_parenthesized_group_queries(&mut groups, query, 1, 1, 2);
        }
        for query in &preferred.secondary_queries {
            append_parenthesized_group_queries(&mut groups, query, 3, 3, 4);
        }
    }
    groups
}

fn resolve_group_search_variants(value: &str) -> Vec<String> {
    let mut variants = Vec::new();
    push_unique_query(&mut variants, value);
    push_narrow_name_search_variants(&mut variants, value);
    variants
}

fn insurer_search_query_variants(query: &str) -> Vec<String> {
    let mut variants = Vec::new();
    push_unique_query(&mut variants, query);
    let (outer, inners) = parenthesized_query_parts(query);

    push_unique_query(&mut variants, &outer);
    for inner in inners {
        for chunk in split_query_chunks(&inner) {
            push_unique_query(&mut variants, &chunk);
        }
    }

    let expanded = variants.clone();
    for base in expanded {
        for segment in split_primary_care_compound_queries(&base) {
            push_unique_query(&mut variants, &segment);
        }
    }

    let expanded = variants.clone();
    for base in expanded {
        for stripped in strip_leading_admin_segments(&base) {
            push_unique_query(&mut variants, &stripped);
        }
    }

    variants
}

fn insurer_name_search_variants(value: &str) -> Vec<String> {
    let mut variants = Vec::new();
    for base in insurer_search_query_variants(value) {
        push_unique_query(&mut variants, &base);
        push_narrow_name_search_variants(&mut variants, &base);
    }

    let expanded = variants.clone();
    for variant in expanded {
        for base in insurer_search_query_variants(&variant) {
            push_unique_query(&mut variants, &base);
        }
    }
    variants
}

fn candidate_name_values(doc: &SearchDocument) -> Vec<String> {
    let mut values = Vec::new();
    for value in insurer_name_search_variants(&doc.canonical_name) {
        push_unique_query(&mut values, &value);
    }
    if let Some(insurer_name) = payload_text(&doc.payload, &["insurer_hospital_name"]) {
        for value in insurer_name_search_variants(&insurer_name) {
            push_unique_query(&mut values, &value);
        }
    }
    if let Some(standard_name) = payload_text(&doc.payload, &["standard_hospital_name"]) {
        for value in insurer_name_search_variants(&standard_name) {
            push_unique_query(&mut values, &value);
        }
    }
    for alias in &doc.aliases {
        for value in insurer_name_search_variants(alias) {
            push_unique_query(&mut values, &value);
        }
    }
    values
}

fn standard_candidate_name_values(doc: &SearchDocument) -> Vec<String> {
    let mut values = Vec::new();
    if let Some(standard_name) = payload_text(&doc.payload, &["standard_hospital_name"]) {
        for value in insurer_name_search_variants(&standard_name) {
            push_unique_query(&mut values, &value);
        }
    }
    for alias in &doc.aliases {
        for value in insurer_name_search_variants(alias) {
            push_unique_query(&mut values, &value);
        }
    }
    values
}

fn admin_light_form(name: &str) -> String {
    let mut value = normalize_text(name);
    for suffix in ADMIN_TOKEN_SUFFIXES {
        value = value.replace(suffix, "");
    }
    value
}

fn is_generic_name_search_token(token: &str) -> bool {
    token.chars().count() < 2 || GENERIC_NAME_SEARCH_TOKENS.contains(&token)
}

fn distinctive_name_search_tokens(name: &str) -> HashSet<String> {
    normalized_tokens(name)
        .into_iter()
        .filter(|token| !is_generic_name_search_token(token))
        .collect()
}

fn group_normalize_token(token: &str) -> Option<String> {
    let trimmed = token.trim();
    if trimmed.chars().count() < 2 {
        return None;
    }
    let mut value = trimmed.to_string();
    for suffix in ADMIN_TOKEN_SUFFIXES {
        if value.ends_with(suffix) && value.len() > suffix.len() {
            value.truncate(value.len() - suffix.len());
            break;
        }
    }
    if value.chars().count() < 2 {
        return None;
    }
    let low_signal = matches!(
        value.as_str(),
        "医院"
            | "附属"
            | "大学"
            | "学院"
            | "医学院"
            | "大学医院"
            | "附属医院"
            | "有限公司"
            | "有限责任公司"
            | "股份有限公司"
            | "合资"
            | "公司"
    );
    if low_signal {
        None
    } else {
        Some(value)
    }
}

fn push_unique_group(values: &mut Vec<String>, value: String) {
    if !values.iter().any(|existing| existing == &value) {
        values.push(value);
    }
}

fn match_group_tokens(name: &str) -> Vec<String> {
    let mut groups = Vec::new();
    for token in normalized_tokens(name) {
        if let Some(group) = group_normalize_token(&token) {
            push_unique_group(&mut groups, group);
        }
    }
    groups
}

fn insurer_candidate_core_overlap(queries: &[String], doc: &SearchDocument) -> Option<i32> {
    let candidate_tokens = candidate_name_values(doc)
        .into_iter()
        .flat_map(|value| distinctive_name_search_tokens(&value).into_iter())
        .collect::<HashSet<_>>();

    let mut saw_distinctive_query = false;
    let mut best_overlap = 0;
    for query in queries {
        let query_tokens = distinctive_name_search_tokens(query);
        if query_tokens.is_empty() {
            continue;
        }
        saw_distinctive_query = true;
        best_overlap = best_overlap.max(query_tokens.intersection(&candidate_tokens).count() as i32);
    }

    if saw_distinctive_query && best_overlap == 0 {
        None
    } else {
        Some(best_overlap)
    }
}

fn candidate_core_overlap_for_names(queries: &[String], candidate_names: &[String]) -> Option<i32> {
    let candidate_tokens = candidate_names
        .iter()
        .flat_map(|value| distinctive_name_search_tokens(value).into_iter())
        .collect::<HashSet<_>>();

    let mut saw_distinctive_query = false;
    let mut best_overlap = 0;
    for query in queries {
        let query_tokens = distinctive_name_search_tokens(query);
        if query_tokens.is_empty() {
            continue;
        }
        saw_distinctive_query = true;
        best_overlap = best_overlap.max(query_tokens.intersection(&candidate_tokens).count() as i32);
    }

    if saw_distinctive_query && best_overlap == 0 {
        None
    } else {
        Some(best_overlap)
    }
}

fn preferred_group_overlap(groups: &[String], doc: &SearchDocument) -> i32 {
    if groups.is_empty() {
        return 0;
    }

    let candidate_groups = candidate_name_values(doc)
        .into_iter()
        .flat_map(|value| match_group_tokens(&value).into_iter())
        .collect::<HashSet<_>>();

    groups
        .iter()
        .filter(|group| candidate_groups.contains(group.as_str()))
        .count() as i32
}

fn is_branch_like_name(name: &str) -> bool {
    BRANCH_LOCATION_VETO_KEYWORDS
        .iter()
        .any(|keyword| name.contains(keyword))
}

fn payload_location_group(payload: &Value, keys: &[&str]) -> Option<String> {
    payload_text(payload, keys).and_then(|value| group_normalize_token(&value))
}

fn payload_location_groups(payload: &Value) -> HashSet<String> {
    let mut groups = HashSet::new();
    for keys in [["pv", "province"], ["ct", "city"], ["dt", "district"]] {
        if let Some(group) = payload_location_group(payload, &keys) {
            groups.insert(group);
        }
    }
    groups
}

fn candidate_non_location_group_overlap(preferred: &PreferredContext, doc: &SearchDocument) -> i32 {
    let candidate_locations = payload_location_groups(&doc.payload);
    let candidate_groups = candidate_name_values(doc)
        .into_iter()
        .flat_map(|value| match_group_tokens(&value).into_iter())
        .filter(|group| !preferred.preferred_locations.contains(group) && !candidate_locations.contains(group))
        .collect::<HashSet<_>>();

    preferred
        .preferred_groups
        .iter()
        .filter(|group| !preferred.preferred_locations.contains(*group) && candidate_groups.contains(group.as_str()))
        .count() as i32
}

fn has_location_conflict(preferred: &PreferredContext, doc: &SearchDocument) -> bool {
    let Some(preferred_district) = preferred.preferred_district.as_deref() else {
        return false;
    };
    let Some(candidate_district) = payload_location_group(&doc.payload, &["dt", "district"]) else {
        return false;
    };
    if preferred_district == candidate_district {
        return false;
    }

    let candidate_names = candidate_name_values(doc);
    let preferred_branch = is_branch_like_name(&preferred.preferred_name);
    let candidate_branch = candidate_names.iter().any(|name| is_branch_like_name(name));
    let strong_branch_match = preferred_branch
        && candidate_branch
        && candidate_names
            .iter()
            .any(|name| match_score(&preferred.preferred_name, name) >= 75);
    if strong_branch_match {
        return true;
    }

    let non_location_overlap = candidate_non_location_group_overlap(preferred, doc);
    non_location_overlap > 0
        && candidate_names
            .iter()
            .any(|name| match_score(&preferred.preferred_name, name) >= 45)
}

fn query_group_rank(queries: &[String], doc: &SearchDocument) -> Option<(bool, i32, i32)> {
    let candidate_groups = candidate_name_values(doc)
        .into_iter()
        .flat_map(|value| match_group_tokens(&value).into_iter())
        .collect::<HashSet<_>>();

    let mut saw_query_groups = false;
    let mut best = (false, 0, 0);
    for query in queries {
        let groups = match_group_tokens(query);
        if groups.is_empty() {
            continue;
        }
        saw_query_groups = true;
        let matched = groups
            .iter()
            .filter(|group| candidate_groups.contains(group.as_str()))
            .count() as i32;
        let full = matched as usize == groups.len();
        let total = groups.len() as i32;
        let current = (full, matched, total);
        if current > best {
            best = current;
        }
    }

    if saw_query_groups {
        Some(best)
    } else {
        None
    }
}

fn preferred_context_from_hospital_aliases(
    search_service: &SearchService,
    req: &InsurerHospitalResolveRequest,
    candidate: &HospitalCandidate,
) -> anyhow::Result<Option<PreferredContext>> {
    let hospital_doc = hospital_doc(search_service, &candidate.id)?;
    let raw_name = normalize_text(&req.name);
    let canonical_name = normalize_text(&hospital_doc.canonical_name);
    let mut primary_queries = Vec::new();

    for alias in &hospital_doc.aliases {
        let normalized_alias = normalize_text(alias);
        if normalized_alias.is_empty() || normalized_alias == raw_name || normalized_alias == canonical_name {
            continue;
        }
        push_unique_query(&mut primary_queries, alias);
    }

    if primary_queries.is_empty() {
        return Ok(None);
    }

    Ok(Some(PreferredContext {
        primary_queries,
        ..PreferredContext::default()
    }))
}

fn resolve_hospital_query_variants(name: &str) -> Vec<String> {
    let mut variants = Vec::new();
    push_unique_query(&mut variants, name);

    for variant in insurer_search_query_variants(name) {
        push_unique_query(&mut variants, &variant);
    }

    variants
        .into_iter()
        .filter(|variant| has_hospital_like_tail(variant))
        .collect()
}

fn better_hospital_response<'a>(
    current: &'a HospitalNormalizeResponse,
    candidate: &'a HospitalNormalizeResponse,
) -> &'a HospitalNormalizeResponse {
    let current_top = current.candidates.first();
    let candidate_top = candidate.candidates.first();
    match (current_top, candidate_top) {
        (None, Some(_)) => candidate,
        (Some(_), None) | (None, None) => current,
        (Some(current_top), Some(candidate_top)) => {
            if candidate_top.confidence.total_cmp(&current_top.confidence).is_gt() {
                candidate
            } else {
                current
            }
        }
    }
}

fn resolve_hospital_candidates(
    search_service: &SearchService,
    req: &InsurerHospitalResolveRequest,
    limit: usize,
) -> anyhow::Result<HospitalNormalizeResponse> {
    let original = normalize_hospital(
        search_service,
        HospitalNormalizeRequest {
            name: req.name.clone(),
            province: req.province.clone(),
            city: req.city.clone(),
            district: req.district.clone(),
            limit: Some(limit),
        },
    )?;

    let original_top_confidence = original
        .candidates
        .first()
        .map(|candidate| candidate.confidence)
        .unwrap_or(0.0);
    let should_expand = original.candidates.is_empty()
        || !split_primary_care_compound_queries(&req.name).is_empty()
        || original_top_confidence < 0.8;
    if !should_expand {
        return Ok(original);
    }

    let mut best = original;
    for variant in resolve_hospital_query_variants(&req.name) {
        if variant == req.name {
            continue;
        }
        let response = normalize_hospital(
            search_service,
            HospitalNormalizeRequest {
                name: variant,
                province: req.province.clone(),
                city: req.city.clone(),
                district: req.district.clone(),
                limit: Some(limit),
            },
        )?;
        if std::ptr::eq(better_hospital_response(&best, &response), &response) {
            best = response;
        }
    }

    Ok(best)
}

fn insurer_candidate_rule_rank(queries: &[String], doc: &SearchDocument) -> Option<(u8, i32, i32)> {
    let core_overlap = insurer_candidate_core_overlap(queries, doc)?;
    let candidate_names = candidate_name_values(doc);

    for query in queries {
        let normalized_query = normalize_text(query);
        if candidate_names
            .iter()
            .any(|name| normalize_text(name) == normalized_query)
        {
            return Some((0, 100, core_overlap));
        }
    }

    for query in queries {
        let query_form = admin_light_form(query);
        if query_form.is_empty() {
            continue;
        }
        if candidate_names.iter().any(|name| admin_light_form(name) == query_form) {
            return Some((1, 90, core_overlap));
        }
    }

    let mut best = 0;
    for query in queries {
        for candidate_name in &candidate_names {
            best = best.max(match_score(query, candidate_name));
        }
    }
    if best > 0 {
        return Some((2, best, core_overlap));
    }

    Some((3, 0, core_overlap))
}

fn candidate_rule_rank_for_names(queries: &[String], candidate_names: &[String]) -> Option<(u8, i32, i32)> {
    let core_overlap = candidate_core_overlap_for_names(queries, candidate_names)?;

    for query in queries {
        let normalized_query = normalize_text(query);
        if candidate_names
            .iter()
            .any(|name| normalize_text(name) == normalized_query)
        {
            return Some((0, 100, core_overlap));
        }
    }

    for query in queries {
        let query_form = admin_light_form(query);
        if query_form.is_empty() {
            continue;
        }
        if candidate_names.iter().any(|name| admin_light_form(name) == query_form) {
            return Some((1, 90, core_overlap));
        }
    }

    let mut best = 0;
    for query in queries {
        for candidate_name in candidate_names {
            best = best.max(match_score(query, candidate_name));
        }
    }
    if best > 0 {
        return Some((2, best, core_overlap));
    }

    Some((3, 0, core_overlap))
}

fn preferred_query_rank(extra_queries: &[String], doc: &SearchDocument) -> Option<(u8, i32, i32)> {
    if extra_queries.is_empty() {
        None
    } else {
        let core_overlap = insurer_candidate_core_overlap(extra_queries, doc)?;
        let candidate_names = candidate_name_values(doc);

        for query in extra_queries {
            let normalized_query = normalize_text(query);
            if candidate_names
                .iter()
                .any(|name| normalize_text(name) == normalized_query)
            {
                return Some((0, 100, core_overlap));
            }
        }

        for query in extra_queries {
            let query_form = admin_light_form(query);
            if query_form.is_empty() {
                continue;
            }
            if candidate_names.iter().any(|name| admin_light_form(name) == query_form) {
                return Some((1, 90, core_overlap));
            }
        }

        None
    }
}

fn preferred_queries(preferred: &PreferredContext) -> Vec<String> {
    let mut queries = Vec::new();
    for query in &preferred.primary_queries {
        push_unique_query(&mut queries, query);
    }
    for query in &preferred.secondary_queries {
        push_unique_query(&mut queries, query);
    }
    queries
}

fn candidate_name_values_from_result(candidate: &InsurerHospitalSearchCandidate) -> Vec<&str> {
    let mut values = vec![candidate.insurer_hospital_name.as_str()];
    if let Some(standard_name) = candidate.standard_hospital_name.as_deref() {
        if !standard_name.trim().is_empty() {
            values.push(standard_name);
        }
    }
    values
}

fn query_group_rank_for_names(query: &str, candidate_names: &[&str]) -> (bool, i32, i32) {
    let query_groups = match_group_tokens(query);
    if query_groups.is_empty() {
        return (false, 0, 0);
    }

    let candidate_groups = candidate_names
        .iter()
        .flat_map(|value| match_group_tokens(value).into_iter())
        .collect::<HashSet<_>>();
    let matched = query_groups
        .iter()
        .filter(|group| candidate_groups.contains(group.as_str()))
        .count() as i32;
    let total = query_groups.len() as i32;
    (matched as usize == query_groups.len(), matched, total)
}

fn normalized_edit_similarity(left: &str, right: &str) -> i32 {
    let left = normalize_text(left);
    let right = normalize_text(right);
    if left.is_empty() || right.is_empty() {
        return 0;
    }

    let left_chars: Vec<char> = left.chars().collect();
    let right_chars: Vec<char> = right.chars().collect();
    let max_len = left_chars.len().max(right_chars.len()) as i32;
    if max_len == 0 {
        return 100;
    }

    let mut prev: Vec<usize> = (0..=right_chars.len()).collect();
    let mut curr = vec![0usize; right_chars.len() + 1];
    for (i, left_ch) in left_chars.iter().enumerate() {
        curr[0] = i + 1;
        for (j, right_ch) in right_chars.iter().enumerate() {
            let cost = usize::from(left_ch != right_ch);
            curr[j + 1] = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    let distance = prev[right_chars.len()] as i32;
    ((max_len - distance).max(0) * 100) / max_len
}

fn distinctive_overlap_for_names(query: &str, candidate_names: &[&str]) -> (i32, i32) {
    let query_tokens = distinctive_name_search_tokens(query);
    if query_tokens.is_empty() {
        return (0, 0);
    }

    let candidate_tokens = candidate_names
        .iter()
        .flat_map(|value| distinctive_name_search_tokens(value).into_iter())
        .collect::<HashSet<_>>();
    let matched = query_tokens
        .iter()
        .filter(|token| candidate_tokens.contains(token.as_str()))
        .count() as i32;
    (matched, query_tokens.len() as i32)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GroupEditTokenKind {
    NamedLocation,
    OrdinalAffiliation,
    InstitutionCore,
    AdminRegion,
    GenericSuffix,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct GroupEditToken {
    value: String,
    kind: GroupEditTokenKind,
    weight: i32,
    order: usize,
}

fn normalized_group_edit_static_phrases() -> HashSet<String> {
    GROUP_EDIT_STATIC_PHRASES
        .iter()
        .map(|value| normalize_text(value))
        .collect()
}

fn normalized_group_edit_generic_phrases() -> HashSet<String> {
    GROUP_EDIT_GENERIC_PHRASES
        .iter()
        .map(|value| normalize_text(value))
        .collect()
}

fn push_unique_phrase(phrases: &mut Vec<String>, seen: &mut HashSet<String>, value: &str) {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        return;
    }
    let normalized = normalize_text(trimmed);
    if normalized.chars().count() < 2 || !seen.insert(normalized) {
        return;
    }
    phrases.push(trimmed.to_string());
}

fn extract_ordinal_affiliation_phrases(value: &str) -> Vec<String> {
    let normalized = normalize_text(value);
    let chars: Vec<char> = normalized.chars().collect();
    let mut phrases = Vec::new();
    let mut idx = 0usize;
    while idx < chars.len() {
        if chars[idx] != '第' {
            idx += 1;
            continue;
        }
        let mut end = idx + 1;
        while end < chars.len() {
            let ch = chars[end];
            if ch.is_ascii_digit() || matches!(ch, '一' | '二' | '三' | '四' | '五' | '六' | '七' | '八' | '九' | '十')
            {
                end += 1;
            } else {
                break;
            }
        }
        if end + 1 < chars.len() && chars[end] == '附' && chars[end + 1] == '属' {
            let phrase: String = chars[idx..end + 2].iter().collect();
            if phrase.chars().count() >= 3 {
                phrases.push(phrase);
            }
        }
        idx += 1;
    }
    if normalized.contains("附属") {
        phrases.push("附属".to_string());
    }
    phrases
}

fn collect_group_edit_phrases(name: &str) -> Vec<String> {
    let mut phrases = Vec::new();
    let mut seen = HashSet::new();
    for variant in insurer_search_query_variants(name) {
        push_unique_phrase(&mut phrases, &mut seen, &variant);
        for segment in split_primary_care_compound_queries(&variant) {
            push_unique_phrase(&mut phrases, &mut seen, &segment);
        }
        for stripped in strip_leading_admin_segments(&variant) {
            push_unique_phrase(&mut phrases, &mut seen, &stripped);
            for segment in split_primary_care_compound_queries(&stripped) {
                push_unique_phrase(&mut phrases, &mut seen, &segment);
            }
        }
        for token in normalized_tokens(&variant) {
            push_unique_phrase(&mut phrases, &mut seen, &token);
        }
        let normalized_variant = normalize_text(&variant);
        let static_phrases = normalized_group_edit_static_phrases();
        for phrase in static_phrases {
            if normalized_variant.contains(&phrase) {
                push_unique_phrase(&mut phrases, &mut seen, &phrase);
            }
        }
        for phrase in extract_ordinal_affiliation_phrases(&variant) {
            push_unique_phrase(&mut phrases, &mut seen, &phrase);
        }
    }
    phrases
}

fn is_group_edit_admin_region_token(value: &str) -> bool {
    GROUP_EDIT_ADMIN_SUFFIXES.iter().any(|suffix| value.ends_with(suffix))
}

fn is_group_edit_named_location_token(value: &str) -> bool {
    if GROUP_EDIT_LOCATION_MARKERS.iter().any(|marker| value.ends_with(marker)) {
        return true;
    }
    for suffix in PRIMARY_CARE_QUERY_SUFFIXES {
        let normalized_suffix = normalize_text(suffix);
        if let Some(prefix) = value.strip_suffix(&normalized_suffix) {
            let prefix = prefix.trim();
            if prefix.chars().count() >= 2
                && GROUP_EDIT_LOCATION_MARKERS
                    .iter()
                    .any(|marker| prefix.ends_with(marker))
            {
                return true;
            }
        }
    }
    false
}

fn classify_group_edit_token(value: &str) -> GroupEditTokenKind {
    let normalized = normalize_text(value);
    let generic_phrases = normalized_group_edit_generic_phrases();
    if generic_phrases.contains(&normalized) {
        return GroupEditTokenKind::GenericSuffix;
    }
    if normalized.contains("附属") && (normalized.starts_with('第') || normalized == "附属") {
        return GroupEditTokenKind::OrdinalAffiliation;
    }
    if is_group_edit_admin_region_token(&normalized) {
        return GroupEditTokenKind::AdminRegion;
    }
    if is_group_edit_named_location_token(&normalized) {
        return GroupEditTokenKind::NamedLocation;
    }
    GroupEditTokenKind::InstitutionCore
}

fn group_edit_token_weight(kind: GroupEditTokenKind) -> i32 {
    match kind {
        GroupEditTokenKind::NamedLocation => 8,
        GroupEditTokenKind::OrdinalAffiliation => 6,
        GroupEditTokenKind::InstitutionCore => 4,
        GroupEditTokenKind::AdminRegion => 4,
        GroupEditTokenKind::GenericSuffix => 1,
    }
}

fn group_edit_tokens(name: &str) -> Vec<GroupEditToken> {
    let mut tokens: Vec<GroupEditToken> = Vec::new();
    let mut seen = HashMap::<String, usize>::new();
    for phrase in collect_group_edit_phrases(name) {
        let normalized = normalize_text(&phrase);
        if normalized.chars().count() < 2 {
            continue;
        }
        let kind = classify_group_edit_token(&normalized);
        let weight = group_edit_token_weight(kind);
        match seen.get(&normalized).copied() {
            Some(index) => {
                if weight > tokens[index].weight {
                    tokens[index].weight = weight;
                    tokens[index].kind = kind;
                }
            }
            None => {
                let index = tokens.len();
                seen.insert(normalized.clone(), index);
                tokens.push(GroupEditToken {
                    value: normalized,
                    kind,
                    weight,
                    order: index,
                });
            }
        }
    }
    tokens
}

fn group_edit_token_similarity(left: &GroupEditToken, right: &GroupEditToken) -> i32 {
    if matches!(left.kind, GroupEditTokenKind::GenericSuffix) || matches!(right.kind, GroupEditTokenKind::GenericSuffix)
    {
        return i32::from(left.value == right.value) * 100;
    }

    let similarity = normalized_edit_similarity(&left.value, &right.value);
    let threshold = match left.kind {
        GroupEditTokenKind::NamedLocation | GroupEditTokenKind::OrdinalAffiliation => 60,
        GroupEditTokenKind::InstitutionCore | GroupEditTokenKind::AdminRegion => 70,
        GroupEditTokenKind::GenericSuffix => 100,
    };
    if similarity >= threshold {
        similarity
    } else {
        0
    }
}

fn directional_group_edit_coverage(from_tokens: &[GroupEditToken], to_tokens: &[GroupEditToken]) -> i32 {
    if from_tokens.is_empty() {
        return 0;
    }

    let mut order = (0..from_tokens.len()).collect::<Vec<_>>();
    order.sort_by(|left, right| {
        from_tokens[*right]
            .weight
            .cmp(&from_tokens[*left].weight)
            .then_with(|| {
                from_tokens[*right]
                    .value
                    .chars()
                    .count()
                    .cmp(&from_tokens[*left].value.chars().count())
            })
            .then_with(|| from_tokens[*left].order.cmp(&from_tokens[*right].order))
    });

    let mut used = vec![false; to_tokens.len()];
    let total_weight: i32 = from_tokens.iter().map(|token| token.weight).sum();
    let mut weighted_score = 0;

    for from_index in order {
        let token = &from_tokens[from_index];
        let mut best: Option<(usize, i32, i32)> = None;
        for (idx, candidate) in to_tokens.iter().enumerate() {
            if used[idx] {
                continue;
            }
            let similarity = group_edit_token_similarity(token, candidate);
            if similarity == 0 {
                continue;
            }
            let tie_break_weight = candidate.weight;
            match best {
                Some((_, best_similarity, best_weight))
                    if similarity < best_similarity
                        || (similarity == best_similarity && tie_break_weight <= best_weight) => {}
                _ => best = Some((idx, similarity, tie_break_weight)),
            }
        }
        if let Some((best_idx, similarity, _)) = best {
            used[best_idx] = true;
            weighted_score += token.weight * similarity;
        }
    }

    weighted_score / total_weight.max(1)
}

fn group_edit_similarity(query: &str, candidate_name: &str) -> i32 {
    let query_tokens = group_edit_tokens(query);
    let candidate_tokens = group_edit_tokens(candidate_name);
    if query_tokens.is_empty() || candidate_tokens.is_empty() {
        return 0;
    }

    let query_coverage = directional_group_edit_coverage(&query_tokens, &candidate_tokens);
    let candidate_coverage = directional_group_edit_coverage(&candidate_tokens, &query_tokens);
    (query_coverage * 7 + candidate_coverage * 3) / 10
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct NameMatchStrength {
    exact_rank: u8,
    full_match: bool,
    match_count: i32,
    total_count: i32,
    distinctive_match_count: i32,
    distinctive_total_count: i32,
    rule_score: i32,
    edit_similarity: i32,
    group_edit_score: i32,
    composite_score: i32,
}

fn name_match_strength(query: &str, candidate_names: &[&str]) -> NameMatchStrength {
    let normalized_query = normalize_text(query);
    let query_form = admin_light_form(query);
    let exact_rank = if candidate_names
        .iter()
        .any(|name| normalize_text(name) == normalized_query)
    {
        0
    } else if !query_form.is_empty() && candidate_names.iter().any(|name| admin_light_form(name) == query_form) {
        1
    } else {
        2
    };

    let (full_match, match_count, total_count) = query_group_rank_for_names(query, candidate_names);
    let (distinctive_match_count, distinctive_total_count) = distinctive_overlap_for_names(query, candidate_names);
    let rule_score = if exact_rank == 0 {
        100
    } else if exact_rank == 1 {
        90
    } else {
        candidate_names
            .iter()
            .map(|name| match_score(query, name))
            .max()
            .unwrap_or(0)
    };
    let edit_similarity = candidate_names
        .iter()
        .map(|name| normalized_edit_similarity(query, name))
        .max()
        .unwrap_or(0);
    let group_edit_score = candidate_names
        .iter()
        .map(|name| group_edit_similarity(query, name))
        .max()
        .unwrap_or(0);

    let group_coverage_score = if total_count > 0 {
        (match_count * 100) / total_count
    } else {
        0
    };
    let distinctive_coverage_score = if distinctive_total_count > 0 {
        (distinctive_match_count * 100) / distinctive_total_count
    } else {
        0
    };
    let signal_score = total_count.min(6) * 8 + distinctive_total_count.min(6) * 6;
    let exact_bonus = match exact_rank {
        0 => 220,
        1 => 140,
        _ => 0,
    };
    let composite_score = exact_bonus
        + group_edit_score * 4
        + rule_score
        + edit_similarity
        + group_coverage_score / 2
        + distinctive_coverage_score / 2
        + signal_score;

    NameMatchStrength {
        exact_rank,
        full_match,
        match_count,
        total_count,
        distinctive_match_count,
        distinctive_total_count,
        rule_score,
        edit_similarity,
        group_edit_score,
        composite_score,
    }
}

fn query_candidate_strength(query: &str, candidate: &InsurerHospitalSearchCandidate) -> NameMatchStrength {
    let candidate_names = candidate_name_values_from_result(candidate);
    name_match_strength(query, &candidate_names)
}

fn variant_name_match_strength(queries: &[String], doc: &SearchDocument) -> NameMatchStrength {
    let candidate_names = candidate_name_values(doc);
    let candidate_refs = candidate_names.iter().map(String::as_str).collect::<Vec<_>>();
    queries
        .iter()
        .map(|query| name_match_strength(query, &candidate_refs))
        .max_by(|left, right| {
            left.exact_rank
                .cmp(&right.exact_rank)
                .reverse()
                .then_with(|| left.composite_score.cmp(&right.composite_score))
        })
        .unwrap_or(NameMatchStrength {
            exact_rank: u8::MAX,
            full_match: false,
            match_count: 0,
            total_count: 0,
            distinctive_match_count: 0,
            distinctive_total_count: 0,
            rule_score: 0,
            edit_similarity: 0,
            group_edit_score: 0,
            composite_score: 0,
        })
}

fn variant_name_match_strength_for_names(queries: &[String], candidate_names: &[String]) -> NameMatchStrength {
    let candidate_refs = candidate_names.iter().map(String::as_str).collect::<Vec<_>>();
    queries
        .iter()
        .map(|query| name_match_strength(query, &candidate_refs))
        .max_by(|left, right| {
            left.exact_rank
                .cmp(&right.exact_rank)
                .reverse()
                .then_with(|| left.composite_score.cmp(&right.composite_score))
        })
        .unwrap_or(NameMatchStrength {
            exact_rank: u8::MAX,
            full_match: false,
            match_count: 0,
            total_count: 0,
            distinctive_match_count: 0,
            distinctive_total_count: 0,
            rule_score: 0,
            edit_similarity: 0,
            group_edit_score: 0,
            composite_score: 0,
        })
}

fn has_location_conflict_candidate(preferred: &PreferredContext, candidate: &InsurerHospitalSearchCandidate) -> bool {
    let Some(preferred_district) = preferred.preferred_district.as_deref() else {
        return false;
    };
    let Some(candidate_district) = payload_location_group(&candidate.payload, &["dt", "district"]) else {
        return false;
    };
    if preferred_district == candidate_district {
        return false;
    }

    let candidate_names = candidate_name_values_from_result(candidate);
    let preferred_branch = is_branch_like_name(&preferred.preferred_name);
    let candidate_branch = candidate_names.iter().any(|name| is_branch_like_name(name));
    let strong_branch_match = preferred_branch
        && candidate_branch
        && candidate_names
            .iter()
            .any(|name| match_score(&preferred.preferred_name, name) >= 75);
    if strong_branch_match {
        return true;
    }

    let candidate_locations = payload_location_groups(&candidate.payload);
    let candidate_groups = candidate_names
        .iter()
        .flat_map(|value| match_group_tokens(value).into_iter())
        .filter(|group| !preferred.preferred_locations.contains(group) && !candidate_locations.contains(group))
        .collect::<HashSet<_>>();
    let non_location_overlap = preferred
        .preferred_groups
        .iter()
        .filter(|group| !preferred.preferred_locations.contains(*group) && candidate_groups.contains(group.as_str()))
        .count() as i32;

    non_location_overlap > 0
        && candidate_names
            .iter()
            .any(|name| match_score(&preferred.preferred_name, name) >= 45)
}

#[derive(Debug)]
struct ResolveGroupOutcome {
    priority: u8,
    group_name: String,
    strength: NameMatchStrength,
    ranking_score: i32,
    top_hit_score: f32,
    candidates: Vec<InsurerHospitalSearchCandidate>,
}

fn is_strong_raw_query_match(query: &str, candidate: &InsurerHospitalSearchCandidate) -> bool {
    let strength = query_candidate_strength(query, candidate);
    if strength.exact_rank <= 1 {
        return true;
    }

    strength.group_edit_score >= 72
        && strength.rule_score >= 75
        && strength.distinctive_match_count >= strength.distinctive_total_count.min(2)
        && (strength.full_match || strength.match_count >= 3)
        && strength.composite_score >= 420
}

fn should_keep_raw_query_result(query: &str, candidates: &[InsurerHospitalSearchCandidate]) -> bool {
    let Some(top) = candidates.first() else {
        return false;
    };
    if is_strong_raw_query_match(query, top) {
        return true;
    }

    let top_strength = query_candidate_strength(query, top);
    let second_strength = candidates
        .get(1)
        .map(|candidate| query_candidate_strength(query, candidate));
    let margin = second_strength
        .map(|strength| top_strength.composite_score - strength.composite_score)
        .unwrap_or(i32::MAX);
    let has_single_candidate = second_strength.is_none();

    if has_single_candidate {
        return top_strength.group_edit_score >= 72
            && top_strength.rule_score >= 90
            && top_strength.composite_score >= 430
            && top_strength.match_count >= 3
            && top_strength.distinctive_match_count >= top_strength.distinctive_total_count.min(2);
    }

    top_strength.group_edit_score >= 70
        && top_strength.rule_score >= 75
        && top_strength.match_count >= 3
        && top_strength.distinctive_match_count >= top_strength.distinctive_total_count.min(2)
        && top_strength.composite_score >= 420
        && margin >= 80
        && margin >= 40
}

fn candidate_has_strong_group_match(
    query: &str,
    preferred_context: Option<&PreferredContext>,
    candidate: &InsurerHospitalSearchCandidate,
    max_priority: u8,
) -> bool {
    resolve_query_groups(query, preferred_context)
        .into_iter()
        .filter(|group| group.priority <= max_priority)
        .any(|group| query_candidate_strength(&group.name, candidate).exact_rank <= 1)
}

fn search_insurer_hospitals_inner(
    search_service: &SearchService,
    req: InsurerHospitalSearchRequest,
    preferred_context: Option<&PreferredContext>,
) -> anyhow::Result<InsurerHospitalSearchResponse> {
    let insurer_id = text_value(&req.insurer_id);
    if insurer_id.is_empty() {
        bail!("insurer_id is empty");
    }
    let name = text_value(&req.name);
    if name.is_empty() {
        bail!("name is empty");
    }

    let limit = req
        .limit
        .unwrap_or(SearchDomain::InsurerHospital.config().default_limit)
        .min(SearchDomain::InsurerHospital.config().max_limit)
        .max(1);
    let recall_limit = (limit * 5)
        .max(50)
        .min(SearchDomain::InsurerHospital.config().max_limit);

    let mut query_variants = insurer_name_search_variants(&name);
    if let Some(preferred_context) = preferred_context {
        for extra_query in preferred_queries(preferred_context) {
            for variant in insurer_name_search_variants(&extra_query) {
                push_unique_query(&mut query_variants, &variant);
            }
        }
    }
    let has_distinctive_query = query_variants
        .iter()
        .any(|query| !distinctive_name_search_tokens(query).is_empty());
    if !has_distinctive_query {
        return Ok(InsurerHospitalSearchResponse {
            insurer_id,
            query: name.clone(),
            normalized_query: normalize_query(SearchDomain::InsurerHospital, &name),
            candidates: Vec::new(),
        });
    }

    let mut recalled: HashMap<String, (f32, SearchDocument)> = HashMap::new();
    for query in &query_variants {
        let result = search_service.search_for_agent(
            SearchDomain::InsurerHospital,
            SearchQuery {
                raw_query: query.clone(),
                limit: recall_limit,
            },
        )?;
        for hit in result.hits {
            if !insurer_id_matches(&insurer_id, &hit.document.payload) {
                continue;
            }
            let code = payload_text(&hit.document.payload, &["insurer_hospital_code"]).unwrap_or_default();
            if is_no_hospital_code(&code) {
                continue;
            }
            if !context_matches(req.province.as_deref(), &hit.document.payload, &["pv", "province"]) {
                continue;
            }
            if !context_matches(req.city.as_deref(), &hit.document.payload, &["ct", "city"]) {
                continue;
            }
            if !context_matches(req.district.as_deref(), &hit.document.payload, &["dt", "district"]) {
                continue;
            }
            if preferred_context
                .map(|preferred| has_location_conflict(preferred, &hit.document))
                .unwrap_or(false)
            {
                continue;
            }

            match recalled.get_mut(&hit.document.id) {
                Some((best_score, best_doc)) => {
                    if hit.score > *best_score {
                        *best_score = hit.score;
                        *best_doc = hit.document;
                    }
                }
                None => {
                    recalled.insert(hit.document.id.clone(), (hit.score, hit.document));
                }
            }
        }
    }

    let mut ranked: Vec<(
        bool,
        u8,
        i32,
        i32,
        bool,
        i32,
        i32,
        i32,
        u8,
        i32,
        i32,
        f32,
        SearchDocument,
    )> = recalled
        .into_values()
        .filter_map(|(hit_score, doc)| {
            let (tier, rule_score, core_overlap) = insurer_candidate_rule_rank(&query_variants, &doc)?;
            let preferred_query_rank = preferred_context.and_then(|preferred| {
                preferred_query_rank(&preferred.primary_queries, &doc)
                    .or_else(|| preferred_query_rank(&preferred.secondary_queries, &doc))
            });
            let (group_full_match, group_match_count, group_total) =
                query_group_rank(&query_variants, &doc).unwrap_or((false, 0, 0));
            let preferred_overlap = preferred_context
                .map(|preferred| preferred_group_overlap(&preferred.preferred_groups, &doc))
                .unwrap_or(0);
            let (preferred_query_matched, preferred_query_tier, preferred_query_score, preferred_query_overlap) =
                match preferred_query_rank {
                    Some((tier, score, overlap)) if tier < 3 => (true, tier, score, overlap),
                    _ => (false, u8::MAX, 0, 0),
                };
            Some((
                preferred_query_matched,
                preferred_query_tier,
                preferred_query_score,
                preferred_query_overlap,
                group_full_match,
                group_match_count,
                group_total,
                preferred_overlap,
                tier,
                rule_score,
                core_overlap,
                hit_score,
                doc,
            ))
        })
        .collect();

    ranked.sort_by(|left, right| {
        right
            .0
            .cmp(&left.0)
            .then_with(|| left.1.cmp(&right.1))
            .then_with(|| right.2.cmp(&left.2))
            .then_with(|| right.3.cmp(&left.3))
            .then_with(|| right.4.cmp(&left.4))
            .then_with(|| right.5.cmp(&left.5))
            .then_with(|| right.6.cmp(&left.6))
            .then_with(|| right.7.cmp(&left.7))
            .then_with(|| left.8.cmp(&right.8))
            .then_with(|| right.9.cmp(&left.9))
            .then_with(|| right.10.cmp(&left.10))
            .then_with(|| right.11.total_cmp(&left.11))
            .then_with(|| left.12.id.cmp(&right.12.id))
    });

    let gated_preferred_query = preferred_context.and_then(|preferred| {
        if preferred.primary_queries.is_empty() && preferred.secondary_queries.is_empty() {
            None
        } else {
            ranked
                .iter()
                .find(|(matched, tier, _, _, _, _, _, _, _, _, _, _, _)| *matched && *tier < 3)
                .map(|(_, tier, _, _, _, _, _, _, _, _, _, _, _)| *tier)
        }
    });
    let gated_group_full_match = ranked
        .iter()
        .filter(|(matched, preferred_tier, _, _, _, _, _, _, _, _, _, _, _)| {
            gated_preferred_query
                .map(|best_tier| *matched && *preferred_tier == best_tier)
                .unwrap_or(true)
        })
        .any(|(_, _, _, _, full, _, _, _, _, _, _, _, _)| *full);
    let gated_group_match_count = ranked
        .iter()
        .filter(|(matched, preferred_tier, _, _, full, _, _, _, _, _, _, _, _)| {
            gated_preferred_query
                .map(|best_tier| *matched && *preferred_tier == best_tier)
                .unwrap_or(true)
                && (!gated_group_full_match || *full)
        })
        .map(|(_, _, _, _, _, count, _, _, _, _, _, _, _)| *count)
        .find(|count| *count > 0);
    let gated_preferred_overlap = preferred_context.and_then(|preferred| {
        if preferred.preferred_groups.is_empty() {
            None
        } else {
            ranked
                .iter()
                .filter(|(matched, tier, _, _, full, count, _, _, _, _, _, _, _)| {
                    gated_preferred_query
                        .map(|best_tier| *matched && *tier == best_tier)
                        .unwrap_or(true)
                        && (!gated_group_full_match || *full)
                        && gated_group_match_count.map(|best| *count == best).unwrap_or(true)
                })
                .map(|(_, _, _, _, _, _, _, preferred_overlap, _, _, _, _, _)| *preferred_overlap)
                .find(|preferred_overlap| *preferred_overlap > 0)
        }
    });
    let gated_tier = ranked
        .iter()
        .filter(
            |(matched, preferred_tier, _, _, full, count, _, preferred_overlap, _, _, _, _, _)| {
                gated_preferred_query
                    .map(|best_tier| *matched && *preferred_tier == best_tier)
                    .unwrap_or(true)
                    && (!gated_group_full_match || *full)
                    && gated_group_match_count.map(|best| *count == best).unwrap_or(true)
                    && gated_preferred_overlap
                        .map(|best| *preferred_overlap == best)
                        .unwrap_or(true)
            },
        )
        .map(|(_, _, _, _, _, _, _, _, tier, _, _, _, _)| *tier)
        .find(|tier| *tier < 3);

    let candidates = ranked
        .into_iter()
        .filter(
            |(matched, preferred_tier, _, _, full, count, _, preferred_overlap, tier, _, _, _, _)| {
                gated_preferred_query
                    .map(|best_tier| *matched && *preferred_tier == best_tier)
                    .unwrap_or(true)
                    && (!gated_group_full_match || *full)
                    && gated_group_match_count.map(|best| *count == best).unwrap_or(true)
                    && gated_preferred_overlap
                        .map(|best| *preferred_overlap == best)
                        .unwrap_or(true)
                    && gated_tier.map(|best| *tier == best).unwrap_or(true)
            },
        )
        .take(limit)
        .map(|(_, _, _, _, _, _, _, _, _, _, _, hit_score, doc)| {
            filtered_candidate(hit_score, doc, INSURER_CANDIDATE_SOURCE_NAME_SEARCH)
        })
        .collect();

    Ok(InsurerHospitalSearchResponse {
        insurer_id,
        query: name.clone(),
        normalized_query: normalize_query(SearchDomain::InsurerHospital, &name),
        candidates,
    })
}

fn search_insurer_candidates_for_variants(
    search_service: &SearchService,
    req: &InsurerHospitalSearchRequest,
    query_variants: &[String],
) -> anyhow::Result<Vec<InsurerHospitalSearchCandidate>> {
    let insurer_id = text_value(&req.insurer_id);
    if insurer_id.is_empty() {
        bail!("insurer_id is empty");
    }
    let name = text_value(&req.name);
    if name.is_empty() {
        bail!("name is empty");
    }

    let limit = req
        .limit
        .unwrap_or(SearchDomain::InsurerHospital.config().default_limit)
        .min(SearchDomain::InsurerHospital.config().max_limit)
        .max(1);
    let recall_limit = (limit * 5)
        .max(50)
        .min(SearchDomain::InsurerHospital.config().max_limit);

    let has_distinctive_query = query_variants
        .iter()
        .any(|query| !distinctive_name_search_tokens(query).is_empty());
    if !has_distinctive_query {
        return Ok(Vec::new());
    }

    let mut recalled: HashMap<String, (f32, SearchDocument)> = HashMap::new();
    for query in query_variants {
        let result = search_service.search_for_agent(
            SearchDomain::InsurerHospital,
            SearchQuery {
                raw_query: query.clone(),
                limit: recall_limit,
            },
        )?;
        for hit in result.hits {
            if !insurer_id_matches(&insurer_id, &hit.document.payload) {
                continue;
            }
            let code = payload_text(&hit.document.payload, &["insurer_hospital_code"]).unwrap_or_default();
            if is_no_hospital_code(&code) {
                continue;
            }
            if !context_matches(req.province.as_deref(), &hit.document.payload, &["pv", "province"]) {
                continue;
            }
            if !context_matches(req.city.as_deref(), &hit.document.payload, &["ct", "city"]) {
                continue;
            }
            if !context_matches(req.district.as_deref(), &hit.document.payload, &["dt", "district"]) {
                continue;
            }

            match recalled.get_mut(&hit.document.id) {
                Some((best_score, best_doc)) => {
                    if hit.score > *best_score {
                        *best_score = hit.score;
                        *best_doc = hit.document;
                    }
                }
                None => {
                    recalled.insert(hit.document.id.clone(), (hit.score, hit.document));
                }
            }
        }
    }

    let mut ranked: Vec<(u8, i32, i32, bool, i32, i32, i32, i32, f32, SearchDocument)> = recalled
        .into_values()
        .filter_map(|(hit_score, doc)| {
            let (_tier, rule_score, core_overlap) = insurer_candidate_rule_rank(query_variants, &doc)?;
            let strength = variant_name_match_strength(query_variants, &doc);
            Some((
                strength.exact_rank,
                strength.composite_score,
                strength.group_edit_score,
                strength.full_match,
                strength.match_count,
                strength.total_count,
                rule_score,
                core_overlap,
                hit_score,
                doc,
            ))
        })
        .collect();

    ranked.sort_by(|left, right| {
        left.0
            .cmp(&right.0)
            .then_with(|| right.1.cmp(&left.1))
            .then_with(|| right.2.cmp(&left.2))
            .then_with(|| right.3.cmp(&left.3))
            .then_with(|| right.4.cmp(&left.4))
            .then_with(|| right.5.cmp(&left.5))
            .then_with(|| right.6.cmp(&left.6))
            .then_with(|| right.7.cmp(&left.7))
            .then_with(|| right.8.total_cmp(&left.8))
            .then_with(|| left.9.id.cmp(&right.9.id))
    });

    let gated_exact_rank = ranked
        .iter()
        .map(|(exact_rank, _, _, _, _, _, _, _, _, _)| *exact_rank)
        .find(|exact_rank| *exact_rank <= 2);
    let gated_group_full_match = ranked.iter().any(|(_, _, _, full, _, _, _, _, _, _)| *full);
    let gated_group_match_count = ranked
        .iter()
        .filter(|(exact_rank, _, _, full, _, _, _, _, _, _)| {
            gated_exact_rank.map(|best| *exact_rank == best).unwrap_or(true) && (!gated_group_full_match || *full)
        })
        .map(|(_, _, _, _, count, _, _, _, _, _)| *count)
        .find(|count| *count > 0);
    let gated_group_edit = ranked
        .iter()
        .filter(|(exact_rank, _, _, full, count, _, _, _, _, _)| {
            gated_exact_rank.map(|best| *exact_rank == best).unwrap_or(true)
                && (!gated_group_full_match || *full)
                && gated_group_match_count.map(|best| *count == best).unwrap_or(true)
        })
        .map(|(_, _, group_edit, _, _, _, _, _, _, _)| *group_edit)
        .find(|group_edit| *group_edit > 0);

    Ok(ranked
        .into_iter()
        .filter(|(exact_rank, _, group_edit, full, count, _, _, _, _, _)| {
            gated_exact_rank.map(|best| *exact_rank == best).unwrap_or(true)
                && (!gated_group_full_match || *full)
                && gated_group_match_count.map(|best| *count == best).unwrap_or(true)
                && gated_group_edit.map(|best| *group_edit == best).unwrap_or(true)
        })
        .take(limit)
        .map(|(_, _, _, _, _, _, _, _, hit_score, doc)| {
            filtered_candidate(hit_score, doc, INSURER_CANDIDATE_SOURCE_NAME_SEARCH)
        })
        .collect())
}

fn resolve_group_outcome(
    search_service: &SearchService,
    req: &InsurerHospitalResolveRequest,
    preferred_context: Option<&PreferredContext>,
    group: &ResolveQueryGroup,
    limit: usize,
) -> anyhow::Result<Option<ResolveGroupOutcome>> {
    let group_request = InsurerHospitalSearchRequest {
        insurer_id: req.insurer_id.clone(),
        name: group.name.clone(),
        province: req.province.clone(),
        city: req.city.clone(),
        district: req.district.clone(),
        limit: Some(limit),
    };
    let mut candidates = search_insurer_candidates_for_variants(
        search_service,
        &group_request,
        &resolve_group_search_variants(&group.name),
    )?;

    if let Some(preferred) = preferred_context {
        candidates.retain(|candidate| !has_location_conflict_candidate(preferred, candidate));
    }
    if candidates.is_empty() {
        return Ok(None);
    }

    let top = &candidates[0];
    let strength = query_candidate_strength(&group.name, top);
    Ok(Some(ResolveGroupOutcome {
        priority: group.priority,
        group_name: group.name.clone(),
        ranking_score: strength.composite_score - i32::from(group.priority) * 40,
        strength,
        top_hit_score: top.score,
        candidates,
    }))
}

fn resolve_name_search_candidates(
    search_service: &SearchService,
    req: &InsurerHospitalResolveRequest,
    preferred_context: Option<&PreferredContext>,
    limit: usize,
) -> anyhow::Result<Vec<InsurerHospitalSearchCandidate>> {
    let mut outcomes = resolve_query_groups(&req.name, preferred_context)
        .into_iter()
        .filter_map(|group| resolve_group_outcome(search_service, req, preferred_context, &group, limit).transpose())
        .collect::<anyhow::Result<Vec<_>>>()?;
    if outcomes.is_empty() {
        return Ok(Vec::new());
    }

    outcomes.sort_by(|left, right| {
        let left_strong = left.strength.exact_rank <= 1;
        let right_strong = right.strength.exact_rank <= 1;
        right_strong
            .cmp(&left_strong)
            .then_with(|| {
                if left_strong && right_strong {
                    left.priority.cmp(&right.priority)
                } else {
                    std::cmp::Ordering::Equal
                }
            })
            .then_with(|| right.ranking_score.cmp(&left.ranking_score))
            .then_with(|| right.strength.composite_score.cmp(&left.strength.composite_score))
            .then_with(|| right.strength.group_edit_score.cmp(&left.strength.group_edit_score))
            .then_with(|| left.strength.exact_rank.cmp(&right.strength.exact_rank))
            .then_with(|| right.strength.full_match.cmp(&left.strength.full_match))
            .then_with(|| right.strength.match_count.cmp(&left.strength.match_count))
            .then_with(|| right.strength.total_count.cmp(&left.strength.total_count))
            .then_with(|| {
                right
                    .strength
                    .distinctive_match_count
                    .cmp(&left.strength.distinctive_match_count)
            })
            .then_with(|| right.strength.edit_similarity.cmp(&left.strength.edit_similarity))
            .then_with(|| right.strength.rule_score.cmp(&left.strength.rule_score))
            .then_with(|| right.top_hit_score.total_cmp(&left.top_hit_score))
            .then_with(|| left.group_name.cmp(&right.group_name))
    });

    if outcomes.len() > 1 {
        let best = &outcomes[0];
        let second = &outcomes[1];
        let same_rank = (
            best.ranking_score,
            best.strength.composite_score,
            best.strength.group_edit_score,
            best.strength.exact_rank,
            best.priority,
            best.strength.full_match,
            best.strength.match_count,
            best.strength.total_count,
            best.strength.distinctive_match_count,
            best.strength.edit_similarity,
            best.strength.rule_score,
        ) == (
            second.ranking_score,
            second.strength.composite_score,
            second.strength.group_edit_score,
            second.strength.exact_rank,
            second.priority,
            second.strength.full_match,
            second.strength.match_count,
            second.strength.total_count,
            second.strength.distinctive_match_count,
            second.strength.edit_similarity,
            second.strength.rule_score,
        );
        let different_top = best.candidates.first().map(|candidate| candidate.id.as_str())
            != second.candidates.first().map(|candidate| candidate.id.as_str());
        if same_rank && different_top {
            return Ok(Vec::new());
        }
    }

    Ok(outcomes.remove(0).candidates)
}

pub fn resolve_insurer_hospital(
    search_service: &SearchService,
    req: InsurerHospitalResolveRequest,
) -> anyhow::Result<InsurerHospitalResolveResponse> {
    let insurer_id = text_value(&req.insurer_id);
    if insurer_id.is_empty() {
        bail!("insurer_id is empty");
    }
    let name = text_value(&req.name);
    if name.is_empty() {
        bail!("name is empty");
    }

    let limit = req
        .limit
        .unwrap_or(SearchDomain::InsurerHospital.config().default_limit)
        .min(SearchDomain::InsurerHospital.config().max_limit)
        .max(1);

    let hospital = resolve_hospital_candidates(search_service, &req, limit)?;
    let raw_search = search_insurer_hospitals_inner(
        search_service,
        InsurerHospitalSearchRequest {
            insurer_id: insurer_id.clone(),
            name: name.clone(),
            province: req.province.clone(),
            city: req.city.clone(),
            district: req.district.clone(),
            limit: Some(limit),
        },
        None,
    )?;
    let raw_query_is_strong = should_keep_raw_query_result(&name, &raw_search.candidates);
    let raw_query_is_exact = raw_search
        .candidates
        .first()
        .map(|candidate| query_candidate_strength(&name, candidate).exact_rank <= 1)
        .unwrap_or(false);

    let hospital_alias_context = hospital
        .candidates
        .first()
        .map(|candidate| preferred_context_from_hospital_aliases(search_service, &req, candidate))
        .transpose()?
        .flatten();

    let mut insurer_hospital_candidates = raw_search.candidates.clone();
    if let Some(preferred_context) = hospital_alias_context.as_ref() {
        let alias_candidates = resolve_name_search_candidates(search_service, &req, Some(preferred_context), limit)?;
        let alias_has_primary_strong_match = alias_candidates
            .first()
            .map(|candidate| candidate_has_strong_group_match(&name, Some(preferred_context), candidate, 1))
            .unwrap_or(false);

        insurer_hospital_candidates = if raw_query_is_exact {
            raw_search.candidates
        } else if alias_has_primary_strong_match {
            alias_candidates
        } else if raw_query_is_strong || alias_candidates.is_empty() {
            raw_search.candidates
        } else {
            alias_candidates
        };
    }

    let mut fallback_used = false;
    if insurer_hospital_candidates.is_empty() && hospital.candidates.is_empty() {
        if let Some(doc) = search_service.get_document(
            SearchDomain::InsurerHospital,
            &map_doc_id(&insurer_id, NO_HOSPITAL_CODE),
        )? {
            fallback_used = true;
            insurer_hospital_candidates = vec![filtered_candidate(1.0, doc, INSURER_CANDIDATE_SOURCE_NO_HOSPITAL)];
        }
    }
    apply_main_branch_preference(&name, &mut insurer_hospital_candidates);

    Ok(InsurerHospitalResolveResponse {
        insurer_id: insurer_id.clone(),
        query: name.clone(),
        fallback_used,
        hospital,
        insurer_hospital: InsurerHospitalSearchResponse {
            insurer_id: raw_search.insurer_id,
            query: raw_search.query,
            normalized_query: raw_search.normalized_query,
            candidates: insurer_hospital_candidates,
        },
    })
}

pub fn search_insurer_hospitals(
    search_service: &SearchService,
    req: InsurerHospitalSearchRequest,
) -> anyhow::Result<InsurerHospitalSearchResponse> {
    search_insurer_hospitals_inner(search_service, req, None)
}

pub fn search_insurer_hospitals_by_current_name(
    search_service: &SearchService,
    req: InsurerHospitalCurrentNameSearchRequest,
) -> anyhow::Result<InsurerHospitalSearchResponse> {
    let insurer_id = text_value(&req.insurer_id);
    if insurer_id.is_empty() {
        bail!("insurer_id is empty");
    }
    let name = text_value(&req.name);
    if name.is_empty() {
        bail!("name is empty");
    }

    let limit = CURRENT_NAME_SEARCH_LIMIT
        .min(SearchDomain::InsurerHospital.config().max_limit)
        .max(1);
    let recall_limit = (limit * 5)
        .max(50)
        .min(SearchDomain::InsurerHospital.config().max_limit);
    let query_variants = insurer_name_search_variants(&name);
    let has_distinctive_query = query_variants
        .iter()
        .any(|query| !distinctive_name_search_tokens(query).is_empty());
    if !has_distinctive_query {
        return Ok(InsurerHospitalSearchResponse {
            insurer_id,
            query: name.clone(),
            normalized_query: normalize_query(SearchDomain::InsurerHospital, &name),
            candidates: Vec::new(),
        });
    }

    let mut recalled: HashMap<String, (f32, SearchDocument)> = HashMap::new();
    for query in &query_variants {
        let result = search_service.search_for_agent(
            SearchDomain::InsurerHospital,
            SearchQuery {
                raw_query: query.clone(),
                limit: recall_limit,
            },
        )?;
        for hit in result.hits {
            let standard_hospital_id = payload_text(&hit.document.payload, &["standard_hospital_id"]);
            let standard_hospital_name = payload_text(&hit.document.payload, &["standard_hospital_name"]);
            if !insurer_id_matches(&insurer_id, &hit.document.payload) {
                continue;
            }
            if standard_hospital_id.is_none() || standard_hospital_name.is_none() {
                continue;
            }
            let code = payload_text(&hit.document.payload, &["insurer_hospital_code"]).unwrap_or_default();
            if is_no_hospital_code(&code) {
                continue;
            }
            if !context_matches(req.province.as_deref(), &hit.document.payload, &["pv", "province"]) {
                continue;
            }
            if !context_matches(req.city.as_deref(), &hit.document.payload, &["ct", "city"]) {
                continue;
            }
            if !context_matches(req.district.as_deref(), &hit.document.payload, &["dt", "district"]) {
                continue;
            }

            match recalled.get_mut(&hit.document.id) {
                Some((best_score, best_doc)) => {
                    if hit.score > *best_score {
                        *best_score = hit.score;
                        *best_doc = hit.document;
                    }
                }
                None => {
                    recalled.insert(hit.document.id.clone(), (hit.score, hit.document));
                }
            }
        }
    }

    let mut ranked: Vec<(u8, i32, i32, bool, i32, i32, i32, i32, f32, SearchDocument)> = recalled
        .into_values()
        .filter_map(|(hit_score, doc)| {
            let candidate_names = standard_candidate_name_values(&doc);
            if candidate_names.is_empty() {
                return None;
            }
            let (_tier, rule_score, core_overlap) = candidate_rule_rank_for_names(&query_variants, &candidate_names)?;
            let strength = variant_name_match_strength_for_names(&query_variants, &candidate_names);
            Some((
                strength.exact_rank,
                strength.composite_score,
                strength.group_edit_score,
                strength.full_match,
                strength.match_count,
                strength.total_count,
                rule_score,
                core_overlap,
                hit_score,
                doc,
            ))
        })
        .collect();

    ranked.sort_by(|left, right| {
        left.0
            .cmp(&right.0)
            .then_with(|| right.1.cmp(&left.1))
            .then_with(|| right.2.cmp(&left.2))
            .then_with(|| right.3.cmp(&left.3))
            .then_with(|| right.4.cmp(&left.4))
            .then_with(|| right.5.cmp(&left.5))
            .then_with(|| right.6.cmp(&left.6))
            .then_with(|| right.7.cmp(&left.7))
            .then_with(|| right.8.total_cmp(&left.8))
            .then_with(|| left.9.id.cmp(&right.9.id))
    });

    let gated_exact_rank = ranked
        .iter()
        .map(|(exact_rank, _, _, _, _, _, _, _, _, _)| *exact_rank)
        .find(|exact_rank| *exact_rank <= 2);
    let gated_group_full_match = ranked.iter().any(|(_, _, _, full, _, _, _, _, _, _)| *full);
    let gated_group_match_count = ranked
        .iter()
        .filter(|(exact_rank, _, _, full, _, _, _, _, _, _)| {
            gated_exact_rank.map(|best| *exact_rank == best).unwrap_or(true) && (!gated_group_full_match || *full)
        })
        .map(|(_, _, _, _, count, _, _, _, _, _)| *count)
        .find(|count| *count > 0);
    let gated_group_edit = ranked
        .iter()
        .filter(|(exact_rank, _, _, full, count, _, _, _, _, _)| {
            gated_exact_rank.map(|best| *exact_rank == best).unwrap_or(true)
                && (!gated_group_full_match || *full)
                && gated_group_match_count.map(|best| *count == best).unwrap_or(true)
        })
        .map(|(_, _, group_edit, _, _, _, _, _, _, _)| *group_edit)
        .find(|group_edit| *group_edit > 0);

    let candidates = ranked
        .into_iter()
        .filter(|(exact_rank, _, group_edit, full, count, _, _, _, _, _)| {
            gated_exact_rank.map(|best| *exact_rank == best).unwrap_or(true)
                && (!gated_group_full_match || *full)
                && gated_group_match_count.map(|best| *count == best).unwrap_or(true)
                && gated_group_edit.map(|best| *group_edit == best).unwrap_or(true)
        })
        .take(limit)
        .map(|(_, _, _, _, _, _, _, _, hit_score, doc)| {
            filtered_candidate(hit_score, doc, INSURER_CANDIDATE_SOURCE_STANDARD_NAME_SEARCH)
        })
        .collect();

    Ok(InsurerHospitalSearchResponse {
        insurer_id,
        query: name.clone(),
        normalized_query: normalize_query(SearchDomain::InsurerHospital, &name),
        candidates,
    })
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::{
        admin_light_form, distinctive_name_search_tokens, insurer_candidate_rule_rank, insurer_name_search_variants,
        insurer_search_query_variants, query_candidate_strength, InsurerHospitalSearchCandidate,
        INSURER_CANDIDATE_SOURCE_NAME_SEARCH,
    };
    use crate::search::{document_import::SearchDocument, domain::SearchDomain};

    #[test]
    fn test_admin_light_form_matches_old_and_new_admin_suffixes() {
        assert_eq!(
            admin_light_form("北京市延庆区中医医院"),
            admin_light_form("北京市延庆县中医医院")
        );
    }

    #[test]
    fn test_insurer_search_query_variants_extract_parenthesized_alias() {
        let variants = insurer_search_query_variants("北京中医医院延庆医院（北京市延庆区中医医院）");
        assert!(variants.contains(&"北京中医医院延庆医院（北京市延庆区中医医院）".to_string()));
        assert!(variants.contains(&"北京中医医院延庆医院".to_string()));
        assert!(variants.contains(&"北京市延庆区中医医院".to_string()));
    }

    #[test]
    fn test_insurer_name_search_variants_adds_university_hospital_fallback() {
        let variants = insurer_name_search_variants("南通大学附属医院");
        assert!(variants.contains(&"南通大学医院".to_string()));
    }

    #[test]
    fn test_distinctive_name_search_tokens_ignore_generic_affiliated_hospital_terms() {
        let tokens = distinctive_name_search_tokens("南通大学附属医院");
        assert!(tokens.contains("南通"));
        assert!(!tokens.contains("大学"));
        assert!(!tokens.contains("附属"));
        assert!(!tokens.contains("医院"));
    }

    #[test]
    fn test_insurer_candidate_rule_rank_prefers_admin_light_exact_match() {
        let doc = SearchDocument {
            id: "zj\tZ001".to_string(),
            domain: SearchDomain::InsurerHospital,
            canonical_name: "北京市延庆县中医医院".to_string(),
            aliases: vec!["延庆县中医院".to_string()],
            payload: json!({
                "insurer_hospital_name": "北京市延庆县中医医院",
                "standard_hospital_name": "北京中医医院延庆医院（北京市延庆区中医医院）"
            }),
        };

        let (tier, score, core_overlap) =
            insurer_candidate_rule_rank(&["北京市延庆区中医医院".to_string()], &doc).unwrap();
        assert_eq!(tier, 0);
        assert_eq!(score, 100);
        assert!(core_overlap > 0);
    }

    #[test]
    fn test_insurer_candidate_rule_rank_rejects_generic_only_overlap() {
        let doc = SearchDocument {
            id: "zj\tZ002".to_string(),
            domain: SearchDomain::InsurerHospital,
            canonical_name: "北华大学附属医院".to_string(),
            aliases: vec![],
            payload: json!({
                "insurer_hospital_name": "北华大学附属医院"
            }),
        };

        assert!(insurer_candidate_rule_rank(&["南通大学附属医院".to_string()], &doc,).is_none());
    }

    #[test]
    fn test_query_candidate_strength_prefers_wanshoulu_over_shangdi_for_primary_care_query() {
        let query = "北京市海淀区寿路社区卫生服务中心复兴路社区卫生服务站";
        let expected = InsurerHospitalSearchCandidate {
            id: "zj\tW001".to_string(),
            insurer_hospital_code: "W001".to_string(),
            insurer_hospital_name: "北京市海淀区万寿路社区卫生服务中心(北京市海淀区万寿路医院)".to_string(),
            standard_hospital_id: None,
            standard_hospital_name: None,
            source: INSURER_CANDIDATE_SOURCE_NAME_SEARCH.to_string(),
            score: 0.0,
            payload: json!({}),
        };
        let wrong = InsurerHospitalSearchCandidate {
            id: "zj\tW002".to_string(),
            insurer_hospital_code: "W002".to_string(),
            insurer_hospital_name: "北京市海淀区上地社区卫生服务中心(北京市海淀区东北旺中心卫生院)".to_string(),
            standard_hospital_id: None,
            standard_hospital_name: None,
            source: INSURER_CANDIDATE_SOURCE_NAME_SEARCH.to_string(),
            score: 0.0,
            payload: json!({}),
        };

        let expected_strength = query_candidate_strength(query, &expected);
        let wrong_strength = query_candidate_strength(query, &wrong);
        assert!(expected_strength.group_edit_score > wrong_strength.group_edit_score);
        assert!(expected_strength.composite_score > wrong_strength.composite_score);
    }

    #[test]
    fn test_query_candidate_strength_prefers_zunyi_affiliated_candidate_over_generic_zhuhai_hospital() {
        let query = "遵义医科大学第五附属（珠海）医院";
        let expected = InsurerHospitalSearchCandidate {
            id: "zj\tZH001".to_string(),
            insurer_hospital_code: "ZH001".to_string(),
            insurer_hospital_name: "遵义医学院第五附属(珠海)医院(遵义医学院第五附属医院)".to_string(),
            standard_hospital_id: None,
            standard_hospital_name: None,
            source: INSURER_CANDIDATE_SOURCE_NAME_SEARCH.to_string(),
            score: 0.0,
            payload: json!({}),
        };
        let wrong = InsurerHospitalSearchCandidate {
            id: "zj\tZH002".to_string(),
            insurer_hospital_code: "ZH002".to_string(),
            insurer_hospital_name: "广东省中医院珠海医院".to_string(),
            standard_hospital_id: None,
            standard_hospital_name: None,
            source: INSURER_CANDIDATE_SOURCE_NAME_SEARCH.to_string(),
            score: 0.0,
            payload: json!({}),
        };

        let expected_strength = query_candidate_strength(query, &expected);
        let wrong_strength = query_candidate_strength(query, &wrong);
        assert!(expected_strength.group_edit_score > wrong_strength.group_edit_score);
        assert!(expected_strength.composite_score > wrong_strength.composite_score);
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
    let existing = existing_records(search_service)?;
    let limit = req.limit.unwrap_or(5).max(1);
    let updated_at = now_iso();

    let mut docs_by_id: HashMap<String, SearchDocument> = existing;
    let mut rows_read = 0_u64;
    let mut confirmed = 0_u64;
    let mut unresolved = 0_u64;
    let mut preserved_manual = 0_u64;

    while let Some(row) = stream.next_row()? {
        rows_read += 1;
        let source = build_source_record(row, &req)?;
        let doc_id = map_doc_id(&source.insurer_id, &source.insurer_hospital_code);
        let existing_doc = docs_by_id.get(&doc_id).cloned();

        let doc = if req.preserve_manual
            && existing_doc
                .as_ref()
                .and_then(|doc| payload_text(&doc.payload, &["standard_hospital_id"]))
                .is_some()
        {
            preserved_manual += 1;
            build_document_with_existing_mapping(&source, existing_doc.as_ref().expect("checked above"), &updated_at)
        } else if req.auto_match {
            let response = normalize_hospital(
                search_service,
                HospitalNormalizeRequest {
                    name: source.insurer_hospital_name.clone(),
                    province: (!source.province.is_empty()).then_some(source.province.clone()),
                    city: (!source.city.is_empty()).then_some(source.city.clone()),
                    district: (!source.district.is_empty()).then_some(source.district.clone()),
                    limit: Some(limit),
                },
            )?;
            if auto_confirm(&source, response.candidates.first()) {
                confirmed += 1;
                let standard_id = response
                    .candidates
                    .first()
                    .map(|candidate| candidate.id.clone())
                    .expect("checked above");
                let standard_doc = hospital_doc(search_service, &standard_id)?;
                build_document(&source, Some(&standard_doc), &updated_at)
            } else {
                unresolved += 1;
                build_document(&source, None, &updated_at)
            }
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
