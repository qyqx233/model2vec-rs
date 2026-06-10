use std::collections::{HashMap, HashSet};

use serde_json::Value;

use crate::search::{
    bm25::SearchService,
    document_import::SearchDocument,
    hospital_normalize::{equivalent_name_variants, match_score, normalized_tokens},
    hospital_resolver::{normalize_hospital, HospitalCandidate, HospitalNormalizeRequest, HospitalNormalizeResponse},
};

#[path = "insurer_hospital_map/ids.rs"]
mod ids;
#[path = "insurer_hospital_map/import.rs"]
mod import;
#[path = "insurer_hospital_map/model.rs"]
mod model;
#[path = "insurer_hospital_map/resolve.rs"]
mod resolve;
#[path = "insurer_hospital_map/search_api.rs"]
mod search_api;
#[path = "insurer_hospital_map/store.rs"]
mod store;

use ids::{is_generic_no_hospital_doc_id, map_doc_id, normalize_text, payload_text, text_value};
pub use import::import_from_file;
pub(crate) use model::AcceptState;
pub(crate) use model::LocationMatchLevel;
pub(crate) use model::QueryVariantTier;
pub use model::{
    CreateMissingHospitalRequest, InsurerHospitalAgentSearchRequest, InsurerHospitalAnswerUpsertResponse,
    InsurerHospitalMapImportRequest, InsurerHospitalMapImportResponse, InsurerHospitalMapLookup,
    InsurerHospitalMapRecord, InsurerHospitalResolveRequest, InsurerHospitalResolveResponse,
    InsurerHospitalSearchCandidate, InsurerHospitalSearchRequest, InsurerHospitalSearchResponse,
    InsurerHospitalSingleQuerySearchRequest, ManualConfirmRequest, StandardHospitalMatchRecord,
    UpsertInsurerHospitalAnswerRequest,
};
use model::{PreferredContext, QueryVariant};
pub use resolve::resolve_insurer_hospital;
pub(crate) use search_api::search_insurer_hospitals_single_query_without_rewrite;
pub use search_api::{
    search_insurer_hospitals, search_insurer_hospitals_for_agent, search_insurer_hospitals_single_query,
};
use store::hospital_doc;
pub use store::{create_missing_hospital, lookup, manual_confirm, upsert_insurer_hospital_answer};

pub const NO_HOSPITAL_CODE: &str = "NO_HOSPITAL";
pub const NO_HOSPITAL_NAME: &str = "医院不存在";
pub const INSURER_CANDIDATE_SOURCE_STANDARD_MAPPING: &str = "standard_mapping";
pub const INSURER_CANDIDATE_SOURCE_NAME_SEARCH: &str = "name_search";
pub const INSURER_CANDIDATE_SOURCE_STANDARD_NAME_SEARCH: &str = "standard_name_search";
pub const INSURER_CANDIDATE_SOURCE_NO_HOSPITAL: &str = "no_hospital";
pub const MAX_INSURER_BM25_QUERIES_PER_REQUEST: usize = 4;
const SIMPLE_SEARCH_LIMIT: usize = 20;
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
const GENERIC_NAME_SEARCH_TOKENS: [&str; 18] = [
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
    "门诊",
    "门诊部",
    "中医门诊",
    "中医门诊部",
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
const STANDARD_HOSPITAL_ID_ALIAS_PREFIX: &str = "__std_hid__:";
const LOW_INFORMATION_NAME_MATCH_VARIANTS: [&str; 10] = [
    "人民医院",
    "中医院",
    "中医医院",
    "妇幼保健院",
    "妇幼保健计划生育服务中心",
    "社区卫生服务中心",
    "社区卫生服务站",
    "卫生服务中心",
    "卫生服务站",
    "医院",
];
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
const GROUP_EDIT_GENERIC_PHRASES: [&str; 26] = [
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
    "门诊",
    "门诊部",
    "中医门诊",
    "中医门诊部",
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
const COMPANY_NAME_SUFFIXES: [&str; 5] = ["有限责任公司", "股份有限公司", "有限公司", "有限合伙", "普通合伙"];
const SHORT_ADMIN_PREFIXES: [&str; 34] = [
    "北京",
    "上海",
    "天津",
    "重庆",
    "河北",
    "山西",
    "辽宁",
    "吉林",
    "黑龙江",
    "江苏",
    "浙江",
    "安徽",
    "福建",
    "江西",
    "山东",
    "河南",
    "湖北",
    "湖南",
    "广东",
    "海南",
    "四川",
    "贵州",
    "云南",
    "陕西",
    "甘肃",
    "青海",
    "台湾",
    "内蒙古",
    "广西",
    "西藏",
    "宁夏",
    "新疆",
    "香港",
    "澳门",
];
const RAW_GROUP_EDIT_STRONG_MIN: i32 = 72;
const RAW_GROUP_EDIT_KEEP_MIN: i32 = 70;
const RAW_RULE_SCORE_STRONG_MIN: i32 = 75;
const RAW_RULE_SCORE_SINGLE_MIN: i32 = 90;
const RAW_COMPOSITE_STRONG_MIN: i32 = 420;
const RAW_COMPOSITE_SINGLE_MIN: i32 = 430;
const RAW_MATCH_COUNT_MIN: i32 = 3;
const RAW_CLEAR_LEAD_MIN: i32 = 80;

fn insurer_id_matches(input: &str, payload: &Value) -> bool {
    payload_text(payload, &["insurer_id"])
        .map(|value| value == input)
        .unwrap_or(false)
}

fn normalized_values_equal(left: &str, right: &str) -> bool {
    normalize_text(left) == normalize_text(right)
}

fn normalized_or_admin_light_equal(left: &str, right: &str) -> bool {
    normalized_values_equal(left, right) || admin_light_form(left) == admin_light_form(right)
}

fn input_payload_field_matches(input: Option<&str>, payload: &Value, keys: &[&str]) -> Option<bool> {
    let input = input.map(str::trim).filter(|value| !value.is_empty())?;
    let payload_value = payload_text(payload, keys)?;
    Some(normalized_or_admin_light_equal(input, &payload_value))
}

pub(crate) fn request_location_match_level(
    province: Option<&str>,
    city: Option<&str>,
    district: Option<&str>,
    payload: &Value,
) -> LocationMatchLevel {
    let province_match = input_payload_field_matches(province, payload, &["pv", "province"]);
    let city_match = input_payload_field_matches(city, payload, &["ct", "city"]);
    let district_match = input_payload_field_matches(district, payload, &["dt", "district"]);

    if matches!(province_match, Some(false))
        || matches!(city_match, Some(false))
        || matches!(district_match, Some(false))
    {
        return LocationMatchLevel::Conflict;
    }
    if matches!(district_match, Some(true)) {
        return LocationMatchLevel::ExactDistrict;
    }
    if matches!(city_match, Some(true)) {
        return LocationMatchLevel::ExactCity;
    }
    if matches!(province_match, Some(true)) {
        return LocationMatchLevel::ProvinceOnly;
    }

    LocationMatchLevel::Unknown
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct QueryEmbeddedLocation {
    pub(crate) province: Option<String>,
    pub(crate) city: Option<String>,
    pub(crate) district: Option<String>,
}

const FULL_PROVINCE_NAMES: [(&str, &str); 34] = [
    ("北京市", "北京市"),
    ("上海市", "上海市"),
    ("天津市", "天津市"),
    ("重庆市", "重庆市"),
    ("河北省", "河北省"),
    ("山西省", "山西省"),
    ("辽宁省", "辽宁省"),
    ("吉林省", "吉林省"),
    ("黑龙江省", "黑龙江省"),
    ("江苏省", "江苏省"),
    ("浙江省", "浙江省"),
    ("安徽省", "安徽省"),
    ("福建省", "福建省"),
    ("江西省", "江西省"),
    ("山东省", "山东省"),
    ("河南省", "河南省"),
    ("湖北省", "湖北省"),
    ("湖南省", "湖南省"),
    ("广东省", "广东省"),
    ("海南省", "海南省"),
    ("四川省", "四川省"),
    ("贵州省", "贵州省"),
    ("云南省", "云南省"),
    ("陕西省", "陕西省"),
    ("甘肃省", "甘肃省"),
    ("青海省", "青海省"),
    ("台湾省", "台湾省"),
    ("内蒙古自治区", "内蒙古自治区"),
    ("广西壮族自治区", "广西壮族自治区"),
    ("西藏自治区", "西藏自治区"),
    ("宁夏回族自治区", "宁夏回族自治区"),
    ("新疆维吾尔自治区", "新疆维吾尔自治区"),
    ("香港特别行政区", "香港特别行政区"),
    ("澳门特别行政区", "澳门特别行政区"),
];

fn short_province_full_name(short: &str) -> Option<&'static str> {
    match short {
        "北京" => Some("北京市"),
        "上海" => Some("上海市"),
        "天津" => Some("天津市"),
        "重庆" => Some("重庆市"),
        "河北" => Some("河北省"),
        "山西" => Some("山西省"),
        "辽宁" => Some("辽宁省"),
        "吉林" => Some("吉林省"),
        "黑龙江" => Some("黑龙江省"),
        "江苏" => Some("江苏省"),
        "浙江" => Some("浙江省"),
        "安徽" => Some("安徽省"),
        "福建" => Some("福建省"),
        "江西" => Some("江西省"),
        "山东" => Some("山东省"),
        "河南" => Some("河南省"),
        "湖北" => Some("湖北省"),
        "湖南" => Some("湖南省"),
        "广东" => Some("广东省"),
        "海南" => Some("海南省"),
        "四川" => Some("四川省"),
        "贵州" => Some("贵州省"),
        "云南" => Some("云南省"),
        "陕西" => Some("陕西省"),
        "甘肃" => Some("甘肃省"),
        "青海" => Some("青海省"),
        "台湾" => Some("台湾省"),
        "内蒙古" => Some("内蒙古自治区"),
        "广西" => Some("广西壮族自治区"),
        "西藏" => Some("西藏自治区"),
        "宁夏" => Some("宁夏回族自治区"),
        "新疆" => Some("新疆维吾尔自治区"),
        "香港" => Some("香港特别行政区"),
        "澳门" => Some("澳门特别行政区"),
        _ => None,
    }
}

fn take_leading_admin_segment(value: &str, suffixes: &[&str]) -> Option<(String, String)> {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        return None;
    }
    let mut ends = trimmed
        .char_indices()
        .map(|(idx, ch)| idx + ch.len_utf8())
        .collect::<Vec<_>>();
    if *ends.last().unwrap_or(&0) != trimmed.len() {
        ends.push(trimmed.len());
    }
    for end in ends {
        let prefix = trimmed[..end].trim();
        if prefix.is_empty() {
            continue;
        }
        if suffixes.iter().any(|suffix| prefix.ends_with(suffix)) {
            let rest = trimmed[end..].trim().to_string();
            return Some((prefix.to_string(), rest));
        }
    }
    None
}

pub(crate) fn query_embedded_location(query: &str) -> QueryEmbeddedLocation {
    let mut current = query.trim().to_string();
    let mut location = QueryEmbeddedLocation::default();

    for (full, canonical) in FULL_PROVINCE_NAMES {
        if let Some(rest) = current.strip_prefix(full) {
            location.province = Some(canonical.to_string());
            current = rest.trim().to_string();
            if matches!(canonical, "北京市" | "上海市" | "天津市" | "重庆市") {
                location.city = Some(canonical.to_string());
            }
            break;
        }
    }

    if location.province.is_none() {
        for short in SHORT_ADMIN_PREFIXES {
            if let Some(rest) = current.strip_prefix(short) {
                if let Some(full) = short_province_full_name(short) {
                    location.province = Some(full.to_string());
                    current = rest.trim().to_string();
                    if matches!(full, "北京市" | "上海市" | "天津市" | "重庆市") {
                        location.city = Some(full.to_string());
                    }
                    break;
                }
            }
        }
    }

    if location.city.is_none() {
        if let Some((city, rest)) = take_leading_admin_segment(&current, &["市", "州", "地区", "盟"]) {
            location.city = Some(city);
            current = rest;
        }
    }

    if let Some((district, _rest)) =
        take_leading_admin_segment(&current, &["新区", "街道", "区", "县", "旗", "镇", "乡"])
    {
        location.district = Some(district);
    }

    location
}

pub(crate) fn query_embedded_location_match_level(query: &str, payload: &Value) -> LocationMatchLevel {
    let location = query_embedded_location(query);
    request_location_match_level(
        location.province.as_deref(),
        location.city.as_deref(),
        location.district.as_deref(),
        payload,
    )
}

pub(crate) fn filtered_candidate(hit_score: f32, doc: SearchDocument, source: &str) -> InsurerHospitalSearchCandidate {
    filtered_candidate_with_search_service(None, hit_score, doc, source)
}

fn filtered_candidate_with_search_service(
    _search_service: Option<&SearchService>,
    doc_hit_score: f32,
    doc: SearchDocument,
    source: &str,
) -> InsurerHospitalSearchCandidate {
    let canonical_code = canonical_code_from_doc(&doc);
    let standard_hospital_name = standard_hospital_name_from_doc(&doc);
    let standard_hospital_id = standard_hospital_id_from_doc(&doc);
    InsurerHospitalSearchCandidate {
        canonical_code: canonical_code.clone(),
        insurer_hospital_code: canonical_code,
        insurer_hospital_name: doc.canonical_name.clone(),
        standard_hospital_id,
        standard_hospital_name,
        id: doc.id,
        source: source.to_string(),
        score: doc_hit_score,
        payload: doc.payload,
    }
}

pub(crate) fn canonical_code_from_doc(doc: &SearchDocument) -> String {
    payload_text(&doc.payload, &["insurer_hospital_code"])
        .or_else(|| ids::split_doc_id(&doc.id).map(|(_, code)| code))
        .unwrap_or_default()
}

pub(crate) fn is_generic_no_hospital_document(doc: &SearchDocument) -> bool {
    is_generic_no_hospital_doc_id(&doc.id)
}

fn standard_hospital_name_from_doc(doc: &SearchDocument) -> Option<String> {
    payload_text(&doc.payload, &["standard_hospital_name"])
}

fn standard_hospital_id_from_doc(doc: &SearchDocument) -> Option<String> {
    payload_text(&doc.payload, &["standard_hospital_id"])
}

fn candidate_matches_hospital_canonical_identity(
    candidate: &InsurerHospitalSearchCandidate,
    hospital_doc: &SearchDocument,
) -> bool {
    !hospital_doc.canonical_name.trim().is_empty()
        && candidate_matches_hospital_name(candidate, &hospital_doc.canonical_name)
}

fn hospital_identity_name_values(hospital_doc: &SearchDocument) -> Vec<String> {
    let mut values = Vec::new();
    for raw_name in
        std::iter::once(hospital_doc.canonical_name.as_str()).chain(hospital_doc.aliases.iter().map(String::as_str))
    {
        push_unique_query(&mut values, raw_name);
        let (outer, inners) = parenthesized_query_parts(raw_name);
        if !outer.is_empty() {
            push_unique_query(&mut values, &outer);
        }
        for inner in inners {
            for chunk in split_query_chunks(&inner) {
                if is_complete_hospital_name(&chunk) {
                    push_unique_query(&mut values, &chunk);
                }
            }
        }
    }
    values
}

fn hospital_branch_conflict_names(hospital_doc: &SearchDocument) -> Vec<String> {
    let mut values = Vec::new();
    for raw_name in
        std::iter::once(hospital_doc.canonical_name.as_str()).chain(hospital_doc.aliases.iter().map(String::as_str))
    {
        let (outer, inners) = parenthesized_query_parts(raw_name);
        let complete_inner_names = inners
            .into_iter()
            .flat_map(|inner| split_query_chunks(&inner).into_iter())
            .filter(|chunk| is_complete_hospital_name(chunk))
            .collect::<Vec<_>>();
        if !outer.is_empty() && !complete_inner_names.is_empty() {
            push_unique_query(&mut values, &outer);
            for inner_name in complete_inner_names {
                push_unique_query(&mut values, &inner_name);
            }
            continue;
        }

        push_unique_query(&mut values, raw_name);
    }
    values
}

fn candidate_matches_hospital_name(candidate: &InsurerHospitalSearchCandidate, hospital_name: &str) -> bool {
    let strength = query_candidate_strength(hospital_name, candidate);
    strength.exact_rank <= 1
        || candidate_name_values_from_result(candidate)
            .into_iter()
            .any(|candidate_name| is_absolutely_safe_hospital_conversion(candidate_name, hospital_name))
}

fn candidate_hospital_location_match_level(
    candidate: &InsurerHospitalSearchCandidate,
    hospital_doc: &SearchDocument,
) -> LocationMatchLevel {
    request_location_match_level(
        payload_text(&hospital_doc.payload, &["pv", "province"]).as_deref(),
        payload_text(&hospital_doc.payload, &["ct", "city"]).as_deref(),
        payload_text(&hospital_doc.payload, &["dt", "district"]).as_deref(),
        &candidate.payload,
    )
}

fn candidate_has_hospital_ordinal_conflict(
    candidate: &InsurerHospitalSearchCandidate,
    hospital_doc: &SearchDocument,
) -> bool {
    let candidate_names = candidate_name_values_from_result(candidate);
    std::iter::once(hospital_doc.canonical_name.as_str())
        .chain(hospital_doc.aliases.iter().map(String::as_str))
        .filter(|name| !name.trim().is_empty())
        .any(|hospital_name| has_explicit_ordinal_conflict(hospital_name, &candidate_names))
}

fn candidate_has_hospital_branch_conflict(
    candidate: &InsurerHospitalSearchCandidate,
    hospital_doc: &SearchDocument,
) -> bool {
    let candidate_names = candidate_name_values_from_result(candidate);
    hospital_branch_conflict_names(hospital_doc)
        .iter()
        .map(String::as_str)
        .filter(|name| !name.trim().is_empty())
        .any(|hospital_name| {
            candidate_names
                .iter()
                .any(|candidate_name| has_branch_conversion_risk(hospital_name, candidate_name))
        })
}

fn candidate_has_hospital_structure_match(
    candidate: &InsurerHospitalSearchCandidate,
    hospital_doc: &SearchDocument,
) -> bool {
    hospital_identity_name_values(hospital_doc)
        .iter()
        .map(String::as_str)
        .filter(|name| !name.trim().is_empty())
        .any(|hospital_name| query_candidate_strength(hospital_name, candidate).match_count >= 1)
}

fn candidate_matches_hospital_identity(
    candidate: &InsurerHospitalSearchCandidate,
    hospital_doc: &SearchDocument,
) -> bool {
    let direct_name_match = hospital_identity_name_values(hospital_doc)
        .iter()
        .map(String::as_str)
        .filter(|name| !name.trim().is_empty())
        .any(|hospital_name| candidate_matches_hospital_name(candidate, hospital_name));
    if direct_name_match {
        return true;
    }

    if candidate_has_hospital_ordinal_conflict(candidate, hospital_doc)
        || candidate_has_hospital_branch_conflict(candidate, hospital_doc)
    {
        return false;
    }

    let location_match_level = candidate_hospital_location_match_level(candidate, hospital_doc);
    location_match_level >= LocationMatchLevel::ExactCity
        && candidate_has_hospital_structure_match(candidate, hospital_doc)
}

fn insurer_candidate_location_conflicts_with_hospital(
    candidate: &InsurerHospitalSearchCandidate,
    hospital_doc: &SearchDocument,
) -> bool {
    [
        (&["pv", "province"][..], &["pv", "province"][..]),
        (&["ct", "city"][..], &["ct", "city"][..]),
        (&["dt", "district"][..], &["dt", "district"][..]),
    ]
    .into_iter()
    .any(|(candidate_keys, hospital_keys)| {
        let candidate_value = payload_text(&candidate.payload, candidate_keys);
        let hospital_value = payload_text(&hospital_doc.payload, hospital_keys);
        match (candidate_value, hospital_value) {
            (Some(candidate_value), Some(hospital_value)) => {
                normalize_text(&candidate_value) != normalize_text(&hospital_value)
            }
            _ => false,
        }
    })
}

fn should_prefer_raw_candidate_over_resolved_hospital(
    query: &str,
    raw_candidate: &InsurerHospitalSearchCandidate,
    hospital_doc: &SearchDocument,
) -> bool {
    is_strong_raw_query_match(query, raw_candidate)
        && !candidate_matches_hospital_canonical_identity(raw_candidate, hospital_doc)
        && insurer_candidate_location_conflicts_with_hospital(raw_candidate, hospital_doc)
}

fn enrich_resolved_candidates_with_hospital_identity(
    candidates: &mut [InsurerHospitalSearchCandidate],
    hospital_doc: &SearchDocument,
) {
    for candidate in candidates {
        if !candidate_matches_hospital_identity(candidate, hospital_doc) {
            continue;
        }

        let standard_hospital_id = candidate
            .standard_hospital_id
            .get_or_insert_with(|| hospital_doc.id.clone())
            .clone();
        let standard_hospital_name = candidate
            .standard_hospital_name
            .get_or_insert_with(|| hospital_doc.canonical_name.clone())
            .clone();

        if let Value::Object(payload) = &mut candidate.payload {
            payload.insert("standard_hospital_id".to_string(), Value::String(standard_hospital_id));
            payload.insert(
                "standard_hospital_name".to_string(),
                Value::String(standard_hospital_name),
            );
        }
    }
}

fn push_unique_query(values: &mut Vec<String>, value: &str) {
    let trimmed = value.trim();
    if trimmed.is_empty() || values.iter().any(|existing| existing == trimmed) {
        return;
    }
    values.push(trimmed.to_string());
}

fn push_query_variant(values: &mut Vec<QueryVariant>, value: &str, tier: QueryVariantTier) {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        return;
    }
    if let Some(existing) = values.iter_mut().find(|variant| variant.value == trimmed) {
        if tier > existing.tier {
            existing.tier = tier;
        }
        return;
    }
    values.push(QueryVariant {
        value: trimmed.to_string(),
        tier,
    });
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
    if trimmed.contains("中医门诊部") {
        push_unique_query(values, &trimmed.replace("中医门诊部", "中医医院"));

        if let Some(prefix) = trimmed.strip_suffix("中医门诊部") {
            let normalized_prefix = prefix.trim_end();
            if let Some(stripped_prefix) = normalized_prefix.strip_suffix(['区', '县', '市']) {
                let stripped_prefix = stripped_prefix.trim_end();
                if stripped_prefix.chars().count() >= 2 {
                    push_unique_query(values, &format!("{stripped_prefix}中医门诊部"));
                    push_unique_query(values, &format!("{stripped_prefix}中医医院"));
                }
            }
        }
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
        for prefix in SHORT_ADMIN_PREFIXES {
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

fn is_branch_detail_like(value: &str) -> bool {
    let normalized = normalize_text(value);
    BRANCH_NAME_SUFFIXES
        .iter()
        .map(|suffix| normalize_text(suffix))
        .any(|suffix| normalized == suffix || normalized.ends_with(&suffix))
}

fn has_branch_conversion_risk(left: &str, right: &str) -> bool {
    let left_normalized = normalize_text(left);
    let right_normalized = normalize_text(right);
    if left_normalized == right_normalized {
        return false;
    }

    let left_base = branch_base_name(left);
    let right_base = branch_base_name(right);
    if left_base == right_base && (branch_detail_name(left).is_some() || branch_detail_name(right).is_some()) {
        return true;
    }

    [left, right].into_iter().any(|value| {
        split_trailing_parenthesized_segment(&normalize_text(value))
            .map(|(outer, inner)| !outer.is_empty() && is_branch_detail_like(&inner))
            .unwrap_or(false)
    })
}

fn safe_hospital_conversion_forms(value: &str) -> HashSet<String> {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        return HashSet::new();
    }

    let mut forms = HashSet::new();
    forms.insert(normalize_text(trimmed));

    let admin_light = admin_light_form(trimmed);
    if !admin_light.is_empty() {
        forms.insert(normalize_text(&admin_light));
    }

    let (outer, inners) = parenthesized_query_parts(trimmed);
    if !outer.is_empty() {
        forms.insert(normalize_text(&outer));
        let outer_admin_light = admin_light_form(&outer);
        if !outer_admin_light.is_empty() {
            forms.insert(normalize_text(&outer_admin_light));
        }
    }

    for inner in inners {
        for chunk in split_query_chunks(&inner) {
            if is_complete_hospital_name(&chunk) {
                forms.insert(normalize_text(&chunk));
                let chunk_admin_light = admin_light_form(&chunk);
                if !chunk_admin_light.is_empty() {
                    forms.insert(normalize_text(&chunk_admin_light));
                }
            }
        }
    }

    for variant in equivalent_name_variants(trimmed) {
        forms.insert(normalize_text(&variant));
    }
    if !outer.is_empty() {
        for variant in equivalent_name_variants(&outer) {
            forms.insert(normalize_text(&variant));
        }
    }

    forms
}

pub fn is_absolutely_safe_hospital_conversion(left: &str, right: &str) -> bool {
    let left = left.trim();
    let right = right.trim();
    if left.is_empty() || right.is_empty() {
        return false;
    }
    if has_explicit_ordinal_conflict(left, &[right]) {
        return false;
    }
    if has_branch_conversion_risk(left, right) {
        return false;
    }

    let left_forms = safe_hospital_conversion_forms(left);
    let right_forms = safe_hospital_conversion_forms(right);
    !left_forms.is_empty() && left_forms.iter().any(|form| right_forms.contains(form))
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
        for equivalent in equivalent_name_variants(&base) {
            push_unique_query(&mut variants, &equivalent);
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

fn insurer_search_query_variants_with_context_tiered(
    name: &str,
    preferred_context: Option<&PreferredContext>,
) -> Vec<QueryVariant> {
    let mut variants = Vec::new();

    for variant in insurer_search_query_variants(name) {
        let tier = if normalized_values_equal(&variant, name)
            || admin_light_form(&variant) == admin_light_form(name)
            || is_absolutely_safe_hospital_conversion(&variant, name)
        {
            QueryVariantTier::Strong
        } else if is_low_information_name_match_variant(&variant) {
            QueryVariantTier::Weak
        } else {
            QueryVariantTier::Medium
        };
        push_query_variant(&mut variants, &variant, tier);
    }

    let expanded = variants.clone();
    for variant in expanded {
        for narrowed in insurer_name_search_variants(&variant.value) {
            let tier = if normalized_values_equal(&narrowed, name) || is_low_information_name_match_variant(&narrowed) {
                if is_low_information_name_match_variant(&narrowed) {
                    QueryVariantTier::Weak
                } else {
                    QueryVariantTier::Strong
                }
            } else {
                QueryVariantTier::Medium
            };
            push_query_variant(&mut variants, &narrowed, tier);
        }
    }

    if let Some(preferred_context) = preferred_context {
        for extra_query in &preferred_context.primary_queries {
            for variant in insurer_name_search_variants(extra_query) {
                let tier = if is_low_information_name_match_variant(&variant) {
                    QueryVariantTier::Weak
                } else {
                    QueryVariantTier::Strong
                };
                push_query_variant(&mut variants, &variant, tier);
            }
        }
        for extra_query in &preferred_context.secondary_queries {
            for variant in insurer_name_search_variants(extra_query) {
                let tier = if is_low_information_name_match_variant(&variant) {
                    QueryVariantTier::Weak
                } else {
                    QueryVariantTier::Medium
                };
                push_query_variant(&mut variants, &variant, tier);
            }
        }
    }

    variants
}

fn candidate_name_values(doc: &SearchDocument) -> Vec<String> {
    let mut values = Vec::new();
    for value in insurer_name_search_variants(&doc.canonical_name) {
        push_unique_query(&mut values, &value);
    }
    for alias in &doc.aliases {
        if alias.starts_with(STANDARD_HOSPITAL_ID_ALIAS_PREFIX) {
            continue;
        }
        for value in insurer_name_search_variants(alias) {
            push_unique_query(&mut values, &value);
        }
    }
    values
}

#[cfg(test)]
fn insurer_result_display_name(doc: &SearchDocument) -> String {
    doc.canonical_name.clone()
}

#[cfg(test)]
fn compare_insurer_result_docs_for_query(
    query: &str,
    left: &SearchDocument,
    right: &SearchDocument,
) -> std::cmp::Ordering {
    let left_name = insurer_result_display_name(left);
    let right_name = insurer_result_display_name(right);
    let left_exact_rank = name_match_strength(query, &[left_name.as_str()]).exact_rank;
    let right_exact_rank = name_match_strength(query, &[right_name.as_str()]).exact_rank;
    let left_branch_like = is_branch_like_name(&left_name);
    let right_branch_like = is_branch_like_name(&right_name);
    let left_parenthesized = left_name.contains('(') || left_name.contains('（');
    let right_parenthesized = right_name.contains('(') || right_name.contains('（');
    let left_length = normalize_text(&left_name).chars().count();
    let right_length = normalize_text(&right_name).chars().count();

    left_exact_rank
        .cmp(&right_exact_rank)
        .then_with(|| left_branch_like.cmp(&right_branch_like))
        .then_with(|| left_parenthesized.cmp(&right_parenthesized))
        .then_with(|| left_length.cmp(&right_length))
        .then_with(|| left_name.cmp(&right_name))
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

fn has_admin_anchor(query: &str) -> bool {
    query.contains('省')
        || query.contains('市')
        || query.contains('区')
        || query.contains('县')
        || query.contains('州')
        || query.contains('旗')
}

fn has_strong_name_structure(query: &str) -> bool {
    query.contains("附属")
        || query.contains("大学")
        || query.contains("医学院")
        || !extract_explicit_ordinals(query).is_empty()
}

fn is_low_information_name_match_variant(query: &str) -> bool {
    let normalized = normalize_text(query);
    if LOW_INFORMATION_NAME_MATCH_VARIANTS.contains(&normalized.as_str()) {
        return true;
    }

    if has_admin_anchor(query) || has_strong_name_structure(query) {
        return false;
    }

    let group_count = match_group_tokens(query).len();
    let distinctive_count = distinctive_name_search_tokens(query).len();
    group_count < 2 && distinctive_count < 2
}

fn strip_company_name_suffix(name: &str) -> Option<String> {
    let trimmed = name.trim();
    for suffix in COMPANY_NAME_SUFFIXES {
        if let Some(stem) = trimmed.strip_suffix(suffix) {
            let stripped = stem.trim();
            if !stripped.is_empty() {
                return Some(stripped.to_string());
            }
        }
    }
    None
}

fn ranking_name_match_queries(queries: &[String]) -> Vec<String> {
    let mut expanded = Vec::new();

    let mut push_variant = |value: String| {
        if !expanded.iter().any(|existing| existing == &value) {
            expanded.push(value);
        }
    };

    for query in queries {
        push_variant(query.clone());
        for stripped in strip_leading_admin_segments(query) {
            push_variant(stripped);
        }
        if let Some(stripped) = strip_company_name_suffix(query) {
            push_variant(stripped.clone());
            for admin_stripped in strip_leading_admin_segments(&stripped) {
                push_variant(admin_stripped);
            }
        }
    }

    let filtered = expanded
        .iter()
        .filter(|query| !is_low_information_name_match_variant(query))
        .cloned()
        .collect::<Vec<_>>();
    if filtered.is_empty() {
        expanded
    } else {
        filtered
    }
}

pub(crate) fn fuzzy_ranking_name_match_queries(queries: &[String]) -> Vec<String> {
    let mut fuzzy = Vec::new();

    for query in ranking_name_match_queries(queries) {
        let (outer, _) = parenthesized_query_parts(&query);
        let candidate = if !outer.is_empty() && outer != query.trim() {
            outer
        } else {
            query
        };

        if !candidate.trim().is_empty() && !fuzzy.iter().any(|existing| existing == &candidate) {
            fuzzy.push(candidate);
        }
    }

    if fuzzy.is_empty() {
        ranking_name_match_queries(queries)
    } else {
        fuzzy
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

fn preferred_context_from_hospital_top1(
    search_service: &SearchService,
    req: &InsurerHospitalResolveRequest,
    candidate: &HospitalCandidate,
) -> anyhow::Result<Option<PreferredContext>> {
    let hospital_doc = hospital_doc(search_service, &candidate.id)?;
    let mut primary_queries = Vec::new();
    push_unique_query(&mut primary_queries, &hospital_doc.canonical_name);

    for alias in &hospital_doc.aliases {
        push_unique_query(&mut primary_queries, alias);
    }
    push_unique_query(&mut primary_queries, &req.name);

    if primary_queries.is_empty() {
        return Ok(None);
    }

    let preferred_name = if hospital_doc.canonical_name.trim().is_empty() {
        req.name.clone()
    } else {
        hospital_doc.canonical_name.clone()
    };
    let preferred_district = payload_location_group(&hospital_doc.payload, &["dt", "district"]);
    let preferred_locations = payload_location_groups(&hospital_doc.payload);
    let mut preferred_groups = Vec::new();
    for value in
        std::iter::once(hospital_doc.canonical_name.as_str()).chain(hospital_doc.aliases.iter().map(String::as_str))
    {
        for group in match_group_tokens(value) {
            push_unique_group(&mut preferred_groups, group);
        }
    }

    Ok(Some(PreferredContext {
        preferred_name,
        preferred_district,
        preferred_locations,
        preferred_groups,
        primary_queries,
        ..PreferredContext::default()
    }))
}

fn is_generic_only_hospital_query(query: &str) -> bool {
    const GENERIC_ONLY_HOSPITAL_QUERIES: [&str; 8] = [
        "卫生服务中心",
        "卫生服务站",
        "社区卫生服务中心",
        "社区卫生服务站",
        "人民医院",
        "中医院",
        "中医医院",
        "医院",
    ];

    has_hospital_like_tail(query)
        && (distinctive_name_search_tokens(query).is_empty()
            || GENERIC_ONLY_HOSPITAL_QUERIES
                .iter()
                .any(|value| normalized_values_equal(query, value)))
}

fn classify_resolve_hospital_query_variant(name: &str, variant: &str) -> QueryVariantTier {
    if normalized_values_equal(name, variant)
        || admin_light_form(name) == admin_light_form(variant)
        || is_absolutely_safe_hospital_conversion(name, variant)
    {
        return QueryVariantTier::Strong;
    }

    if match_score(name, variant) >= 75 {
        QueryVariantTier::Medium
    } else {
        QueryVariantTier::Weak
    }
}

fn resolve_hospital_query_variants(name: &str) -> Vec<QueryVariant> {
    let mut variants = Vec::new();
    push_query_variant(&mut variants, name, QueryVariantTier::Strong);

    for variant in insurer_search_query_variants(name) {
        if !has_hospital_like_tail(&variant) {
            continue;
        }
        if is_generic_only_hospital_query(&variant) && !normalized_values_equal(&variant, name) {
            continue;
        }
        let tier = classify_resolve_hospital_query_variant(name, &variant);
        push_query_variant(&mut variants, &variant, tier);
    }

    variants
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
    let variants = resolve_hospital_query_variants(&req.name);
    for tier in [QueryVariantTier::Strong, QueryVariantTier::Medium] {
        for variant in variants
            .iter()
            .filter(|variant| variant.tier == tier && variant.value != req.name)
        {
            let response = normalize_hospital(
                search_service,
                HospitalNormalizeRequest {
                    name: variant.value.clone(),
                    province: req.province.clone(),
                    city: req.city.clone(),
                    district: req.district.clone(),
                    limit: Some(limit),
                },
            )?;
            if std::ptr::eq(better_hospital_response(&best, &response), &response) {
                best = response;
            }
            if best
                .candidates
                .first()
                .map(|candidate| candidate.confidence >= 0.9)
                .unwrap_or(false)
            {
                return Ok(best);
            }
        }
    }

    Ok(best)
}

fn classify_insurer_candidate_name_match(
    queries: &[String],
    doc: &SearchDocument,
) -> Option<InsurerCandidateNameMatchBucket> {
    let ranking_queries = ranking_name_match_queries(queries);
    let core_overlap = insurer_candidate_core_overlap(&ranking_queries, doc)?;
    let candidate_names = candidate_name_values(doc);

    for query in &ranking_queries {
        let normalized_query = normalize_text(query);
        if candidate_names
            .iter()
            .any(|name| normalize_text(name) == normalized_query)
        {
            return Some(InsurerCandidateNameMatchBucket {
                tier: 0,
                rule_score: 100,
                core_overlap,
            });
        }
    }

    for query in &ranking_queries {
        let query_form = admin_light_form(query);
        if query_form.is_empty() {
            continue;
        }
        if candidate_names.iter().any(|name| admin_light_form(name) == query_form) {
            return Some(InsurerCandidateNameMatchBucket {
                tier: 1,
                rule_score: 90,
                core_overlap,
            });
        }
    }

    let mut best = 0;
    for query in &ranking_queries {
        for candidate_name in &candidate_names {
            best = best.max(match_score(query, candidate_name));
        }
    }
    if best > 0 {
        return Some(InsurerCandidateNameMatchBucket {
            tier: 2,
            rule_score: best,
            core_overlap,
        });
    }

    Some(InsurerCandidateNameMatchBucket {
        tier: 3,
        rule_score: 0,
        core_overlap,
    })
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

fn candidate_name_values_from_result(candidate: &InsurerHospitalSearchCandidate) -> Vec<&str> {
    let mut values = vec![candidate.insurer_hospital_name.as_str()];
    if let Some(standard_name) = candidate.standard_hospital_name.as_deref() {
        if !standard_name.trim().is_empty() {
            values.push(standard_name);
        }
    }
    values
}

fn chinese_ordinal_digit_value(ch: char) -> Option<u32> {
    match ch {
        '一' => Some(1),
        '二' => Some(2),
        '三' => Some(3),
        '四' => Some(4),
        '五' => Some(5),
        '六' => Some(6),
        '七' => Some(7),
        '八' => Some(8),
        '九' => Some(9),
        '十' => Some(10),
        _ => None,
    }
}

fn parse_explicit_ordinal_number(chars: &[char], start: usize) -> Option<(u32, usize)> {
    if start >= chars.len() {
        return None;
    }

    let mut end = start;
    while end < chars.len() && (chars[end].is_ascii_digit() || chinese_ordinal_digit_value(chars[end]).is_some()) {
        end += 1;
    }
    if end == start {
        return None;
    }

    let raw: String = chars[start..end].iter().collect();
    if raw.chars().all(|ch| ch.is_ascii_digit()) {
        let value = raw.parse::<u32>().ok()?;
        return Some((value, end));
    }

    let numerals = raw.chars().collect::<Vec<_>>();
    let value = match numerals.as_slice() {
        ['十'] => 10,
        ['十', ones] => 10 + chinese_ordinal_digit_value(*ones)?,
        [tens, '十'] => chinese_ordinal_digit_value(*tens)? * 10,
        [tens, '十', ones] => chinese_ordinal_digit_value(*tens)? * 10 + chinese_ordinal_digit_value(*ones)?,
        [single] => chinese_ordinal_digit_value(*single)?,
        _ => return None,
    };

    Some((value, end))
}

fn has_explicit_ordinal_hospital_suffix(chars: &[char], start: usize) -> bool {
    let rest = chars[start..].iter().collect::<String>();
    rest.starts_with("人民医院") || rest.starts_with("附属医院") || rest.starts_with("医院") || rest.starts_with('院')
}

fn extract_explicit_ordinals(value: &str) -> HashSet<u32> {
    let normalized = normalize_text(value);
    let chars = normalized.chars().collect::<Vec<_>>();
    let mut ordinals = HashSet::new();

    for idx in 0..chars.len() {
        if chars[idx] == '第' {
            if let Some((ordinal, end)) = parse_explicit_ordinal_number(&chars, idx + 1) {
                if has_explicit_ordinal_hospital_suffix(&chars, end) {
                    ordinals.insert(ordinal);
                }
            }
        }

        if idx + 1 < chars.len() && chars[idx] == '附' && chars[idx + 1] == '属' {
            if let Some((ordinal, end)) = parse_explicit_ordinal_number(&chars, idx + 2) {
                if has_explicit_ordinal_hospital_suffix(&chars, end) {
                    ordinals.insert(ordinal);
                }
            }
        }

        let starts_bare_ordinal = idx == 0 || chars[idx - 1] == '市';
        if starts_bare_ordinal {
            if let Some((ordinal, end)) = parse_explicit_ordinal_number(&chars, idx) {
                if has_explicit_ordinal_hospital_suffix(&chars, end) {
                    ordinals.insert(ordinal);
                }
            }
        }
    }

    ordinals
}

fn has_explicit_ordinal_conflict(query: &str, candidate_names: &[&str]) -> bool {
    let query_ordinals = extract_explicit_ordinals(query);
    if query_ordinals.is_empty() {
        return false;
    }

    let candidate_ordinals = candidate_names
        .iter()
        .flat_map(|name| extract_explicit_ordinals(name).into_iter())
        .collect::<HashSet<_>>();
    !candidate_ordinals.is_empty() && query_ordinals.is_disjoint(&candidate_ordinals)
}

fn resolve_candidate_has_explicit_ordinal_conflict(query: &str, candidate: &InsurerHospitalSearchCandidate) -> bool {
    let candidate_names = candidate_name_values_from_result(candidate);
    has_explicit_ordinal_conflict(query, &candidate_names)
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
pub(crate) struct NameMatchStrength {
    pub(crate) exact_rank: u8,
    pub(crate) full_match: bool,
    pub(crate) match_count: i32,
    pub(crate) total_count: i32,
    pub(crate) distinctive_match_count: i32,
    pub(crate) distinctive_total_count: i32,
    pub(crate) rule_score: i32,
    pub(crate) edit_similarity: i32,
    pub(crate) group_edit_score: i32,
    pub(crate) composite_score: i32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct InsurerCandidateNameMatchBucket {
    tier: u8,
    rule_score: i32,
    core_overlap: i32,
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

pub(crate) fn query_candidate_strength(query: &str, candidate: &InsurerHospitalSearchCandidate) -> NameMatchStrength {
    let candidate_names = candidate_name_values_from_result(candidate);
    name_match_strength(query, &candidate_names)
}

pub(crate) fn grouped_token_rerank_score_value(strength: NameMatchStrength, branch_like: bool) -> i32 {
    let exact_bonus = match strength.exact_rank {
        0 => 200,
        1 => 120,
        _ => 0,
    };
    let full_match_bonus = if strength.full_match { 120 } else { 0 };
    let branch_penalty = if branch_like { 40 } else { 0 };

    strength.composite_score * 10
        + strength.group_edit_score * 4
        + strength.edit_similarity * 2
        + strength.match_count * 30
        + strength.distinctive_match_count * 20
        + exact_bonus
        + full_match_bonus
        - branch_penalty
}

#[allow(dead_code)]
pub(crate) fn query_candidate_grouped_token_rerank_score(
    query: &str,
    candidate: &InsurerHospitalSearchCandidate,
) -> NameMatchStrength {
    let branch_like = is_branch_like_name(&candidate.insurer_hospital_name);
    ranking_name_match_queries(&[query.to_string()])
        .into_iter()
        .map(|variant| name_match_strength(&variant, &[candidate.insurer_hospital_name.as_str()]))
        .max_by(|left, right| {
            grouped_token_rerank_score_value(*left, branch_like)
                .cmp(&grouped_token_rerank_score_value(*right, branch_like))
                .then_with(|| right.composite_score.cmp(&left.composite_score))
                .then_with(|| left.exact_rank.cmp(&right.exact_rank))
        })
        .unwrap_or_else(|| name_match_strength(query, &[candidate.insurer_hospital_name.as_str()]))
}

#[allow(dead_code)]
pub(crate) fn compare_candidates_by_grouped_token_rerank(
    query: &str,
    left: &InsurerHospitalSearchCandidate,
    right: &InsurerHospitalSearchCandidate,
) -> std::cmp::Ordering {
    let left_strength = query_candidate_grouped_token_rerank_score(query, left);
    let right_strength = query_candidate_grouped_token_rerank_score(query, right);
    let left_name_len = left.insurer_hospital_name.chars().count();
    let right_name_len = right.insurer_hospital_name.chars().count();
    let left_branch_like = is_branch_like_name(&left.insurer_hospital_name);
    let right_branch_like = is_branch_like_name(&right.insurer_hospital_name);
    let left_rank_score = grouped_token_rerank_score_value(left_strength, left_branch_like);
    let right_rank_score = grouped_token_rerank_score_value(right_strength, right_branch_like);

    right_rank_score
        .cmp(&left_rank_score)
        .then_with(|| left_strength.exact_rank.cmp(&right_strength.exact_rank))
        .then_with(|| right_strength.full_match.cmp(&left_strength.full_match))
        .then_with(|| right_strength.match_count.cmp(&left_strength.match_count))
        .then_with(|| {
            right_strength
                .distinctive_match_count
                .cmp(&left_strength.distinctive_match_count)
        })
        .then_with(|| right_strength.composite_score.cmp(&left_strength.composite_score))
        .then_with(|| right_strength.group_edit_score.cmp(&left_strength.group_edit_score))
        .then_with(|| right_strength.edit_similarity.cmp(&left_strength.edit_similarity))
        .then_with(|| left_branch_like.cmp(&right_branch_like))
        .then_with(|| left_name_len.cmp(&right_name_len))
        .then_with(|| left.insurer_hospital_code.cmp(&right.insurer_hospital_code))
        .then_with(|| left.id.cmp(&right.id))
}

pub fn query_candidate_is_exact_or_admin_light(query: &str, candidate: &InsurerHospitalSearchCandidate) -> bool {
    query_candidate_strength(query, candidate).exact_rank <= 1
}

fn best_matching_candidate_name<'a>(query: &str, candidate_names: &'a [&'a str]) -> Option<&'a str> {
    candidate_names.iter().copied().max_by(|left, right| {
        let left_strength = name_match_strength(query, &[*left]);
        let right_strength = name_match_strength(query, &[*right]);
        left_strength
            .exact_rank
            .cmp(&right_strength.exact_rank)
            .reverse()
            .then_with(|| left_strength.composite_score.cmp(&right_strength.composite_score))
            .then_with(|| left_strength.group_edit_score.cmp(&right_strength.group_edit_score))
            .then_with(|| left_strength.edit_similarity.cmp(&right_strength.edit_similarity))
    })
}

fn anchor_distinctive_metrics(query: &str, candidate: &InsurerHospitalSearchCandidate) -> (i32, i32) {
    let candidate_names = candidate_name_values_from_result(candidate);
    let Some(best_name) = best_matching_candidate_name(query, &candidate_names) else {
        return (0, 0);
    };

    let query_tokens = distinctive_name_search_tokens(query);
    let candidate_tokens = distinctive_name_search_tokens(best_name);
    if candidate_tokens.is_empty() {
        return (0, 0);
    }

    let matched = query_tokens.intersection(&candidate_tokens).count() as i32;
    let extra = candidate_tokens.difference(&query_tokens).count() as i32;
    let precision_score = (matched * 100) / (candidate_tokens.len() as i32).max(1);
    (precision_score, extra)
}

pub(crate) fn compare_candidates_for_anchor_query(
    query: &str,
    left: &InsurerHospitalSearchCandidate,
    right: &InsurerHospitalSearchCandidate,
) -> std::cmp::Ordering {
    let left_strength = query_candidate_strength(query, left);
    let right_strength = query_candidate_strength(query, right);
    let (left_precision_score, left_extra_distinctive_count) = anchor_distinctive_metrics(query, left);
    let (right_precision_score, right_extra_distinctive_count) = anchor_distinctive_metrics(query, right);

    right_strength
        .full_match
        .cmp(&left_strength.full_match)
        .then_with(|| right_strength.match_count.cmp(&left_strength.match_count))
        .then_with(|| {
            right_strength
                .distinctive_match_count
                .cmp(&left_strength.distinctive_match_count)
        })
        .then_with(|| right_precision_score.cmp(&left_precision_score))
        .then_with(|| left_extra_distinctive_count.cmp(&right_extra_distinctive_count))
        .then_with(|| right_strength.composite_score.cmp(&left_strength.composite_score))
        .then_with(|| right_strength.group_edit_score.cmp(&left_strength.group_edit_score))
        .then_with(|| left_strength.exact_rank.cmp(&right_strength.exact_rank))
        .then_with(|| right_strength.edit_similarity.cmp(&left_strength.edit_similarity))
        .then_with(|| right_strength.rule_score.cmp(&left_strength.rule_score))
        .then_with(|| right.score.total_cmp(&left.score))
        .then_with(|| left.id.cmp(&right.id))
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
    anchor_strength: NameMatchStrength,
    anchor_precision_score: i32,
    anchor_extra_distinctive_count: i32,
    ranking_score: i32,
    top_hit_score: f32,
    candidates: Vec<InsurerHospitalSearchCandidate>,
}

fn is_strong_raw_query_match(query: &str, candidate: &InsurerHospitalSearchCandidate) -> bool {
    if candidate_name_values_from_result(candidate)
        .into_iter()
        .any(|candidate_name| is_absolutely_safe_hospital_conversion(query, candidate_name))
    {
        return true;
    }
    raw_candidate_accept_state(query, candidate, None) == AcceptState::AutoAccept
}

fn has_distinctive_coverage(strength: &NameMatchStrength) -> bool {
    strength.distinctive_match_count >= strength.distinctive_total_count.min(2)
}

fn has_strong_structural_match(strength: &NameMatchStrength, min_group_edit: i32, min_rule_score: i32) -> bool {
    strength.group_edit_score >= min_group_edit
        && strength.rule_score >= min_rule_score
        && has_distinctive_coverage(strength)
        && (strength.full_match || strength.match_count >= RAW_MATCH_COUNT_MIN)
}

fn has_clear_lead(top_strength: &NameMatchStrength, second_strength: Option<&NameMatchStrength>) -> bool {
    second_strength
        .map(|second| top_strength.composite_score - second.composite_score >= RAW_CLEAR_LEAD_MIN)
        .unwrap_or(true)
}

fn accept_single_raw_candidate(strength: &NameMatchStrength) -> AcceptState {
    if strength.exact_rank <= 1 {
        return AcceptState::AutoAccept;
    }

    if strength.full_match
        && strength.match_count >= RAW_MATCH_COUNT_MIN
        && strength.group_edit_score >= RAW_GROUP_EDIT_STRONG_MIN
        && strength.rule_score >= RAW_RULE_SCORE_SINGLE_MIN
        && has_distinctive_coverage(strength)
        && strength.composite_score >= RAW_COMPOSITE_SINGLE_MIN
    {
        AcceptState::AutoAccept
    } else if has_distinctive_coverage(strength) && strength.group_edit_score >= RAW_GROUP_EDIT_KEEP_MIN {
        AcceptState::CandidateOnly
    } else {
        AcceptState::Reject
    }
}

fn accept_top_raw_candidate(
    top_strength: &NameMatchStrength,
    second_strength: Option<&NameMatchStrength>,
) -> AcceptState {
    if top_strength.exact_rank <= 1 {
        return AcceptState::AutoAccept;
    }

    if has_strong_structural_match(top_strength, RAW_GROUP_EDIT_KEEP_MIN, RAW_RULE_SCORE_STRONG_MIN)
        && top_strength.composite_score >= RAW_COMPOSITE_STRONG_MIN
        && has_clear_lead(top_strength, second_strength)
    {
        AcceptState::AutoAccept
    } else if has_distinctive_coverage(top_strength) && top_strength.match_count >= RAW_MATCH_COUNT_MIN {
        AcceptState::CandidateOnly
    } else {
        AcceptState::Reject
    }
}

fn raw_candidate_accept_state(
    query: &str,
    top: &InsurerHospitalSearchCandidate,
    second: Option<&InsurerHospitalSearchCandidate>,
) -> AcceptState {
    if candidate_name_values_from_result(top)
        .into_iter()
        .any(|candidate_name| is_absolutely_safe_hospital_conversion(query, candidate_name))
    {
        return AcceptState::AutoAccept;
    }

    let top_strength = query_candidate_strength(query, top);
    let second_strength = second.map(|candidate| query_candidate_strength(query, candidate));
    if second_strength.is_none() {
        accept_single_raw_candidate(&top_strength)
    } else {
        accept_top_raw_candidate(&top_strength, second_strength.as_ref())
    }
}

fn should_keep_raw_query_result(query: &str, candidates: &[InsurerHospitalSearchCandidate]) -> bool {
    let Some(top) = candidates.first() else {
        return false;
    };
    raw_candidate_accept_state(query, top, candidates.get(1)) == AcceptState::AutoAccept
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

fn insurer_search_query_variants_with_context(name: &str, preferred_context: Option<&PreferredContext>) -> Vec<String> {
    effective_query_variants(
        &insurer_search_query_variants_with_context_tiered(name, preferred_context),
        QueryVariantTier::Medium,
    )
}

fn effective_query_variants(variants: &[QueryVariant], min_tier: QueryVariantTier) -> Vec<String> {
    variants
        .iter()
        .filter(|variant| variant.tier >= min_tier)
        .map(|variant| variant.value.clone())
        .collect()
}

fn limit_insurer_bm25_queries(mut query_variants: Vec<String>, max_queries: usize) -> Vec<String> {
    query_variants.truncate(max_queries.max(1));
    query_variants
}

#[cfg(test)]
mod tests;
