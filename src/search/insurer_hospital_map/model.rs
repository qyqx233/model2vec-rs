use std::collections::HashSet;

use serde::{Deserialize, Serialize};
use serde_json::Value;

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
    #[serde(default = "default_level_key")]
    pub level_key: String,
    #[serde(default = "default_ownership_key")]
    pub ownership_key: String,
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
pub struct ManualConfirmRequest {
    pub standard_hospital_id: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct UpsertInsurerHospitalAnswerRequest {
    pub insurer_id: String,
    pub query_hospital_name: String,
    pub insurer_hospital_name: String,
    #[serde(default)]
    pub source: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct StandardHospitalMatchRecord {
    pub id: String,
    pub name: String,
    pub score: u8,
    pub reasons: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct InsurerHospitalAnswerUpsertResponse {
    pub answer: medical_search_sqlite::SqliteInsurerHospitalAnswer,
    pub standard_hospital_match: Option<StandardHospitalMatchRecord>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct CreateMissingHospitalRequest {
    pub insurer_id: String,
    pub insurer_hospital_code: String,
    pub insurer_hospital_name: String,
    #[serde(default)]
    pub standard_hospital_id: Option<String>,
    #[serde(default)]
    pub province: Option<String>,
    #[serde(default)]
    pub city: Option<String>,
    #[serde(default)]
    pub district: Option<String>,
    #[serde(default)]
    pub lv: Option<String>,
    #[serde(default)]
    pub ow: Option<String>,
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
pub struct InsurerHospitalSingleQuerySearchRequest {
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
pub struct InsurerHospitalAgentSearchRequest {
    pub insurer_id: String,
    pub queries: Vec<String>,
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
    pub hospital: crate::search::hospital_resolver::HospitalNormalizeResponse,
    pub insurer_hospital: InsurerHospitalSearchResponse,
}

#[derive(Debug, Clone, Serialize)]
pub struct InsurerHospitalSearchCandidate {
    pub id: String,
    pub canonical_code: String,
    pub insurer_hospital_code: String,
    pub insurer_hospital_name: String,
    pub standard_hospital_id: Option<String>,
    pub standard_hospital_name: Option<String>,
    pub source: String,
    pub score: f32,
    pub payload: Value,
}

#[derive(Debug)]
pub(crate) struct SourceRecord {
    pub insurer_id: String,
    pub insurer_hospital_code: String,
    pub insurer_hospital_name: String,
    pub province: String,
    pub city: String,
    pub district: String,
    pub level: String,
    pub ownership: String,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct PreferredContext {
    pub preferred_name: String,
    pub preferred_district: Option<String>,
    pub preferred_locations: HashSet<String>,
    pub preferred_groups: Vec<String>,
    pub primary_queries: Vec<String>,
    pub secondary_queries: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AcceptState {
    AutoAccept,
    CandidateOnly,
    Reject,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum LocationMatchLevel {
    Conflict,
    Unknown,
    ProvinceOnly,
    ExactCity,
    ExactDistrict,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum QueryVariantTier {
    Weak,
    Medium,
    Strong,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct QueryVariant {
    pub value: String,
    pub tier: QueryVariantTier,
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

fn default_level_key() -> String {
    "lv".to_string()
}

fn default_ownership_key() -> String {
    "ow".to_string()
}
