#[cfg(feature = "search")]
use std::sync::Arc;

#[cfg(feature = "search")]
use axum::{
    extract::{Path, State},
    http::StatusCode,
    response::Json,
    routing::{patch, post},
    Router,
};
#[cfg(feature = "search")]
use serde::{Deserialize, Serialize};
#[cfg(feature = "search")]
use serde_json::Value;

#[cfg(feature = "search")]
use crate::{
    http::{
        error::{json_error, ErrorResponse},
        search::SearchAppState,
    },
    search::{
        document_import::{InputFormat, SearchDocument},
        domain::SearchDomain,
        insurer_hospital_map::{
            create_missing_hospital, import_from_file, manual_confirm, upsert_insurer_hospital_answer,
            CreateMissingHospitalRequest, InsurerHospitalAnswerUpsertResponse, InsurerHospitalMapImportRequest,
            InsurerHospitalMapImportResponse, InsurerHospitalMapLookup, ManualConfirmRequest,
            UpsertInsurerHospitalAnswerRequest, NO_HOSPITAL_CODE,
        },
    },
};

#[cfg(feature = "search")]
fn deserialize_aliases<'de, D>(deserializer: D) -> Result<Option<Vec<String>>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum AliasesInput {
        One(String),
        Many(Vec<String>),
    }

    let input = Option::<AliasesInput>::deserialize(deserializer)?;
    Ok(match input {
        None => None,
        Some(AliasesInput::One(value)) => Some(vec![value]),
        Some(AliasesInput::Many(values)) => Some(values),
    })
}

#[cfg(feature = "search")]
#[derive(Debug, Deserialize)]
pub struct RebuildRequestBody {
    pub input_path: String,
    #[serde(default)]
    pub format: Option<String>,
}

#[cfg(feature = "search")]
#[derive(Debug, Serialize)]
pub struct RebuildResponse {
    pub domain: String,
    pub index_dir: String,
    pub rows_read: u64,
    pub rows_indexed: u64,
}

#[cfg(feature = "search")]
#[derive(Debug, Deserialize)]
pub struct HospitalDocumentPatchRequest {
    #[serde(default)]
    pub canonical_name: Option<String>,
    #[serde(default, deserialize_with = "deserialize_aliases")]
    pub aliases: Option<Vec<String>>,
    #[serde(default)]
    pub reset_aliases: bool,
    #[serde(default)]
    pub payload: Option<Value>,
}

#[cfg(feature = "search")]
#[derive(Debug, Deserialize)]
pub struct HospitalBatchPatchRequest {
    pub items: Vec<HospitalBatchPatchItem>,
}

#[cfg(feature = "search")]
#[derive(Debug, Deserialize)]
pub struct HospitalBatchPatchItem {
    pub id: String,
    #[serde(default)]
    pub canonical_name: Option<String>,
    #[serde(default, deserialize_with = "deserialize_aliases")]
    pub aliases: Option<Vec<String>>,
    #[serde(default)]
    pub reset_aliases: bool,
    #[serde(default)]
    pub payload: Option<Value>,
}

#[cfg(feature = "search")]
#[derive(Debug, Serialize)]
pub struct HospitalBatchPatchResponse {
    pub updated: usize,
    pub ids: Vec<String>,
}

#[cfg(feature = "search")]
pub(crate) fn admin_routes() -> Router<Arc<SearchAppState>> {
    Router::new()
        .route("/documents/{domain}/{id}", patch(document_patch_handler))
        .route("/documents/hospital/batch-patch", post(document_batch_patch_handler))
        .route(
            "/insurer-hospital-map/{insurer_id}/{code}/confirm",
            post(insurer_hospital_map_confirm_handler),
        )
        .route("/admin/rebuild/{domain}", post(rebuild_handler))
        .route(
            "/admin/import/insurer-hospital-map",
            post(insurer_hospital_map_import_handler),
        )
        .route(
            "/admin/insurer-hospital-map/missing-hospital",
            post(insurer_hospital_missing_hospital_handler),
        )
        .route("/admin/insurer-hospital-answer", post(insurer_hospital_answer_handler))
}

#[cfg(feature = "search")]
async fn document_patch_handler(
    Path((domain, id)): Path<(String, String)>,
    State(state): State<Arc<SearchAppState>>,
    Json(body): Json<HospitalDocumentPatchRequest>,
) -> Result<Json<SearchDocument>, (StatusCode, Json<ErrorResponse>)> {
    let domain = domain
        .parse::<SearchDomain>()
        .map_err(|e| json_error(StatusCode::BAD_REQUEST, e.to_string()))?;
    if domain != SearchDomain::Hospital {
        return Err(json_error(
            StatusCode::BAD_REQUEST,
            "single-document patch is only supported for hospital",
        ));
    }
    if id.trim().is_empty() {
        return Err(json_error(StatusCode::BAD_REQUEST, "id is empty"));
    }
    validate_hospital_patch(&body).map_err(|e| json_error(StatusCode::BAD_REQUEST, e))?;

    let service = Arc::clone(&state.service);
    let id_for_update = id.clone();
    let updated = tokio::task::spawn_blocking(move || {
        let Some(mut doc) = service.get_document(SearchDomain::Hospital, &id_for_update)? else {
            return Ok(None);
        };
        apply_hospital_patch(&mut doc, body)?;
        service.update_document(doc)
    })
    .await
    .map_err(|e| json_error(StatusCode::INTERNAL_SERVER_ERROR, format!("patch task panicked: {e}")))?
    .map_err(|e| json_error(StatusCode::BAD_REQUEST, e.to_string()))?;

    let Some(updated) = updated else {
        return Err(json_error(
            StatusCode::NOT_FOUND,
            format!("document {id} was not found in domain {}", domain.as_str()),
        ));
    };

    Ok(Json(updated))
}

#[cfg(feature = "search")]
async fn document_batch_patch_handler(
    State(state): State<Arc<SearchAppState>>,
    Json(body): Json<HospitalBatchPatchRequest>,
) -> Result<Json<HospitalBatchPatchResponse>, (StatusCode, Json<ErrorResponse>)> {
    if body.items.is_empty() {
        return Err(json_error(StatusCode::BAD_REQUEST, "items is empty"));
    }

    let service = Arc::clone(&state.service);
    let updated = tokio::task::spawn_blocking(move || {
        let mut docs = Vec::with_capacity(body.items.len());
        for item in body.items {
            let id = item.id.trim().to_string();
            if id.is_empty() {
                return Err(anyhow::anyhow!("id is empty"));
            }
            let patch = HospitalDocumentPatchRequest {
                canonical_name: item.canonical_name,
                aliases: item.aliases,
                reset_aliases: item.reset_aliases,
                payload: item.payload,
            };
            validate_hospital_patch(&patch).map_err(anyhow::Error::msg)?;
            let Some(mut doc) = service.get_document(SearchDomain::Hospital, &id)? else {
                return Ok(None);
            };
            apply_hospital_patch(&mut doc, patch)?;
            docs.push(doc);
        }
        service.update_documents(docs)
    })
    .await
    .map_err(|e| {
        json_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("batch patch task panicked: {e}"),
        )
    })?
    .map_err(|e| json_error(StatusCode::BAD_REQUEST, e.to_string()))?;

    let Some(updated) = updated else {
        return Err(json_error(
            StatusCode::NOT_FOUND,
            "one or more documents were not found in domain hospital",
        ));
    };

    Ok(Json(HospitalBatchPatchResponse {
        updated: updated.len(),
        ids: updated.into_iter().map(|doc| doc.id).collect(),
    }))
}

#[cfg(feature = "search")]
fn validate_hospital_patch(body: &HospitalDocumentPatchRequest) -> Result<(), String> {
    if body.canonical_name.is_none() && body.aliases.is_none() && body.payload.is_none() && !body.reset_aliases {
        return Err("patch body is empty".to_string());
    }
    if let Some(name) = body.canonical_name.as_deref() {
        if name.trim().is_empty() {
            return Err("canonical_name is empty".to_string());
        }
    }
    if let Some(payload) = body.payload.as_ref() {
        if !payload.is_object() {
            return Err("payload must be a JSON object".to_string());
        }
    }
    Ok(())
}

#[cfg(feature = "search")]
fn apply_hospital_patch(doc: &mut SearchDocument, body: HospitalDocumentPatchRequest) -> anyhow::Result<()> {
    if let Some(canonical_name) = body.canonical_name {
        doc.canonical_name = canonical_name.trim().to_string();
    }
    if body.reset_aliases && body.aliases.is_none() {
        doc.aliases.clear();
    }
    if let Some(aliases) = body.aliases {
        let mut deduped = if body.reset_aliases {
            Vec::new()
        } else {
            doc.aliases.clone()
        };
        for alias in aliases {
            let alias = alias.trim();
            if alias.is_empty() || deduped.iter().any(|existing: &String| existing == alias) {
                continue;
            }
            deduped.push(alias.to_string());
        }
        doc.aliases = deduped;
    }
    if let Some(payload) = body.payload {
        doc.payload = payload;
    }
    if doc.canonical_name.trim().is_empty() {
        return Err(anyhow::anyhow!("canonical_name is empty after patch"));
    }
    Ok(())
}

#[cfg(feature = "search")]
async fn rebuild_handler(
    Path(domain): Path<String>,
    State(state): State<Arc<SearchAppState>>,
    Json(body): Json<RebuildRequestBody>,
) -> Result<Json<RebuildResponse>, (StatusCode, Json<ErrorResponse>)> {
    let domain = domain
        .parse::<SearchDomain>()
        .map_err(|e| json_error(StatusCode::BAD_REQUEST, e.to_string()))?;

    if body.input_path.trim().is_empty() {
        return Err(json_error(StatusCode::BAD_REQUEST, "input_path is empty"));
    }

    let format = body
        .format
        .as_deref()
        .map(str::parse::<InputFormat>)
        .transpose()
        .map_err(|e| json_error(StatusCode::BAD_REQUEST, e.to_string()))?;

    let input_path = std::path::PathBuf::from(body.input_path);
    let service = Arc::clone(&state.service);
    let rebuild = tokio::task::spawn_blocking(move || service.rebuild_from_file(domain, &input_path, format))
        .await
        .map_err(|e| json_error(StatusCode::INTERNAL_SERVER_ERROR, format!("rebuild task panicked: {e}")))?
        .map_err(|e| json_error(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;

    Ok(Json(RebuildResponse {
        domain: rebuild.domain.as_str().to_string(),
        index_dir: rebuild.index_dir.display().to_string(),
        rows_read: rebuild.stats.rows_read,
        rows_indexed: rebuild.stats.rows_indexed,
    }))
}

#[cfg(feature = "search")]
async fn insurer_hospital_map_import_handler(
    State(state): State<Arc<SearchAppState>>,
    Json(body): Json<InsurerHospitalMapImportRequest>,
) -> Result<Json<InsurerHospitalMapImportResponse>, (StatusCode, Json<ErrorResponse>)> {
    if body.input_path.trim().is_empty() {
        return Err(json_error(StatusCode::BAD_REQUEST, "input_path is empty"));
    }

    let settings = state.service.settings().clone();
    let service = Arc::clone(&state.service);
    let result = tokio::task::spawn_blocking(move || import_from_file(&settings, &service, body))
        .await
        .map_err(|e| json_error(StatusCode::INTERNAL_SERVER_ERROR, format!("import task panicked: {e}")))?
        .map_err(|e| json_error(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;

    Ok(Json(result))
}

#[cfg(feature = "search")]
async fn insurer_hospital_missing_hospital_handler(
    State(state): State<Arc<SearchAppState>>,
    Json(body): Json<CreateMissingHospitalRequest>,
) -> Result<Json<InsurerHospitalMapLookup>, (StatusCode, Json<ErrorResponse>)> {
    if body.insurer_id.trim().is_empty() {
        return Err(json_error(StatusCode::BAD_REQUEST, "insurer_id is empty"));
    }
    if body.insurer_hospital_code.trim().is_empty() {
        return Err(json_error(StatusCode::BAD_REQUEST, "insurer_hospital_code is empty"));
    }
    if body.insurer_hospital_code.trim() != NO_HOSPITAL_CODE {
        return Err(json_error(
            StatusCode::BAD_REQUEST,
            format!("insurer_hospital_code must be {NO_HOSPITAL_CODE}"),
        ));
    }
    if body.insurer_hospital_name.trim().is_empty() {
        return Err(json_error(StatusCode::BAD_REQUEST, "insurer_hospital_name is empty"));
    }

    let settings = state.service.settings().clone();
    let service = Arc::clone(&state.service);
    let result = tokio::task::spawn_blocking(move || create_missing_hospital(&settings, &service, body))
        .await
        .map_err(|e| json_error(StatusCode::INTERNAL_SERVER_ERROR, format!("create task panicked: {e}")))?
        .map_err(|e| json_error(StatusCode::BAD_REQUEST, e.to_string()))?;

    Ok(Json(result))
}

#[cfg(feature = "search")]
async fn insurer_hospital_map_confirm_handler(
    Path((insurer_id, code)): Path<(String, String)>,
    State(state): State<Arc<SearchAppState>>,
    Json(body): Json<ManualConfirmRequest>,
) -> Result<Json<InsurerHospitalMapLookup>, (StatusCode, Json<ErrorResponse>)> {
    if body.standard_hospital_id.trim().is_empty() {
        return Err(json_error(StatusCode::BAD_REQUEST, "standard_hospital_id is empty"));
    }
    if code.trim() == NO_HOSPITAL_CODE {
        return Err(json_error(
            StatusCode::BAD_REQUEST,
            format!("{NO_HOSPITAL_CODE} cannot be manually confirmed"),
        ));
    }

    let settings = state.service.settings().clone();
    let service = Arc::clone(&state.service);
    let result = tokio::task::spawn_blocking(move || manual_confirm(&settings, &service, &insurer_id, &code, body))
        .await
        .map_err(|e| json_error(StatusCode::INTERNAL_SERVER_ERROR, format!("confirm task panicked: {e}")))?
        .map_err(|e| json_error(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;

    Ok(Json(result))
}

#[cfg(feature = "search")]
async fn insurer_hospital_answer_handler(
    State(state): State<Arc<SearchAppState>>,
    Json(body): Json<UpsertInsurerHospitalAnswerRequest>,
) -> Result<Json<InsurerHospitalAnswerUpsertResponse>, (StatusCode, Json<ErrorResponse>)> {
    if body.insurer_id.trim().is_empty() {
        return Err(json_error(StatusCode::BAD_REQUEST, "insurer_id is empty"));
    }
    if body.query_hospital_name.trim().is_empty() {
        return Err(json_error(StatusCode::BAD_REQUEST, "query_hospital_name is empty"));
    }
    if body.insurer_hospital_name.trim().is_empty() {
        return Err(json_error(StatusCode::BAD_REQUEST, "insurer_hospital_name is empty"));
    }

    let settings = state.service.settings().clone();
    let service = Arc::clone(&state.service);
    let result = tokio::task::spawn_blocking(move || upsert_insurer_hospital_answer(&settings, &service, body))
        .await
        .map_err(|e| {
            json_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("upsert answer task panicked: {e}"),
            )
        })?
        .map_err(|e| json_error(StatusCode::BAD_REQUEST, e.to_string()))?;

    Ok(Json(result))
}
