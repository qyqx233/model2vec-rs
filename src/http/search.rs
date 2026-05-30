#[cfg(feature = "search")]
use std::sync::Arc;

#[cfg(feature = "search")]
use axum::{
    extract::{Path, State},
    http::StatusCode,
    response::Json,
    routing::{get, post},
    Router,
};
#[cfg(feature = "search")]
use serde::{Deserialize, Serialize};

#[cfg(feature = "search")]
use crate::{
    http::error::{json_error, ErrorResponse},
    search::{
        bm25::{AgentSearchResult, IndexInfo, SearchQuery, SearchResult, SearchService},
        document_import::SearchDocument,
        domain::SearchDomain,
        hospital_resolver::{
            normalize_hospital, validate_request, HospitalNormalizeRequest, HospitalNormalizeResponse,
        },
        insurer_hospital_map::{
            lookup, resolve_insurer_hospital, search_insurer_hospitals, search_insurer_hospitals_by_current_name,
            InsurerHospitalCurrentNameSearchRequest, InsurerHospitalMapLookup, InsurerHospitalResolveRequest,
            InsurerHospitalResolveResponse, InsurerHospitalSearchRequest, InsurerHospitalSearchResponse,
        },
    },
};

#[cfg(feature = "search")]
#[derive(Clone)]
pub struct SearchAppState {
    pub service: Arc<SearchService>,
}

#[cfg(feature = "search")]
#[derive(Debug, Serialize)]
pub struct SearchHealthResponse {
    pub status: String,
    pub loaded_domains: Vec<String>,
}

#[cfg(feature = "search")]
#[derive(Debug, Serialize)]
pub struct SearchIndexesResponse {
    pub indexes: Vec<IndexInfo>,
}

#[cfg(feature = "search")]
#[derive(Debug, Deserialize)]
pub struct SearchRequestBody {
    pub query: String,
    #[serde(default)]
    pub limit: Option<usize>,
}

#[cfg(feature = "search")]
pub(crate) fn read_routes() -> Router<Arc<SearchAppState>> {
    Router::new()
        .route("/health", get(search_health_handler))
        .route("/indexes", get(indexes_handler))
        .route("/search/{domain}", post(search_handler))
        .route("/agent/search/{domain}", post(agent_search_handler))
        .route("/hospital/normalize", post(hospital_normalize_handler))
        .route("/documents/{domain}/{id}", get(document_handler))
        .route(
            "/insurer-hospital-map/{insurer_id}/{code}",
            get(insurer_hospital_map_handler),
        )
        .route("/insurer-hospital/resolve", post(insurer_hospital_resolve_handler))
        .route("/insurer-hospital/search", post(insurer_hospital_search_handler))
        .route(
            "/insurer-hospital/search-current-name",
            post(insurer_hospital_current_name_search_handler),
        )
}

#[cfg(feature = "search")]
async fn search_health_handler(State(state): State<Arc<SearchAppState>>) -> Json<SearchHealthResponse> {
    Json(SearchHealthResponse {
        status: "ok".to_string(),
        loaded_domains: state
            .service
            .loaded_domains()
            .into_iter()
            .map(|domain| domain.as_str().to_string())
            .collect(),
    })
}

#[cfg(feature = "search")]
async fn indexes_handler(State(state): State<Arc<SearchAppState>>) -> Json<SearchIndexesResponse> {
    Json(SearchIndexesResponse {
        indexes: state.service.index_info(),
    })
}

#[cfg(feature = "search")]
async fn search_handler(
    Path(domain): Path<String>,
    State(state): State<Arc<SearchAppState>>,
    Json(body): Json<SearchRequestBody>,
) -> Result<Json<SearchResult>, (StatusCode, Json<ErrorResponse>)> {
    let domain = domain
        .parse::<SearchDomain>()
        .map_err(|e| json_error(StatusCode::BAD_REQUEST, e.to_string()))?;

    if body.query.trim().is_empty() {
        return Err(json_error(StatusCode::BAD_REQUEST, "query is empty"));
    }

    if !state.service.is_loaded(domain) {
        return Err(json_error(
            StatusCode::SERVICE_UNAVAILABLE,
            format!("index is not loaded for domain {}", domain.as_str()),
        ));
    }

    let result = state
        .service
        .search(
            domain,
            SearchQuery {
                raw_query: body.query,
                limit: body.limit.unwrap_or(domain.config().default_limit),
            },
        )
        .map_err(|e| json_error(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;

    Ok(Json(result))
}

#[cfg(feature = "search")]
async fn agent_search_handler(
    Path(domain): Path<String>,
    State(state): State<Arc<SearchAppState>>,
    Json(body): Json<SearchRequestBody>,
) -> Result<Json<AgentSearchResult>, (StatusCode, Json<ErrorResponse>)> {
    let domain = domain
        .parse::<SearchDomain>()
        .map_err(|e| json_error(StatusCode::BAD_REQUEST, e.to_string()))?;

    if body.query.trim().is_empty() {
        return Err(json_error(StatusCode::BAD_REQUEST, "query is empty"));
    }

    if !state.service.is_loaded(domain) {
        return Err(json_error(
            StatusCode::SERVICE_UNAVAILABLE,
            format!("index is not loaded for domain {}", domain.as_str()),
        ));
    }

    if !state.service.is_store_loaded(domain) {
        return Err(json_error(
            StatusCode::SERVICE_UNAVAILABLE,
            format!("document store is not loaded for domain {}", domain.as_str()),
        ));
    }

    let result = state
        .service
        .search_for_agent(
            domain,
            SearchQuery {
                raw_query: body.query,
                limit: body.limit.unwrap_or(domain.config().default_limit),
            },
        )
        .map_err(|e| json_error(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;

    Ok(Json(result))
}

#[cfg(feature = "search")]
async fn hospital_normalize_handler(
    State(state): State<Arc<SearchAppState>>,
    Json(body): Json<HospitalNormalizeRequest>,
) -> Result<Json<HospitalNormalizeResponse>, (StatusCode, Json<ErrorResponse>)> {
    validate_request(&body).map_err(|e| json_error(StatusCode::BAD_REQUEST, e.to_string()))?;

    let domain = SearchDomain::Hospital;
    if !state.service.is_loaded(domain) {
        return Err(json_error(
            StatusCode::SERVICE_UNAVAILABLE,
            format!("index is not loaded for domain {}", domain.as_str()),
        ));
    }

    if !state.service.is_store_loaded(domain) {
        return Err(json_error(
            StatusCode::SERVICE_UNAVAILABLE,
            format!("document store is not loaded for domain {}", domain.as_str()),
        ));
    }

    let result = normalize_hospital(&state.service, body)
        .map_err(|e| json_error(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;

    Ok(Json(result))
}

#[cfg(feature = "search")]
async fn document_handler(
    Path((domain, id)): Path<(String, String)>,
    State(state): State<Arc<SearchAppState>>,
) -> Result<Json<SearchDocument>, (StatusCode, Json<ErrorResponse>)> {
    let domain = domain
        .parse::<SearchDomain>()
        .map_err(|e| json_error(StatusCode::BAD_REQUEST, e.to_string()))?;

    if !state.service.is_store_loaded(domain) {
        return Err(json_error(
            StatusCode::SERVICE_UNAVAILABLE,
            format!("document store is not loaded for domain {}", domain.as_str()),
        ));
    }

    let Some(doc) = state
        .service
        .get_document(domain, &id)
        .map_err(|e| json_error(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
    else {
        return Err(json_error(
            StatusCode::NOT_FOUND,
            format!("document {id} was not found in domain {}", domain.as_str()),
        ));
    };

    Ok(Json(doc))
}

#[cfg(feature = "search")]
async fn insurer_hospital_map_handler(
    Path((insurer_id, code)): Path<(String, String)>,
    State(state): State<Arc<SearchAppState>>,
) -> Result<Json<InsurerHospitalMapLookup>, (StatusCode, Json<ErrorResponse>)> {
    let settings = state.service.settings().clone();
    let service = Arc::clone(&state.service);
    let lookup_insurer_id = insurer_id.clone();
    let lookup_code = code.clone();
    let result = tokio::task::spawn_blocking(move || lookup(&settings, &service, &lookup_insurer_id, &lookup_code))
        .await
        .map_err(|e| json_error(StatusCode::INTERNAL_SERVER_ERROR, format!("lookup task panicked: {e}")))?
        .map_err(|e| json_error(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;

    let Some(result) = result else {
        return Err(json_error(
            StatusCode::NOT_FOUND,
            format!("insurer hospital map was not found for {insurer_id}/{code}"),
        ));
    };

    Ok(Json(result))
}

#[cfg(feature = "search")]
async fn insurer_hospital_search_handler(
    State(state): State<Arc<SearchAppState>>,
    Json(body): Json<InsurerHospitalSearchRequest>,
) -> Result<Json<InsurerHospitalSearchResponse>, (StatusCode, Json<ErrorResponse>)> {
    let domain = SearchDomain::InsurerHospital;
    if body.insurer_id.trim().is_empty() {
        return Err(json_error(StatusCode::BAD_REQUEST, "insurer_id is empty"));
    }
    if body.name.trim().is_empty() {
        return Err(json_error(StatusCode::BAD_REQUEST, "name is empty"));
    }
    if !state.service.is_loaded(domain) {
        return Err(json_error(
            StatusCode::SERVICE_UNAVAILABLE,
            format!("index is not loaded for domain {}", domain.as_str()),
        ));
    }
    if !state.service.is_store_loaded(domain) {
        return Err(json_error(
            StatusCode::SERVICE_UNAVAILABLE,
            format!("document store is not loaded for domain {}", domain.as_str()),
        ));
    }

    let result = search_insurer_hospitals(&state.service, body)
        .map_err(|e| json_error(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    Ok(Json(result))
}

#[cfg(feature = "search")]
async fn insurer_hospital_current_name_search_handler(
    State(state): State<Arc<SearchAppState>>,
    Json(body): Json<InsurerHospitalCurrentNameSearchRequest>,
) -> Result<Json<InsurerHospitalSearchResponse>, (StatusCode, Json<ErrorResponse>)> {
    let domain = SearchDomain::InsurerHospital;
    if body.insurer_id.trim().is_empty() {
        return Err(json_error(StatusCode::BAD_REQUEST, "insurer_id is empty"));
    }
    validate_request(&HospitalNormalizeRequest {
        name: body.name.clone(),
        province: body.province.clone(),
        city: body.city.clone(),
        district: body.district.clone(),
        limit: None,
    })
    .map_err(|e| json_error(StatusCode::BAD_REQUEST, e.to_string()))?;
    if !state.service.is_loaded(domain) {
        return Err(json_error(
            StatusCode::SERVICE_UNAVAILABLE,
            format!("index is not loaded for domain {}", domain.as_str()),
        ));
    }
    if !state.service.is_store_loaded(domain) {
        return Err(json_error(
            StatusCode::SERVICE_UNAVAILABLE,
            format!("document store is not loaded for domain {}", domain.as_str()),
        ));
    }

    let result = search_insurer_hospitals_by_current_name(&state.service, body)
        .map_err(|e| json_error(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    Ok(Json(result))
}

#[cfg(feature = "search")]
async fn insurer_hospital_resolve_handler(
    State(state): State<Arc<SearchAppState>>,
    Json(body): Json<InsurerHospitalResolveRequest>,
) -> Result<Json<InsurerHospitalResolveResponse>, (StatusCode, Json<ErrorResponse>)> {
    if body.insurer_id.trim().is_empty() {
        return Err(json_error(StatusCode::BAD_REQUEST, "insurer_id is empty"));
    }

    validate_request(&HospitalNormalizeRequest {
        name: body.name.clone(),
        province: body.province.clone(),
        city: body.city.clone(),
        district: body.district.clone(),
        limit: body.limit,
    })
    .map_err(|e| json_error(StatusCode::BAD_REQUEST, e.to_string()))?;

    for domain in [SearchDomain::Hospital, SearchDomain::InsurerHospital] {
        if !state.service.is_loaded(domain) {
            return Err(json_error(
                StatusCode::SERVICE_UNAVAILABLE,
                format!("index is not loaded for domain {}", domain.as_str()),
            ));
        }
        if !state.service.is_store_loaded(domain) {
            return Err(json_error(
                StatusCode::SERVICE_UNAVAILABLE,
                format!("document store is not loaded for domain {}", domain.as_str()),
            ));
        }
    }

    let result = resolve_insurer_hospital(&state.service, body)
        .map_err(|e| json_error(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    Ok(Json(result))
}
