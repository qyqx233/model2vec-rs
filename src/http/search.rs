#[cfg(feature = "search")]
use std::{
    collections::HashMap,
    path::PathBuf,
    sync::{Arc, Mutex, OnceLock},
};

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
use serde_json::Value;

#[cfg(feature = "search")]
use medical_search_sqlite::InsurerHospitalStore;

#[cfg(feature = "search")]
macro_rules! debug_print {
    ($($arg:tt)*) => {
        #[cfg(debug_assertions)]
        {
            eprintln!($($arg)*);
        }
    };
}

#[cfg(feature = "search")]
use crate::{
    http::error::{json_error, ErrorResponse},
    search::{
        bm25::{IndexInfo, SearchQuery, SearchResult, SearchService},
        document_import::SearchDocument,
        domain::SearchDomain,
        hospital_normalize::normalize_text,
        hospital_resolver::{
            normalize_hospital, search_hospital_for_agent, validate_request, HospitalAgentSearchRequest,
            HospitalCandidate, HospitalNormalizeRequest,
        },
        insurer_hospital_map::{
            compare_candidates_by_grouped_token_rerank, grouped_token_rerank_score_value,
            is_absolutely_safe_hospital_conversion, lookup, query_candidate_grouped_token_rerank_score,
            query_candidate_is_exact_or_admin_light, query_candidate_strength, query_embedded_location_match_level,
            request_location_match_level, search_insurer_hospitals_for_agent, search_insurer_hospitals_single_query,
            search_insurer_hospitals_single_query_without_rewrite, AcceptState, InsurerHospitalAgentSearchRequest,
            InsurerHospitalMapLookup, InsurerHospitalResolveRequest, InsurerHospitalSearchCandidate,
            InsurerHospitalSearchResponse, InsurerHospitalSingleQuerySearchRequest, LocationMatchLevel,
            NameMatchStrength, NO_HOSPITAL_CODE,
        },
    },
};

#[cfg(feature = "search")]
const INSURER_HOSPITAL_RESOLVE_BATCH_MAX_SIZE: usize = 256;
#[cfg(feature = "search")]
const MAX_RELAXED_FALLBACK_BM25_QUERIES: usize = 2;
#[cfg(feature = "search")]
const MAX_RELAXED_BEST_EFFORT_BM25_QUERIES: usize = 3;
#[cfg(feature = "search")]
const RELAXED_SOFT_TOP1_SOURCE: &str = "relaxed_soft_top1";
#[cfg(feature = "search")]
const RELAXED_HOSPITAL_TOPK: usize = 5;
#[cfg(feature = "search")]
const RELAXED_FINALIST_LIMIT: usize = 5;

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
#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum InsurerHospitalResolveRequestBody {
    Single(InsurerHospitalResolveRequest),
    Batch(InsurerHospitalResolveBatchRequest),
}

#[cfg(feature = "search")]
#[derive(Debug, Deserialize)]
struct InsurerHospitalResolveBatchRequest {
    requests: Vec<InsurerHospitalResolveRequest>,
}

#[cfg(feature = "search")]
#[derive(Debug, Serialize)]
struct InsurerHospitalResolveBatchResponse {
    results: Vec<InsurerHospitalResolveTop1Record>,
}

#[cfg(feature = "search")]
#[derive(Debug, Clone, Serialize)]
struct InsurerHospitalResolveTop1Record {
    #[serde(skip_serializing_if = "String::is_empty")]
    hospital_code: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    hospital_name: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    province: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    city: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    district: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    type_: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    tier: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    rating: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    score: Option<i32>,
}

#[cfg(feature = "search")]
#[derive(Debug, Serialize)]
#[serde(untagged)]
enum InsurerHospitalResolveTop1HandlerResponse {
    Single(InsurerHospitalResolveTop1Record),
    Batch(InsurerHospitalResolveBatchResponse),
}

#[cfg(feature = "search")]
pub(crate) fn read_routes() -> Router<Arc<SearchAppState>> {
    Router::new()
        .route("/health", get(search_health_handler))
        .route("/indexes", get(indexes_handler))
        .route("/search/{domain}", post(search_handler))
        .route("/hospital/agent-search", post(hospital_agent_search_handler))
        .route("/documents/{domain}/{id}", get(document_handler))
        .route(
            "/insurer-hospital-map/{insurer_id}/{code}",
            get(insurer_hospital_map_handler),
        )
        .route(
            "/v2/insurer-hospital/resolve-relaxed",
            post(insurer_hospital_resolve_relaxed_v2_handler),
        )
        .route(
            "/insurer-hospital/resolve-relaxed",
            post(insurer_hospital_resolve_relaxed_v2_handler),
        )
        .route(
            "/insurer-hospital/agent-search",
            post(insurer_hospital_agent_search_handler),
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
async fn hospital_agent_search_handler(
    State(state): State<Arc<SearchAppState>>,
    Json(body): Json<HospitalAgentSearchRequest>,
) -> Result<Json<Value>, (StatusCode, Json<ErrorResponse>)> {
    if body.queries.is_empty() {
        return Err(json_error(StatusCode::BAD_REQUEST, "queries is empty"));
    }
    let queries: Vec<String> = body
        .queries
        .iter()
        .map(|query| query.trim().to_string())
        .filter(|query| !query.is_empty())
        .collect();
    if queries.is_empty() {
        return Err(json_error(StatusCode::BAD_REQUEST, "queries is empty"));
    }
    for query in &queries {
        validate_request(&HospitalNormalizeRequest {
            name: query.clone(),
            province: body.province.clone(),
            city: body.city.clone(),
            district: body.district.clone(),
            limit: body.topn,
        })
        .map_err(|e| json_error(StatusCode::BAD_REQUEST, e.to_string()))?;
    }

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

    let simple = body.simple;
    let result = search_hospital_for_agent(&state.service, body)
        .map_err(|e| json_error(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;

    let response = if simple {
        Value::Array(
            result
                .candidates
                .into_iter()
                .map(|candidate| Value::String(candidate.name))
                .collect(),
        )
    } else {
        serde_json::to_value(result).map_err(|e| json_error(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
    };

    Ok(Json(response))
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
async fn insurer_hospital_agent_search_handler(
    State(state): State<Arc<SearchAppState>>,
    Json(body): Json<InsurerHospitalAgentSearchRequest>,
) -> Result<Json<InsurerHospitalSearchResponse>, (StatusCode, Json<ErrorResponse>)> {
    let domain = SearchDomain::InsurerHospital;
    if body.insurer_id.trim().is_empty() {
        return Err(json_error(StatusCode::BAD_REQUEST, "insurer_id is empty"));
    }
    if body.queries.is_empty() {
        return Err(json_error(StatusCode::BAD_REQUEST, "queries is empty"));
    }
    let queries: Vec<String> = body
        .queries
        .iter()
        .map(|query| query.trim().to_string())
        .filter(|query| !query.is_empty())
        .collect();
    if queries.is_empty() {
        return Err(json_error(StatusCode::BAD_REQUEST, "queries is empty"));
    }
    for query in &queries {
        validate_request(&HospitalNormalizeRequest {
            name: query.clone(),
            province: body.province.clone(),
            city: body.city.clone(),
            district: body.district.clone(),
            limit: None,
        })
        .map_err(|e| json_error(StatusCode::BAD_REQUEST, e.to_string()))?;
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

    let result = search_insurer_hospitals_for_agent(&state.service, body)
        .map_err(|e| json_error(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    Ok(Json(result))
}

#[cfg(feature = "search")]
async fn insurer_hospital_resolve_relaxed_v2_handler(
    State(state): State<Arc<SearchAppState>>,
    Json(body): Json<InsurerHospitalResolveRequestBody>,
) -> Result<Json<InsurerHospitalResolveTop1HandlerResponse>, (StatusCode, Json<ErrorResponse>)> {
    handle_insurer_hospital_resolve_relaxed(Arc::clone(&state.service), body).await
}

#[cfg(feature = "search")]
async fn handle_insurer_hospital_resolve_relaxed(
    service: Arc<SearchService>,
    body: InsurerHospitalResolveRequestBody,
) -> Result<Json<InsurerHospitalResolveTop1HandlerResponse>, (StatusCode, Json<ErrorResponse>)> {
    match body {
        InsurerHospitalResolveRequestBody::Single(body) => {
            validate_insurer_hospital_resolve_request(&body)
                .map_err(|e| json_error(StatusCode::BAD_REQUEST, e.to_string()))?;
            let service = Arc::clone(&service);
            ensure_resolve_domains_ready(&service)?;
            let record = tokio::task::spawn_blocking(move || resolve_relaxed_top1_with_sqlite_answers(&service, &body))
                .await
                .map_err(|e| json_error(StatusCode::INTERNAL_SERVER_ERROR, format!("resolve task panicked: {e}")))?
                .map_err(|e| json_error(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
            Ok(Json(InsurerHospitalResolveTop1HandlerResponse::Single(record)))
        }
        InsurerHospitalResolveRequestBody::Batch(body) => {
            if body.requests.is_empty() {
                return Err(json_error(StatusCode::BAD_REQUEST, "requests is empty"));
            }
            if body.requests.len() > INSURER_HOSPITAL_RESOLVE_BATCH_MAX_SIZE {
                return Err(json_error(
                    StatusCode::BAD_REQUEST,
                    format!(
                        "requests exceeds max batch size {}",
                        INSURER_HOSPITAL_RESOLVE_BATCH_MAX_SIZE
                    ),
                ));
            }
            for request in &body.requests {
                validate_insurer_hospital_resolve_request(request)
                    .map_err(|e| json_error(StatusCode::BAD_REQUEST, e.to_string()))?;
            }
            ensure_resolve_domains_ready(&service)?;
            let results = resolve_insurer_hospital_relaxed_batch(Arc::clone(&service), body.requests).await?;
            Ok(Json(InsurerHospitalResolveTop1HandlerResponse::Batch(
                InsurerHospitalResolveBatchResponse { results },
            )))
        }
    }
}

#[cfg(feature = "search")]
fn ensure_resolve_domains_ready(service: &SearchService) -> Result<(), (StatusCode, Json<ErrorResponse>)> {
    ensure_resolve_domains_ready_anyhow(service).map_err(|e| json_error(StatusCode::SERVICE_UNAVAILABLE, e.to_string()))
}

#[cfg(feature = "search")]
fn ensure_resolve_domains_ready_anyhow(service: &SearchService) -> anyhow::Result<()> {
    for domain in [SearchDomain::Hospital, SearchDomain::InsurerHospital] {
        if !service.is_loaded(domain) {
            anyhow::bail!("index is not loaded for domain {}", domain.as_str());
        }
        if !service.is_store_loaded(domain) {
            anyhow::bail!("document store is not loaded for domain {}", domain.as_str());
        }
    }
    Ok(())
}

#[cfg(feature = "search")]
fn validate_insurer_hospital_resolve_request(body: &InsurerHospitalResolveRequest) -> anyhow::Result<()> {
    if body.insurer_id.trim().is_empty() {
        anyhow::bail!("insurer_id is empty");
    }
    validate_request(&HospitalNormalizeRequest {
        name: body.name.clone(),
        province: body.province.clone(),
        city: body.city.clone(),
        district: body.district.clone(),
        limit: body.limit,
    })?;
    Ok(())
}

#[cfg(feature = "search")]
async fn resolve_insurer_hospital_relaxed_batch(
    service: Arc<SearchService>,
    requests: Vec<InsurerHospitalResolveRequest>,
) -> Result<Vec<InsurerHospitalResolveTop1Record>, (StatusCode, Json<ErrorResponse>)> {
    let total = requests.len();
    let concurrency = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(4)
        .max(1)
        .min(total);

    let mut pending = requests.into_iter().enumerate();
    let mut join_set = tokio::task::JoinSet::new();
    let mut results = vec![None; total];

    for _ in 0..concurrency {
        let Some((index, request)) = pending.next() else {
            break;
        };
        let service = Arc::clone(&service);
        join_set.spawn_blocking(move || {
            let record = resolve_relaxed_top1_with_sqlite_answers(&service, &request)?;
            Ok::<_, anyhow::Error>((index, record))
        });
    }

    while let Some(result) = join_set.join_next().await {
        let result = result.map_err(|e| {
            json_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("resolve batch task panicked: {e}"),
            )
        })?;
        let (index, record) = result.map_err(|e| json_error(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
        results[index] = Some(record);

        if let Some((next_index, next_request)) = pending.next() {
            let service = Arc::clone(&service);
            join_set.spawn_blocking(move || {
                let record = resolve_relaxed_top1_with_sqlite_answers(&service, &next_request)?;
                Ok::<_, anyhow::Error>((next_index, record))
            });
        }
    }

    results
        .into_iter()
        .map(|record| {
            record
                .map(|record| record)
                .ok_or_else(|| json_error(StatusCode::INTERNAL_SERVER_ERROR, "missing batch resolve result"))
        })
        .collect()
}

#[cfg(feature = "search")]
fn resolve_relaxed_top1_with_sqlite_answers(
    search_service: &SearchService,
    request: &InsurerHospitalResolveRequest,
) -> anyhow::Result<InsurerHospitalResolveTop1Record> {
    if let Some(record) = sqlite_answer_top1_record(search_service, request)? {
        return Ok(record);
    }
    resolve_relaxed_top1(search_service, request)
}

#[cfg(feature = "search")]
fn resolve_relaxed_top1(
    search_service: &SearchService,
    request: &InsurerHospitalResolveRequest,
) -> anyhow::Result<InsurerHospitalResolveTop1Record> {
    #[cfg(debug_assertions)]
    let raw_t0 = std::time::Instant::now();
    let raw_result = search_insurer_hospitals_single_query(
        search_service,
        InsurerHospitalSingleQuerySearchRequest {
            insurer_id: request.insurer_id.clone(),
            name: request.name.clone(),
            province: request.province.clone(),
            city: request.city.clone(),
            district: request.district.clone(),
        },
    )?;
    debug_print!(
        "[resolve_relaxed_top1] insurer_id={} query={:?} raw_candidates={} raw_elapsed={:.3}s",
        request.insurer_id,
        request.name,
        raw_result.candidates.len(),
        raw_t0.elapsed().as_secs_f64()
    );
    if let Some(candidate) = raw_result
        .candidates
        .iter()
        .find(|candidate| candidate_matches_query_safely(&request.name, candidate))
    {
        return Ok(relaxed_top1_record_from_insurer_candidate(
            search_service,
            &request.name,
            candidate,
            None,
        ));
    }

    #[cfg(debug_assertions)]
    let hospital_t0 = std::time::Instant::now();
    let hospital = normalize_hospital(
        search_service,
        HospitalNormalizeRequest {
            name: request.name.clone(),
            province: request.province.clone(),
            city: request.city.clone(),
            district: request.district.clone(),
            limit: request.limit.or(Some(5)),
        },
    )?;
    debug_print!(
        "[resolve_relaxed_top1] insurer_id={} query={:?} hospital_candidates={} hospital_elapsed={:.3}s",
        request.insurer_id,
        request.name,
        hospital.candidates.len(),
        hospital_t0.elapsed().as_secs_f64()
    );
    let hospital_candidates = retain_relaxed_hospital_candidates(&hospital.candidates);
    let hospital_anchors = collect_relaxed_hospital_anchors(&hospital_candidates);

    let mut candidate_pool = raw_result.candidates;
    #[cfg(debug_assertions)]
    let fallback_t0 = std::time::Instant::now();
    let fallback_candidates =
        fallback_insurer_hospital_candidates(search_service, request, &hospital_candidates, &hospital_anchors)?;
    debug_print!(
        "[resolve_relaxed_top1] insurer_id={} query={:?} fallback_candidates={} fallback_elapsed={:.3}s",
        request.insurer_id,
        request.name,
        fallback_candidates.len(),
        fallback_t0.elapsed().as_secs_f64()
    );
    candidate_pool.extend(fallback_candidates);

    #[cfg(debug_assertions)]
    let select_t0 = std::time::Instant::now();
    if let Some(candidate) =
        select_best_relaxed_candidate(request, candidate_pool, &hospital_candidates, &hospital_anchors)
    {
        let safe_hospital_match = hospital_candidates
            .first()
            .is_some_and(|hospital| candidate_matches_hospital_safely(&candidate, hospital));
        let matched_hospital = best_matching_hospital_candidate(&candidate, &hospital_candidates);
        let selected_is_strong = relaxed_candidate_is_strong(&request.name, &candidate, safe_hospital_match);
        debug_print!(
            "[resolve_relaxed_top1] insurer_id={} query={:?} select_best=hit candidate={} strong={} elapsed={:.3}s",
            request.insurer_id,
            request.name,
            format!(
                "{}:{} score={:.2}",
                candidate.insurer_hospital_code, candidate.insurer_hospital_name, candidate.score
            ),
            selected_is_strong,
            select_t0.elapsed().as_secs_f64()
        );
        if selected_is_strong {
            return Ok(relaxed_top1_record_from_insurer_candidate(
                search_service,
                &request.name,
                &candidate,
                matched_hospital,
            ));
        }
        debug_print!(
            "[resolve_relaxed_top1] insurer_id={} query={:?} select_best=weak -> continue_to_best_effort",
            request.insurer_id,
            request.name
        );
    } else {
        debug_print!(
            "[resolve_relaxed_top1] insurer_id={} query={:?} select_best=miss elapsed={:.3}s",
            request.insurer_id,
            request.name,
            select_t0.elapsed().as_secs_f64()
        );
    }

    #[cfg(debug_assertions)]
    let best_effort_t0 = std::time::Instant::now();
    let best_effort =
        best_effort_insurer_hospital_candidate(search_service, request, &hospital_candidates, &hospital_anchors);
    debug_print!(
        "[resolve_relaxed_top1] insurer_id={} query={:?} best_effort_selected={} elapsed={:.3}s",
        request.insurer_id,
        request.name,
        best_effort
            .as_ref()
            .map(|candidate| format!(
                "{}:{} score={:.2}",
                candidate.insurer_hospital_code, candidate.insurer_hospital_name, candidate.score
            ))
            .unwrap_or_else(|| "None".to_string()),
        best_effort_t0.elapsed().as_secs_f64()
    );

    Ok(best_effort
        .map(|candidate| {
            let matched_hospital = best_matching_hospital_candidate(&candidate, &hospital_candidates);
            relaxed_top1_record_from_insurer_candidate(search_service, &request.name, &candidate, matched_hospital)
        })
        .unwrap_or_else(empty_top1_record))
}

#[cfg(feature = "search")]
fn relaxed_candidate_is_strong(
    query: &str,
    candidate: &InsurerHospitalSearchCandidate,
    safe_hospital_match: bool,
) -> bool {
    candidate_matches_query_safely(query, candidate) || safe_hospital_match
}

#[cfg(feature = "search")]
fn sqlite_answer_top1_record(
    search_service: &SearchService,
    request: &InsurerHospitalResolveRequest,
) -> anyhow::Result<Option<InsurerHospitalResolveTop1Record>> {
    let Some(index) = sqlite_v2_insurer_answer_index(search_service.settings())? else {
        return Ok(None);
    };
    let Some(answer) = index.get_insurer_hospital_answer(&request.insurer_id, &request.name)? else {
        return Ok(None);
    };
    let matched_doc = index.get_insurer_hospital_document(&answer.matched_insurer_hospital_id)?;
    let payload = matched_doc
        .as_ref()
        .map(|doc| &doc.payload)
        .cloned()
        .unwrap_or_else(|| Value::Object(Default::default()));
    let level = payload_text(&payload, &["lv", "level"]);
    let (tier, rating) = split_level_and_rating(level.as_deref());

    Ok(Some(InsurerHospitalResolveTop1Record {
        hospital_code: answer.matched_insurer_hospital_code,
        hospital_name: answer.matched_insurer_hospital_name,
        province: payload_text(&payload, &["pv", "province"]).unwrap_or_default(),
        city: payload_text(&payload, &["ct", "city"]).unwrap_or_default(),
        district: payload_text(&payload, &["dt", "district"]).unwrap_or_default(),
        type_: payload_text(&payload, &["ow", "ownership"]).unwrap_or_default(),
        tier,
        rating,
        score: Some(100),
    }))
}

#[cfg(feature = "search")]
#[cfg(feature = "search")]
fn sqlite_v2_insurer_answer_index(
    settings: &crate::search::settings::SearchSettings,
) -> anyhow::Result<Option<Arc<InsurerHospitalStore>>> {
    static CACHE: OnceLock<Mutex<HashMap<PathBuf, Arc<InsurerHospitalStore>>>> = OnceLock::new();

    let index_dir = settings.sqlite_index_dir(SearchDomain::InsurerHospital);
    if !index_dir.join("index.sqlite3").exists() {
        return Ok(None);
    }

    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    {
        let guard = cache.lock().expect("v2 answer index cache lock poisoned");
        if let Some(index) = guard.get(&index_dir) {
            return Ok(Some(Arc::clone(index)));
        }
    }

    let index = Arc::new(InsurerHospitalStore::open_in_dir(&index_dir)?);
    let mut guard = cache.lock().expect("v2 answer index cache lock poisoned");
    Ok(Some(Arc::clone(
        guard.entry(index_dir).or_insert_with(|| Arc::clone(&index)),
    )))
}

#[cfg(feature = "search")]
fn base_top1_record_from_insurer_candidate(
    query: &str,
    candidate: &InsurerHospitalSearchCandidate,
) -> InsurerHospitalResolveTop1Record {
    let level = payload_text(&candidate.payload, &["lv", "level"]);
    let (tier, rating) = split_level_and_rating(level.as_deref());
    InsurerHospitalResolveTop1Record {
        hospital_code: candidate.insurer_hospital_code.clone(),
        hospital_name: candidate.insurer_hospital_name.clone(),
        province: payload_text(&candidate.payload, &["pv", "province"]).unwrap_or_default(),
        city: payload_text(&candidate.payload, &["ct", "city"]).unwrap_or_default(),
        district: payload_text(&candidate.payload, &["dt", "district"]).unwrap_or_default(),
        type_: payload_text(&candidate.payload, &["ow", "ownership"]).unwrap_or_default(),
        tier,
        rating,
        score: Some(insurer_candidate_confidence_score(query, candidate)),
    }
}

#[cfg(feature = "search")]
fn relaxed_top1_record_from_insurer_candidate(
    search_service: &SearchService,
    query: &str,
    candidate: &InsurerHospitalSearchCandidate,
    known_hospital: Option<&HospitalCandidate>,
) -> InsurerHospitalResolveTop1Record {
    let mut record = base_top1_record_from_insurer_candidate(query, candidate);
    if let Some(hospital) = known_hospital
        .filter(|hospital| candidate_matches_hospital_safely(candidate, hospital))
        .cloned()
        .or_else(|| relaxed_hospital_top1_for_candidate(search_service, candidate))
    {
        if record.province.trim().is_empty() {
            if let Some(province) = payload_text(&hospital.payload, &["pv", "province"]) {
                record.province = province;
            }
        }
        if record.city.trim().is_empty() {
            if let Some(city) = payload_text(&hospital.payload, &["ct", "city"]) {
                record.city = city;
            }
        }
        if record.district.trim().is_empty() {
            if let Some(district) = payload_text(&hospital.payload, &["dt", "district"]) {
                record.district = district;
            }
        }
        let hospital_level = payload_text(&hospital.payload, &["lv", "level"]);
        let (hospital_tier, hospital_rating) = split_level_and_rating(hospital_level.as_deref());
        if let Some(type_) = payload_text(&hospital.payload, &["ow", "ownership"]) {
            record.type_ = type_;
        }
        if hospital_level.is_some() {
            record.tier = hospital_tier;
            record.rating = hospital_rating;
        }
    }
    record
}

#[cfg(feature = "search")]
fn relaxed_hospital_top1_for_candidate(
    search_service: &SearchService,
    candidate: &InsurerHospitalSearchCandidate,
) -> Option<HospitalCandidate> {
    let province = payload_text(&candidate.payload, &["pv", "province"]);
    let city = payload_text(&candidate.payload, &["ct", "city"]);
    let district = payload_text(&candidate.payload, &["dt", "district"]);

    for name in candidate_hospital_lookup_names(candidate) {
        let response = normalize_hospital(
            search_service,
            HospitalNormalizeRequest {
                name,
                province: province.clone(),
                city: city.clone(),
                district: district.clone(),
                limit: Some(5),
            },
        )
        .ok()?;
        let Some(top1) = response.candidates.first() else {
            continue;
        };
        if candidate_matches_hospital_safely(candidate, top1) {
            return Some(top1.clone());
        }
    }

    None
}

#[cfg(feature = "search")]
fn candidate_hospital_lookup_names(candidate: &InsurerHospitalSearchCandidate) -> Vec<String> {
    let mut names = Vec::new();
    if let Some(standard_name) = candidate.standard_hospital_name.as_deref() {
        push_unique_query(&mut names, standard_name);
    }
    push_unique_query(&mut names, &candidate.insurer_hospital_name);
    names
}

#[cfg(feature = "search")]
fn candidate_matches_hospital_safely(candidate: &InsurerHospitalSearchCandidate, hospital: &HospitalCandidate) -> bool {
    let mut hospital_names = Vec::with_capacity(1 + hospital.aliases.len());
    hospital_names.push(hospital.name.as_str());
    hospital_names.extend(hospital.aliases.iter().map(String::as_str));

    candidate_hospital_lookup_names(candidate)
        .into_iter()
        .any(|candidate_name| {
            hospital_names
                .iter()
                .any(|hospital_name| is_absolutely_safe_hospital_conversion(&candidate_name, hospital_name))
        })
}

#[cfg(feature = "search")]
fn candidate_matches_hospital_location(
    candidate: &InsurerHospitalSearchCandidate,
    hospital: &HospitalCandidate,
) -> bool {
    request_location_match_level(
        payload_text(&hospital.payload, &["pv", "province"]).as_deref(),
        payload_text(&hospital.payload, &["ct", "city"]).as_deref(),
        payload_text(&hospital.payload, &["dt", "district"]).as_deref(),
        &candidate.payload,
    ) >= LocationMatchLevel::ExactCity
}

#[cfg(feature = "search")]
fn retain_relaxed_hospital_candidates(candidates: &[HospitalCandidate]) -> Vec<HospitalCandidate> {
    let Some(top) = candidates.first() else {
        return Vec::new();
    };
    let min_score = top.score.saturating_sub(8);
    candidates
        .iter()
        .take(RELAXED_HOSPITAL_TOPK)
        .filter(|candidate| candidate.score >= min_score)
        .cloned()
        .collect()
}

#[cfg(feature = "search")]
fn collect_relaxed_hospital_anchors(hospital_candidates: &[HospitalCandidate]) -> Vec<HospitalAnchor> {
    let mut anchors = Vec::new();
    for (index, hospital) in hospital_candidates.iter().enumerate() {
        push_relaxed_hospital_anchor(
            &mut anchors,
            HospitalAnchor {
                hospital_rank: index,
                hospital_score: hospital.score,
                hospital_name: hospital.name.clone(),
                kind: HospitalAnchorKind::Canonical,
            },
        );
        for alias in &hospital.aliases {
            if !is_safe_hospital_anchor_alias(&hospital.name, alias) {
                continue;
            }
            push_relaxed_hospital_anchor(
                &mut anchors,
                HospitalAnchor {
                    hospital_rank: index,
                    hospital_score: hospital.score,
                    hospital_name: alias.clone(),
                    kind: HospitalAnchorKind::Alias,
                },
            );
        }
    }
    anchors
}

#[cfg(feature = "search")]
fn is_safe_hospital_anchor_alias(canonical_name: &str, alias: &str) -> bool {
    let canonical_name = canonical_name.trim();
    let alias = alias.trim();
    if canonical_name.is_empty() || alias.is_empty() {
        return false;
    }
    normalize_text(canonical_name) == normalize_text(alias)
        || is_absolutely_safe_hospital_conversion(canonical_name, alias)
}

#[cfg(feature = "search")]
fn push_relaxed_hospital_anchor(anchors: &mut Vec<HospitalAnchor>, anchor: HospitalAnchor) {
    let trimmed = anchor.hospital_name.trim();
    if trimmed.is_empty() || anchors.iter().any(|existing| existing.hospital_name == trimmed) {
        return;
    }
    anchors.push(HospitalAnchor {
        hospital_name: trimmed.to_string(),
        ..anchor
    });
}

#[cfg(feature = "search")]
fn best_matching_hospital_candidate<'a>(
    candidate: &InsurerHospitalSearchCandidate,
    hospital_candidates: &'a [HospitalCandidate],
) -> Option<&'a HospitalCandidate> {
    hospital_candidates
        .iter()
        .find(|hospital| candidate_matches_hospital_safely(candidate, hospital))
        .or_else(|| {
            let anchors = collect_relaxed_hospital_anchors(hospital_candidates);
            let best = best_anchor_match_for_candidate(candidate, &anchors)?;
            hospital_candidates.get(best.hospital_rank)
        })
}

#[cfg(feature = "search")]
fn fallback_insurer_hospital_candidates(
    search_service: &SearchService,
    request: &InsurerHospitalResolveRequest,
    hospital_candidates: &[HospitalCandidate],
    hospital_anchors: &[HospitalAnchor],
) -> anyhow::Result<Vec<InsurerHospitalSearchCandidate>> {
    let contexts = unique_relaxed_contexts(request);
    let mut bm25_queries_used = 0_usize;
    let mut candidates = Vec::new();
    'query_loop: for (query_index, anchor) in hospital_anchors.iter().enumerate() {
        for (province, city, district, relax_level) in &contexts {
            if bm25_queries_used >= MAX_RELAXED_FALLBACK_BM25_QUERIES {
                break 'query_loop;
            }
            if query_index > 0 && *relax_level >= 2 {
                continue;
            }
            if query_index > 1 && *relax_level >= 1 {
                continue;
            }
            bm25_queries_used += 1;
            #[cfg(debug_assertions)]
            let query_t0 = std::time::Instant::now();
            let result = search_insurer_hospitals_single_query_without_rewrite(
                search_service,
                InsurerHospitalSingleQuerySearchRequest {
                    insurer_id: request.insurer_id.clone(),
                    name: anchor.hospital_name.clone(),
                    province: province.clone(),
                    city: city.clone(),
                    district: district.clone(),
                },
            )?;
            debug_print!(
                "[fallback] query_index={} relax_level={} query={:?} ctx=({:?},{:?},{:?}) elapsed={:.3}s top3={:?}",
                query_index,
                relax_level,
                anchor.hospital_name,
                province,
                city,
                district,
                query_t0.elapsed().as_secs_f64(),
                result
                    .candidates
                    .iter()
                    .take(3)
                    .map(|candidate| format!(
                        "{}:{} score={:.2}",
                        candidate.insurer_hospital_code, candidate.insurer_hospital_name, candidate.score
                    ))
                    .collect::<Vec<_>>()
            );
            for candidate in result
                .candidates
                .into_iter()
                .filter(|candidate| candidate.insurer_hospital_code != NO_HOSPITAL_CODE)
                .take(3)
            {
                let is_strong = candidate_matches_query_safely(&anchor.hospital_name, &candidate)
                    || hospital_candidates
                        .iter()
                        .any(|hospital| candidate_matches_hospital_safely(&candidate, hospital));
                candidates.push(candidate);
                if is_strong {
                    break 'query_loop;
                }
            }
        }
    }

    Ok(candidates)
}

#[cfg(feature = "search")]
fn unique_relaxed_contexts(
    request: &InsurerHospitalResolveRequest,
) -> Vec<(Option<String>, Option<String>, Option<String>, i32)> {
    let mut contexts = Vec::new();
    for (province, city, district, relax_level) in [
        (
            request.province.clone(),
            request.city.clone(),
            request.district.clone(),
            0_i32,
        ),
        (request.province.clone(), request.city.clone(), None, 1_i32),
        (request.province.clone(), None, None, 2_i32),
        (None, None, None, 3_i32),
    ] {
        if contexts
            .iter()
            .any(|(pv, ct, dt, _)| *pv == province && *ct == city && *dt == district)
        {
            continue;
        }
        contexts.push((province, city, district, relax_level));
    }
    contexts
}

#[cfg(feature = "search")]
fn best_effort_insurer_hospital_candidate(
    search_service: &SearchService,
    request: &InsurerHospitalResolveRequest,
    hospital_candidates: &[HospitalCandidate],
    hospital_anchors: &[HospitalAnchor],
) -> Option<InsurerHospitalSearchCandidate> {
    let mut queries = Vec::new();
    push_unique_query(&mut queries, &request.name);
    for anchor in hospital_anchors {
        push_unique_query(&mut queries, &anchor.hospital_name);
    }

    let contexts = unique_relaxed_contexts(request);
    debug_print!(
        "[best_effort] query={:?} insurer_id={} hospital_top1={:?} queries={:?} contexts={:?}",
        request.name,
        request.insurer_id,
        hospital_candidates.first().map(|hospital| hospital.name.as_str()),
        queries,
        contexts
    );
    let mut bm25_queries_used = 0_usize;
    let mut candidate_pool = Vec::new();

    'query_loop: for (query_index, query) in queries.into_iter().enumerate() {
        for (province, city, district, relax_level) in &contexts {
            if bm25_queries_used >= MAX_RELAXED_BEST_EFFORT_BM25_QUERIES {
                break 'query_loop;
            }
            if query_index > 0 && *relax_level >= 2 {
                continue;
            }

            bm25_queries_used += 1;
            let result = search_insurer_hospitals_single_query_without_rewrite(
                search_service,
                InsurerHospitalSingleQuerySearchRequest {
                    insurer_id: request.insurer_id.clone(),
                    name: query.clone(),
                    province: province.clone(),
                    city: city.clone(),
                    district: district.clone(),
                },
            )
            .ok()?;
            debug_print!(
                "[best_effort] query_index={} relax_level={} query={:?} ctx=({:?},{:?},{:?}) top3={:?}",
                query_index,
                relax_level,
                query,
                province,
                city,
                district,
                result
                    .candidates
                    .iter()
                    .take(3)
                    .map(|candidate| format!(
                        "{}:{} score={:.2}",
                        candidate.insurer_hospital_code, candidate.insurer_hospital_name, candidate.score
                    ))
                    .collect::<Vec<_>>()
            );

            let mut added = false;
            for candidate in result
                .candidates
                .into_iter()
                .filter(|candidate| candidate.insurer_hospital_code != NO_HOSPITAL_CODE)
                .take(3)
            {
                let is_strong = candidate_matches_query_safely(&request.name, &candidate)
                    || hospital_candidates
                        .iter()
                        .any(|hospital| candidate_matches_hospital_safely(&candidate, hospital));
                debug_print!(
                    "[best_effort] add candidate={} strong={} location={:?}",
                    format!(
                        "{}:{} score={:.2}",
                        candidate.insurer_hospital_code, candidate.insurer_hospital_name, candidate.score
                    ),
                    is_strong,
                    request_location_match_level(
                        request.province.as_deref(),
                        request.city.as_deref(),
                        request.district.as_deref(),
                        &candidate.payload,
                    )
                );
                candidate_pool.push(candidate);
                added = true;
                if is_strong {
                    break 'query_loop;
                }
            }

            if added && query_index == 0 && *relax_level == 0 {
                continue;
            }
        }
    }

    debug_print!(
        "[best_effort] candidate_pool={:?}",
        candidate_pool
            .iter()
            .map(|candidate| format!(
                "{}:{} score={:.2}",
                candidate.insurer_hospital_code, candidate.insurer_hospital_name, candidate.score
            ))
            .collect::<Vec<_>>()
    );
    let selected = select_best_relaxed_candidate(request, candidate_pool, hospital_candidates, hospital_anchors);
    debug_print!(
        "[best_effort] selected={:?}",
        selected.as_ref().map(|candidate| format!(
            "{}:{} score={:.2}",
            candidate.insurer_hospital_code, candidate.insurer_hospital_name, candidate.score
        ))
    );
    selected
}

#[cfg(feature = "search")]
fn select_best_relaxed_candidate(
    request: &InsurerHospitalResolveRequest,
    candidates: Vec<InsurerHospitalSearchCandidate>,
    hospital_candidates: &[HospitalCandidate],
    hospital_anchors: &[HospitalAnchor],
) -> Option<InsurerHospitalSearchCandidate> {
    let mut ranked = rank_relaxed_candidates(request, hospital_candidates, hospital_anchors, candidates);
    ranked.truncate(RELAXED_FINALIST_LIMIT);
    let top = ranked.first()?;
    let decision = decide_relaxed_top_candidate(top, ranked.get(1));
    if decision == AcceptState::Reject {
        return None;
    }
    Some(ranked.remove(0).candidate)
}

#[cfg(feature = "search")]
fn dedup_relaxed_candidates(candidates: Vec<InsurerHospitalSearchCandidate>) -> Vec<InsurerHospitalSearchCandidate> {
    let mut by_id: std::collections::HashMap<String, InsurerHospitalSearchCandidate> = std::collections::HashMap::new();
    for candidate in candidates {
        let key = candidate.id.clone();
        match by_id.get(&key) {
            Some(existing)
                if existing.score > candidate.score
                    || (existing.score == candidate.score
                        && existing.insurer_hospital_name.len() <= candidate.insurer_hospital_name.len()) => {}
            _ => {
                by_id.insert(key, candidate);
            }
        }
    }
    by_id.into_values().collect()
}

#[cfg(feature = "search")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum HospitalAnchorKind {
    Alias,
    Canonical,
}

#[cfg(feature = "search")]
#[derive(Debug, Clone)]
struct HospitalAnchor {
    hospital_rank: usize,
    hospital_score: u8,
    hospital_name: String,
    kind: HospitalAnchorKind,
}

#[cfg(feature = "search")]
#[derive(Debug, Clone)]
struct RelaxedAnchorMatch {
    hospital_rank: usize,
    hospital_score: u8,
    anchor_name: String,
    anchor_kind: HospitalAnchorKind,
    strength: NameMatchStrength,
    safe_match: bool,
}

#[cfg(feature = "search")]
#[cfg(feature = "search")]
struct RelaxedRankedCandidate {
    candidate: InsurerHospitalSearchCandidate,
    accept_state: AcceptState,
    safe_query_match: bool,
    safe_hospital_match: bool,
    location_match_level: LocationMatchLevel,
    query_embedded_location_match_level: LocationMatchLevel,
}

#[cfg(feature = "search")]
fn rank_relaxed_candidates(
    request: &InsurerHospitalResolveRequest,
    hospital_candidates: &[HospitalCandidate],
    hospital_anchors: &[HospitalAnchor],
    candidates: Vec<InsurerHospitalSearchCandidate>,
) -> Vec<RelaxedRankedCandidate> {
    let mut ranked = dedup_relaxed_candidates(candidates)
        .into_iter()
        .map(|candidate| build_relaxed_ranked_candidate(request, hospital_candidates, hospital_anchors, candidate))
        .filter(|candidate| candidate.accept_state != AcceptState::Reject)
        .collect::<Vec<_>>();

    ranked.sort_by(|left, right| compare_relaxed_ranked_candidates(request, left, right));
    debug_print!(
        "[relaxed_ranked] query={:?} top={:?}",
        request.name,
        ranked
            .iter()
            .take(10)
            .map(|ranked| {
                let strength = query_candidate_grouped_token_rerank_score(&request.name, &ranked.candidate);
                let branch_like = ranked
                    .candidate
                    .insurer_hospital_name
                    .contains("分院")
                    || ranked.candidate.insurer_hospital_name.contains("分部")
                    || ranked.candidate.insurer_hospital_name.contains("院区")
                    || ranked.candidate.insurer_hospital_name.contains("门诊部")
                    || ranked.candidate.insurer_hospital_name.contains("社区卫生服务站")
                    || ranked.candidate.insurer_hospital_name.contains("社区卫生服务中心")
                    || ranked.candidate.insurer_hospital_name.contains("卫生服务站")
                    || ranked.candidate.insurer_hospital_name.contains("卫生服务中心");
                let weighted = grouped_token_rerank_score_value(strength, branch_like);
                format!(
                    "{}:{} exact={} full={} match={}/{} distinct={}/{} rule={} edit={} group_edit={} composite={} weighted={} safe_query={} safe_hospital={} location={:?} score={:.2}",
                    ranked.candidate.insurer_hospital_code,
                    ranked.candidate.insurer_hospital_name,
                    strength.exact_rank,
                    strength.full_match,
                    strength.match_count,
                    strength.total_count,
                    strength.distinctive_match_count,
                    strength.distinctive_total_count,
                    strength.rule_score,
                    strength.edit_similarity,
                    strength.group_edit_score,
                    strength.composite_score,
                    weighted,
                    ranked.safe_query_match,
                    ranked.safe_hospital_match,
                    ranked.location_match_level,
                    ranked.candidate.score
                )
            })
            .collect::<Vec<_>>()
    );
    ranked
}

#[cfg(feature = "search")]
fn accept_state_rank(state: AcceptState) -> u8 {
    match state {
        AcceptState::Reject => 0,
        AcceptState::CandidateOnly => 1,
        AcceptState::AutoAccept => 2,
    }
}

#[cfg(feature = "search")]
fn build_relaxed_ranked_candidate(
    request: &InsurerHospitalResolveRequest,
    hospital_candidates: &[HospitalCandidate],
    hospital_anchors: &[HospitalAnchor],
    candidate: InsurerHospitalSearchCandidate,
) -> RelaxedRankedCandidate {
    let safe_query_match = candidate_matches_query_safely(&request.name, &candidate);
    let top_hospital = hospital_candidates.first();
    let safe_hospital_match =
        top_hospital.is_some_and(|hospital| candidate_matches_hospital_safely(&candidate, hospital));
    let top_hospital_location_match =
        top_hospital.is_some_and(|hospital| candidate_matches_hospital_location(&candidate, hospital));
    let request_location_match_level = request_location_match_level(
        request.province.as_deref(),
        request.city.as_deref(),
        request.district.as_deref(),
        &candidate.payload,
    );
    let query_embedded_location_match_level = query_embedded_location_match_level(&request.name, &candidate.payload);
    let effective_query_embedded_location_match_level = if (safe_hospital_match || top_hospital_location_match)
        && query_embedded_location_match_level == LocationMatchLevel::Conflict
    {
        // Query names like "广州中医药大学深圳医院（福田）" can carry an organization prefix
        // that is not the hospital's actual city. If the candidate safely matches the
        // normalized hospital top1, or at least shares the top hospital's own location,
        // do not let the query-embedded location override that.
        LocationMatchLevel::Unknown
    } else {
        query_embedded_location_match_level
    };
    let location_match_level = merge_location_match_levels(
        request_location_match_level,
        effective_query_embedded_location_match_level,
    );

    let _ = hospital_anchors;
    let accept_state = relaxed_candidate_accept_state(location_match_level, safe_query_match);

    RelaxedRankedCandidate {
        candidate,
        accept_state,
        safe_query_match,
        safe_hospital_match,
        location_match_level,
        query_embedded_location_match_level: effective_query_embedded_location_match_level,
    }
}

#[cfg(feature = "search")]
fn compare_relaxed_ranked_candidates(
    request: &InsurerHospitalResolveRequest,
    left: &RelaxedRankedCandidate,
    right: &RelaxedRankedCandidate,
) -> std::cmp::Ordering {
    let left_name_len = left.candidate.insurer_hospital_name.chars().count();
    let right_name_len = right.candidate.insurer_hospital_name.chars().count();

    accept_state_rank(right.accept_state)
        .cmp(&accept_state_rank(left.accept_state))
        .then_with(|| compare_candidates_by_grouped_token_rerank(&request.name, &left.candidate, &right.candidate))
        .then_with(|| right.safe_query_match.cmp(&left.safe_query_match))
        .then_with(|| right.safe_hospital_match.cmp(&left.safe_hospital_match))
        .then_with(|| right.location_match_level.cmp(&left.location_match_level))
        .then_with(|| {
            right
                .query_embedded_location_match_level
                .cmp(&left.query_embedded_location_match_level)
        })
        .then_with(|| right.candidate.score.total_cmp(&left.candidate.score))
        .then_with(|| left_name_len.cmp(&right_name_len))
        .then_with(|| {
            left.candidate
                .insurer_hospital_code
                .cmp(&right.candidate.insurer_hospital_code)
        })
        .then_with(|| left.candidate.id.cmp(&right.candidate.id))
}

#[cfg(feature = "search")]
fn relaxed_candidate_accept_state(location_match_level: LocationMatchLevel, safe_query_match: bool) -> AcceptState {
    if location_match_level == LocationMatchLevel::Conflict {
        return AcceptState::Reject;
    }

    if safe_query_match {
        return AcceptState::AutoAccept;
    }
    AcceptState::CandidateOnly
}

#[cfg(feature = "search")]
fn merge_location_match_levels(left: LocationMatchLevel, right: LocationMatchLevel) -> LocationMatchLevel {
    if left == LocationMatchLevel::Conflict || right == LocationMatchLevel::Conflict {
        return LocationMatchLevel::Conflict;
    }
    left.max(right)
}

#[cfg(feature = "search")]
fn compare_relaxed_anchor_matches(
    left: &Option<RelaxedAnchorMatch>,
    right: &Option<RelaxedAnchorMatch>,
) -> std::cmp::Ordering {
    match (left, right) {
        (Some(left), Some(right)) => right
            .safe_match
            .cmp(&left.safe_match)
            .then_with(|| (right.strength.exact_rank <= 1).cmp(&(left.strength.exact_rank <= 1)))
            .then_with(|| right.anchor_kind.cmp(&left.anchor_kind))
            .then_with(|| right.strength.full_match.cmp(&left.strength.full_match))
            .then_with(|| right.strength.match_count.cmp(&left.strength.match_count))
            .then_with(|| {
                right
                    .strength
                    .distinctive_match_count
                    .cmp(&left.strength.distinctive_match_count)
            })
            .then_with(|| right.strength.group_edit_score.cmp(&left.strength.group_edit_score))
            .then_with(|| right.strength.composite_score.cmp(&left.strength.composite_score))
            .then_with(|| left.hospital_rank.cmp(&right.hospital_rank))
            .then_with(|| right.hospital_score.cmp(&left.hospital_score))
            .then_with(|| left.anchor_name.cmp(&right.anchor_name)),
        (Some(_), None) => std::cmp::Ordering::Less,
        (None, Some(_)) => std::cmp::Ordering::Greater,
        (None, None) => std::cmp::Ordering::Equal,
    }
}

#[cfg(feature = "search")]
fn candidate_matches_anchor_safely(anchor_name: &str, candidate: &InsurerHospitalSearchCandidate) -> bool {
    query_candidate_is_exact_or_admin_light(anchor_name, candidate)
        || is_absolutely_safe_hospital_conversion(anchor_name, &candidate.insurer_hospital_name)
        || candidate
            .standard_hospital_name
            .as_deref()
            .is_some_and(|name| is_absolutely_safe_hospital_conversion(anchor_name, name))
}

#[cfg(feature = "search")]
fn best_anchor_match_for_candidate(
    candidate: &InsurerHospitalSearchCandidate,
    anchors: &[HospitalAnchor],
) -> Option<RelaxedAnchorMatch> {
    anchors
        .iter()
        .map(|anchor| RelaxedAnchorMatch {
            hospital_rank: anchor.hospital_rank,
            hospital_score: anchor.hospital_score,
            anchor_name: anchor.hospital_name.clone(),
            anchor_kind: anchor.kind,
            strength: query_candidate_strength(&anchor.hospital_name, candidate),
            safe_match: candidate_matches_anchor_safely(&anchor.hospital_name, candidate),
        })
        .max_by(|left, right| compare_relaxed_anchor_matches(&Some(left.clone()), &Some(right.clone())).reverse())
}

#[cfg(feature = "search")]
fn decide_relaxed_top_candidate(top: &RelaxedRankedCandidate, second: Option<&RelaxedRankedCandidate>) -> AcceptState {
    if top.accept_state == AcceptState::Reject {
        return AcceptState::Reject;
    }

    if top.safe_query_match {
        return AcceptState::AutoAccept;
    }

    let Some(second) = second else {
        return AcceptState::CandidateOnly;
    };

    if top.location_match_level > second.location_match_level
        && top.location_match_level >= LocationMatchLevel::ExactCity
    {
        AcceptState::AutoAccept
    } else {
        AcceptState::CandidateOnly
    }
}

#[cfg(feature = "search")]
fn insurer_candidate_confidence_score(query: &str, candidate: &InsurerHospitalSearchCandidate) -> i32 {
    if candidate.source == RELAXED_SOFT_TOP1_SOURCE {
        return 50;
    }
    if is_absolutely_safe_hospital_conversion(query, &candidate.insurer_hospital_name)
        || candidate
            .standard_hospital_name
            .as_deref()
            .is_some_and(|name| is_absolutely_safe_hospital_conversion(query, name))
    {
        100
    } else if query_embedded_location_match_level(query, &candidate.payload) == LocationMatchLevel::Conflict {
        50
    } else {
        70
    }
}

#[cfg(feature = "search")]
fn candidate_matches_query_safely(query: &str, candidate: &InsurerHospitalSearchCandidate) -> bool {
    query_candidate_is_exact_or_admin_light(query, candidate)
        || is_absolutely_safe_hospital_conversion(query, &candidate.insurer_hospital_name)
        || candidate
            .standard_hospital_name
            .as_deref()
            .is_some_and(|name| is_absolutely_safe_hospital_conversion(query, name))
}

#[cfg(feature = "search")]
fn empty_top1_record() -> InsurerHospitalResolveTop1Record {
    InsurerHospitalResolveTop1Record {
        hospital_code: String::new(),
        hospital_name: String::new(),
        province: String::new(),
        city: String::new(),
        district: String::new(),
        type_: String::new(),
        tier: None,
        rating: None,
        score: None,
    }
}

fn push_unique_query(queries: &mut Vec<String>, value: &str) {
    let trimmed = value.trim();
    if trimmed.is_empty() || queries.iter().any(|existing| existing == trimmed) {
        return;
    }
    queries.push(trimmed.to_string());
}

#[cfg(feature = "search")]
fn payload_text(payload: &Value, keys: &[&str]) -> Option<String> {
    let Value::Object(map) = payload else {
        return None;
    };
    keys.iter().find_map(|key| {
        map.get(*key).and_then(|value| match value {
            Value::String(text) => {
                let trimmed = text.trim();
                (!trimmed.is_empty()).then(|| trimmed.to_string())
            }
            Value::Number(number) => Some(number.to_string()),
            Value::Bool(flag) => Some(flag.to_string()),
            _ => None,
        })
    })
}

#[cfg(feature = "search")]
fn split_level_and_rating(level: Option<&str>) -> (Option<String>, Option<String>) {
    let Some(level) = level.map(str::trim).filter(|value| !value.is_empty()) else {
        return (None, None);
    };
    for suffix in ["甲等", "乙等", "丙等", "特等"] {
        if let Some(prefix) = level.strip_suffix(suffix) {
            let tier = prefix.trim();
            if tier.is_empty() {
                return (Some(level.to_string()), None);
            }
            return (Some(tier.to_string()), Some(suffix.to_string()));
        }
    }
    (Some(level.to_string()), None)
}

#[cfg(all(test, feature = "search"))]
mod tests {
    use std::{path::PathBuf, sync::Arc, time::Instant};

    use serde_json::json;

    use crate::search::{
        bm25::SearchService,
        domain::SearchDomain,
        hospital_resolver::{normalize_hospital, HospitalCandidate, HospitalMatchDetails, HospitalNormalizeRequest},
        insurer_hospital_map::{
            import_from_file, resolve_insurer_hospital, search_insurer_hospitals_single_query, AcceptState,
            InsurerHospitalMapImportRequest, InsurerHospitalResolveRequest, InsurerHospitalSearchCandidate,
            InsurerHospitalSingleQuerySearchRequest, LocationMatchLevel,
        },
        settings::SearchSettings,
    };

    use super::{
        fallback_insurer_hospital_candidates, insurer_candidate_confidence_score, resolve_relaxed_top1,
        resolve_relaxed_top1_with_sqlite_answers,
    };

    #[test]
    fn test_unique_relaxed_contexts_deduplicates_empty_location_contexts() {
        let request = InsurerHospitalResolveRequest {
            insurer_id: "zj".to_string(),
            name: "石门县妇幼保健计划生育服务中心".to_string(),
            province: None,
            city: None,
            district: None,
            limit: Some(5),
        };

        let contexts = super::unique_relaxed_contexts(&request);
        assert_eq!(contexts.len(), 1);
        assert_eq!(contexts[0], (None, None, None, 0));
    }

    #[test]
    fn test_collect_relaxed_hospital_anchors_keeps_only_safe_aliases() {
        let hospitals = vec![
            HospitalCandidate {
                id: "h1".to_string(),
                name: "北京中医医院延庆医院（北京市延庆区中医医院）".to_string(),
                aliases: vec!["北京市延庆区中医医院".to_string(), "北京中医医院延庆医院".to_string()],
                confidence: 0.95,
                score: 95,
                match_details: HospitalMatchDetails {
                    name_match: 1.0,
                    alias_match: 1.0,
                    province_match: true,
                    city_match: true,
                },
                reasons: Vec::new(),
                payload: json!({}),
            },
            HospitalCandidate {
                id: "h2".to_string(),
                name: "广州市第八人民医院(嘉禾院区)".to_string(),
                aliases: vec!["广州市第八人民医院".to_string(), "嘉禾院区".to_string()],
                confidence: 0.86,
                score: 86,
                match_details: HospitalMatchDetails {
                    name_match: 0.8,
                    alias_match: 0.0,
                    province_match: true,
                    city_match: true,
                },
                reasons: Vec::new(),
                payload: json!({}),
            },
        ];

        let anchors = super::collect_relaxed_hospital_anchors(&hospitals);
        let anchor_names = anchors
            .into_iter()
            .map(|anchor| anchor.hospital_name)
            .collect::<Vec<_>>();

        assert!(anchor_names.contains(&"北京中医医院延庆医院（北京市延庆区中医医院）".to_string()));
        assert!(anchor_names.contains(&"北京市延庆区中医医院".to_string()));
        assert!(anchor_names.contains(&"北京中医医院延庆医院".to_string()));
        assert!(anchor_names.contains(&"广州市第八人民医院(嘉禾院区)".to_string()));
        assert!(!anchor_names.contains(&"广州市第八人民医院".to_string()));
        assert!(!anchor_names.contains(&"嘉禾院区".to_string()));
    }

    #[test]
    fn test_insurer_candidate_confidence_score_uses_safe_binary_buckets() {
        let safe_candidate = InsurerHospitalSearchCandidate {
            id: "zj\tA010".to_string(),
            canonical_code: "A010".to_string(),
            insurer_hospital_code: "A010".to_string(),
            insurer_hospital_name: "石门县妇幼保健院".to_string(),
            standard_hospital_id: None,
            standard_hospital_name: Some("石门县妇幼保健院".to_string()),
            source: "test".to_string(),
            score: 88.0,
            payload: json!({}),
        };
        let unsafe_candidate = InsurerHospitalSearchCandidate {
            id: "zj\tA011".to_string(),
            canonical_code: "A011".to_string(),
            insurer_hospital_code: "A011".to_string(),
            insurer_hospital_name: "广州市南沙区人民医院".to_string(),
            standard_hospital_id: None,
            standard_hospital_name: None,
            source: "test".to_string(),
            score: 91.0,
            payload: json!({
                "pv": "广东省",
                "ct": "广州市",
                "dt": "南沙区"
            }),
        };

        assert_eq!(
            insurer_candidate_confidence_score("石门县妇幼保健计划生育服务中心", &safe_candidate),
            100
        );
        assert_eq!(
            insurer_candidate_confidence_score("广州市番禺区第二人民医院", &unsafe_candidate),
            50
        );
    }

    #[test]
    fn test_compare_relaxed_ranked_candidates_prefers_grouped_token_match_over_alias_fallback() {
        let request = InsurerHospitalResolveRequest {
            insurer_id: "zj".to_string(),
            name: "苏州市立医院".to_string(),
            province: None,
            city: None,
            district: None,
            limit: Some(5),
        };

        let city_hospital = super::RelaxedRankedCandidate {
            candidate: InsurerHospitalSearchCandidate {
                id: "zj\t0021882".to_string(),
                canonical_code: "0021882".to_string(),
                insurer_hospital_code: "0021882".to_string(),
                insurer_hospital_name: "苏州市立医院(东区)".to_string(),
                standard_hospital_id: None,
                standard_hospital_name: None,
                source: "test".to_string(),
                score: 44.54,
                payload: json!({}),
            },
            accept_state: AcceptState::CandidateOnly,
            safe_query_match: false,
            safe_hospital_match: false,
            location_match_level: LocationMatchLevel::Unknown,
            query_embedded_location_match_level: LocationMatchLevel::Unknown,
        };
        let maternity = super::RelaxedRankedCandidate {
            candidate: InsurerHospitalSearchCandidate {
                id: "zj\t0021262".to_string(),
                canonical_code: "0021262".to_string(),
                insurer_hospital_code: "0021262".to_string(),
                insurer_hospital_name: "苏州市妇幼保健院".to_string(),
                standard_hospital_id: None,
                standard_hospital_name: None,
                source: "test".to_string(),
                score: 56.43,
                payload: json!({}),
            },
            accept_state: AcceptState::CandidateOnly,
            safe_query_match: false,
            safe_hospital_match: false,
            location_match_level: LocationMatchLevel::Unknown,
            query_embedded_location_match_level: LocationMatchLevel::Unknown,
        };

        assert_eq!(
            super::compare_relaxed_ranked_candidates(&request, &city_hospital, &maternity),
            std::cmp::Ordering::Less
        );
    }

    #[test]
    fn test_build_relaxed_ranked_candidate_ignores_query_embedded_conflict_for_safe_hospital_match() {
        let request = InsurerHospitalResolveRequest {
            insurer_id: "zj".to_string(),
            name: "广州中医药大学深圳医院（福田）".to_string(),
            province: None,
            city: None,
            district: None,
            limit: Some(5),
        };
        let hospital = HospitalCandidate {
            id: "h1".to_string(),
            name: "广州中医药大学深圳医院(福田)".to_string(),
            aliases: vec!["深圳市福田区中医院".to_string()],
            confidence: 1.0,
            score: 90,
            match_details: crate::search::hospital_resolver::HospitalMatchDetails {
                name_match: 1.0,
                alias_match: 1.0,
                province_match: true,
                city_match: true,
            },
            reasons: vec![],
            payload: json!({
                "pv": "广东省",
                "ct": "深圳市",
                "dt": "福田区",
            }),
        };
        let candidate = InsurerHospitalSearchCandidate {
            id: "zj\t0016586".to_string(),
            canonical_code: "0016586".to_string(),
            insurer_hospital_code: "0016586".to_string(),
            insurer_hospital_name: "广州中医药大学深圳附属医院深圳市中医院".to_string(),
            standard_hospital_id: None,
            standard_hospital_name: Some("深圳市福田区中医院".to_string()),
            source: "test".to_string(),
            score: 32.61,
            payload: json!({
                "pv": "广东省",
                "ct": "深圳市",
                "dt": "福田区",
            }),
        };

        let ranked = super::build_relaxed_ranked_candidate(&request, &[hospital], &[], candidate);

        assert!(ranked.safe_hospital_match);
        assert_ne!(ranked.location_match_level, LocationMatchLevel::Conflict);
        assert_ne!(ranked.query_embedded_location_match_level, LocationMatchLevel::Conflict);
        assert_ne!(ranked.accept_state, AcceptState::Reject);
    }

    #[test]
    fn test_relaxed_hospital_top1_for_candidate_uses_candidate_location_and_safe_alias_match() {
        let dir = tempfile::tempdir().unwrap();
        let data_dir = dir.path().join("data");
        let hospital_csv = dir.path().join("hospitals.csv");
        std::fs::write(
            &hospital_csv,
            concat!(
                "id,canonical_name,aliases,payload_json\n",
                "h1,北京大学第三医院,北医三院,\"{\"\"pv\"\":\"\"北京市\"\",\"\"ct\"\":\"\"北京市\"\",\"\"dt\"\":\"\"海淀区\"\",\"\"lv\"\":\"\"三级甲等\"\",\"\"ow\"\":\"\"公立\"\"}\"\n",
            ),
        )
        .unwrap();

        let service = SearchService::new(SearchSettings::new(data_dir));
        service
            .rebuild_from_file(SearchDomain::Hospital, &hospital_csv, None)
            .unwrap();

        let candidate = InsurerHospitalSearchCandidate {
            id: "pingan\tA010".to_string(),
            canonical_code: "A010".to_string(),
            insurer_hospital_code: "A010".to_string(),
            insurer_hospital_name: "北医三院".to_string(),
            standard_hospital_id: None,
            standard_hospital_name: None,
            source: "test".to_string(),
            score: 90.0,
            payload: json!({
                "pv": "北京市",
                "ct": "北京市",
                "dt": "海淀区",
                "lv": "二级乙等",
                "ow": "民营"
            }),
        };

        let top1 = super::relaxed_hospital_top1_for_candidate(&service, &candidate).expect("expected hospital top1");
        assert_eq!(top1.id, "h1");
        assert_eq!(
            super::payload_text(&top1.payload, &["ow", "ownership"]).as_deref(),
            Some("公立")
        );
    }

    #[test]
    fn test_relaxed_top1_record_keeps_insurer_metadata_when_hospital_not_found() {
        let dir = tempfile::tempdir().unwrap();
        let data_dir = dir.path().join("data");
        let hospital_csv = dir.path().join("hospitals.csv");
        std::fs::write(
            &hospital_csv,
            concat!(
                "id,canonical_name,aliases,payload_json\n",
                "h1,北京大学第三医院,北医三院,\"{\"\"pv\"\":\"\"北京市\"\",\"\"ct\"\":\"\"北京市\"\",\"\"dt\"\":\"\"海淀区\"\",\"\"lv\"\":\"\"三级甲等\"\",\"\"ow\"\":\"\"公立\"\"}\"\n",
            ),
        )
        .unwrap();

        let service = SearchService::new(SearchSettings::new(data_dir));
        service
            .rebuild_from_file(SearchDomain::Hospital, &hospital_csv, None)
            .unwrap();

        let candidate = InsurerHospitalSearchCandidate {
            id: "zj\t0000001".to_string(),
            canonical_code: "0000001".to_string(),
            insurer_hospital_code: "0000001".to_string(),
            insurer_hospital_name: "上海中治职工医院".to_string(),
            standard_hospital_id: None,
            standard_hospital_name: None,
            source: "test".to_string(),
            score: 88.0,
            payload: json!({
                "pv": "上海市",
                "ct": "上海市",
                "dt": "宝山区",
                "lv": "二级乙等",
                "ow": "公立"
            }),
        };

        let record = super::relaxed_top1_record_from_insurer_candidate(&service, "上海中治职工医院", &candidate, None);
        assert_eq!(record.type_, "公立");
        assert_eq!(record.tier.as_deref(), Some("二级"));
        assert_eq!(record.rating.as_deref(), Some("乙等"));
    }

    #[test]
    fn test_relaxed_top1_record_prefers_non_empty_hospital_metadata_and_falls_back_per_field() {
        let dir = tempfile::tempdir().unwrap();
        let data_dir = dir.path().join("data");
        let hospital_csv = dir.path().join("hospitals.csv");
        std::fs::write(
            &hospital_csv,
            concat!(
                "id,canonical_name,aliases,payload_json\n",
                "h1,首都医科大学附属北京潞河医院,北京市通州区潞河医院,\"{\"\"pv\"\":\"\"北京市\"\",\"\"ct\"\":\"\"北京市\"\",\"\"dt\"\":\"\"通州区\"\"}\"\n",
            ),
        )
        .unwrap();

        let service = SearchService::new(SearchSettings::new(data_dir));
        service
            .rebuild_from_file(SearchDomain::Hospital, &hospital_csv, None)
            .unwrap();

        let candidate = InsurerHospitalSearchCandidate {
            id: "zj\t0005188".to_string(),
            canonical_code: "0005188".to_string(),
            insurer_hospital_code: "0005188".to_string(),
            insurer_hospital_name: "北京市通州区潞河医院".to_string(),
            standard_hospital_id: None,
            standard_hospital_name: None,
            source: "test".to_string(),
            score: 88.0,
            payload: json!({
                "pv": "北京市",
                "ct": "北京市",
                "dt": "通州区",
                "lv": "三级",
                "ow": "公立"
            }),
        };

        let record = super::relaxed_top1_record_from_insurer_candidate(
            &service,
            "首都医科大学附属北京潞河医院",
            &candidate,
            None,
        );
        assert_eq!(record.type_, "公立");
        assert_eq!(record.tier.as_deref(), Some("三级"));
        assert!(record.rating.is_none());
    }

    fn sample_path(relative: &str) -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(relative)
    }

    fn debug_relaxed_trace_with_local_data(case_name: &str, request: InsurerHospitalResolveRequest) {
        let hospital_path = sample_path("data/samples/all.jsonl");
        let insurer_path = sample_path("data/samples/zj.import.jsonl");
        assert!(hospital_path.exists(), "missing {}", hospital_path.display());
        assert!(insurer_path.exists(), "missing {}", insurer_path.display());

        let dir = tempfile::tempdir().unwrap();
        let data_dir = dir.path().join("data");
        let settings = SearchSettings::new(data_dir);
        let service = SearchService::new(settings.clone());

        let t0 = Instant::now();
        service
            .rebuild_from_file(SearchDomain::Hospital, &hospital_path, None)
            .unwrap();
        eprintln!("[debug][shimen] hospital rebuild: {:.3}s", t0.elapsed().as_secs_f64());

        let t0 = Instant::now();
        import_from_file(
            &settings,
            &service,
            InsurerHospitalMapImportRequest {
                input_path: insurer_path.display().to_string(),
                format: Some("jsonl".to_string()),
                ..InsurerHospitalMapImportRequest {
                    input_path: String::new(),
                    format: None,
                    insurer_id_key: "insurer_id".to_string(),
                    code_key: "insurer_hospital_code".to_string(),
                    name_key: "insurer_hospital_name".to_string(),
                    province_key: "province".to_string(),
                    city_key: "city".to_string(),
                    district_key: "district".to_string(),
                    level_key: "lv".to_string(),
                    ownership_key: "ow".to_string(),
                    preserve_manual: true,
                    auto_match: false,
                    limit: None,
                }
            },
        )
        .unwrap();
        eprintln!("[debug][shimen] insurer import: {:.3}s", t0.elapsed().as_secs_f64());

        let t0 = Instant::now();
        let hospital = normalize_hospital(
            &service,
            HospitalNormalizeRequest {
                name: request.name.clone(),
                province: request.province.clone(),
                city: request.city.clone(),
                district: request.district.clone(),
                limit: request.limit,
            },
        )
        .unwrap();
        eprintln!(
            "[debug][{case_name}] hospital normalize: {:.3}s top3={:?}",
            t0.elapsed().as_secs_f64(),
            hospital
                .candidates
                .iter()
                .take(3)
                .map(|candidate| format!(
                    "{} score={} reasons={:?}",
                    candidate.name, candidate.score, candidate.reasons
                ))
                .collect::<Vec<_>>()
        );

        let t0 = Instant::now();
        let raw = search_insurer_hospitals_single_query(
            &service,
            InsurerHospitalSingleQuerySearchRequest {
                insurer_id: request.insurer_id.clone(),
                name: request.name.clone(),
                province: request.province.clone(),
                city: request.city.clone(),
                district: request.district.clone(),
            },
        )
        .unwrap();
        eprintln!(
            "[debug][{case_name}] insurer search-simple: {:.3}s top5={:?}",
            t0.elapsed().as_secs_f64(),
            raw.candidates
                .iter()
                .take(5)
                .map(|candidate| format!(
                    "{}:{}",
                    candidate.insurer_hospital_code, candidate.insurer_hospital_name
                ))
                .collect::<Vec<_>>()
        );

        let t0 = Instant::now();
        let hospital_candidates = super::retain_relaxed_hospital_candidates(&hospital.candidates);
        let hospital_anchors = super::collect_relaxed_hospital_anchors(&hospital_candidates);
        let fallback =
            fallback_insurer_hospital_candidates(&service, &request, &hospital_candidates, &hospital_anchors).unwrap();
        eprintln!(
            "[debug][{case_name}] relaxed fallback candidates: {:.3}s top5={:?}",
            t0.elapsed().as_secs_f64(),
            fallback
                .iter()
                .take(5)
                .map(|candidate| format!(
                    "{}:{}",
                    candidate.insurer_hospital_code, candidate.insurer_hospital_name
                ))
                .collect::<Vec<_>>()
        );

        let t0 = Instant::now();
        let relaxed = resolve_relaxed_top1(&service, &request).unwrap();
        eprintln!(
            "[debug][{case_name}] relaxed resolve top1: {:.3}s result={} {} city={} district={} tier={:?} rating={:?}",
            t0.elapsed().as_secs_f64(),
            relaxed.hospital_code,
            relaxed.hospital_name,
            relaxed.city,
            relaxed.district,
            relaxed.tier,
            relaxed.rating,
        );

        let t0 = Instant::now();
        let strict = resolve_insurer_hospital(&service, request.clone()).unwrap();
        eprintln!(
            "[debug][{case_name}] strict resolve: {:.3}s top5={:?}",
            t0.elapsed().as_secs_f64(),
            strict
                .insurer_hospital
                .candidates
                .iter()
                .take(5)
                .map(|candidate| format!(
                    "{}:{}",
                    candidate.insurer_hospital_code, candidate.insurer_hospital_name
                ))
                .collect::<Vec<_>>()
        );
    }

    fn debug_relaxed_trace_with_current_runtime_data(case_name: &str, request: InsurerHospitalResolveRequest) {
        let settings = SearchSettings::new(PathBuf::from("local/data"));
        let service = Arc::new(SearchService::new(settings));
        service.load_existing().unwrap();

        let t0 = Instant::now();
        let hospital = normalize_hospital(
            &service,
            HospitalNormalizeRequest {
                name: request.name.clone(),
                province: request.province.clone(),
                city: request.city.clone(),
                district: request.district.clone(),
                limit: request.limit,
            },
        )
        .unwrap();
        eprintln!(
            "[debug][{case_name}] hospital normalize: {:.3}s top3={:?}",
            t0.elapsed().as_secs_f64(),
            hospital
                .candidates
                .iter()
                .take(3)
                .map(|candidate| format!(
                    "{} score={} reasons={:?}",
                    candidate.name, candidate.score, candidate.reasons
                ))
                .collect::<Vec<_>>()
        );

        let t0 = Instant::now();
        let raw = search_insurer_hospitals_single_query(
            &service,
            InsurerHospitalSingleQuerySearchRequest {
                insurer_id: request.insurer_id.clone(),
                name: request.name.clone(),
                province: request.province.clone(),
                city: request.city.clone(),
                district: request.district.clone(),
            },
        )
        .unwrap();
        eprintln!(
            "[debug][{case_name}] insurer search-simple: {:.3}s top5={:?}",
            t0.elapsed().as_secs_f64(),
            raw.candidates
                .iter()
                .take(5)
                .map(|candidate| format!(
                    "{}:{} score={:.2}",
                    candidate.insurer_hospital_code, candidate.insurer_hospital_name, candidate.score
                ))
                .collect::<Vec<_>>()
        );

        let t0 = Instant::now();
        let relaxed = resolve_relaxed_top1_with_sqlite_answers(&service, &request).unwrap();
        eprintln!(
            "[debug][{case_name}] v2 relaxed resolve top1: {:.3}s result={} {} city={} district={} tier={:?} rating={:?} score={:?}",
            t0.elapsed().as_secs_f64(),
            relaxed.hospital_code,
            relaxed.hospital_name,
            relaxed.city,
            relaxed.district,
            relaxed.tier,
            relaxed.rating,
            relaxed.score,
        );
    }

    #[test]
    #[ignore = "debug with local sample data"]
    fn debug_shimen_relaxed_timing_with_local_data() {
        debug_relaxed_trace_with_local_data(
            "shimen",
            InsurerHospitalResolveRequest {
                insurer_id: "zj".to_string(),
                name: "石门县妇幼保健计划生育服务中心".to_string(),
                province: None,
                city: None,
                district: None,
                limit: Some(5),
            },
        );
    }

    #[test]
    #[ignore = "debug with local sample data"]
    fn debug_cangzhou_fuyou_relaxed_with_local_data() {
        debug_relaxed_trace_with_local_data(
            "cangzhou_fuyou",
            InsurerHospitalResolveRequest {
                insurer_id: "zj".to_string(),
                name: "沧州市妇幼保健院".to_string(),
                province: None,
                city: None,
                district: None,
                limit: Some(5),
            },
        );
    }

    #[test]
    #[ignore = "debug with local sample data"]
    fn debug_sirentang_relaxed_with_local_data() {
        debug_relaxed_trace_with_local_data(
            "sirentang",
            InsurerHospitalResolveRequest {
                insurer_id: "zj".to_string(),
                name: "北京市海淀区四仁堂中医院".to_string(),
                province: None,
                city: None,
                district: None,
                limit: Some(5),
            },
        );
    }

    #[test]
    #[ignore = "debug with current local runtime data"]
    fn debug_huarun_dexinxing_relaxed_with_current_runtime_data() {
        debug_relaxed_trace_with_current_runtime_data(
            "huarun_dexinxing",
            InsurerHospitalResolveRequest {
                insurer_id: "zj".to_string(),
                name: "华润德信行医药（广东）有限公司".to_string(),
                province: None,
                city: None,
                district: None,
                limit: Some(5),
            },
        );
    }

    #[test]
    #[ignore = "debug with current local runtime data"]
    fn debug_suzhou_liyi_relaxed_with_current_runtime_data() {
        debug_relaxed_trace_with_current_runtime_data(
            "suzhou_liyi",
            InsurerHospitalResolveRequest {
                insurer_id: "zj".to_string(),
                name: "苏州市立医院".to_string(),
                province: Some("江苏省".to_string()),
                city: Some("苏州市".to_string()),
                district: None,
                limit: Some(5),
            },
        );
    }

    #[test]
    #[ignore = "debug with current local runtime data"]
    fn debug_suzhou_liyi_relaxed_without_location_with_current_runtime_data() {
        debug_relaxed_trace_with_current_runtime_data(
            "suzhou_liyi_no_location",
            InsurerHospitalResolveRequest {
                insurer_id: "zj".to_string(),
                name: "苏州市立医院".to_string(),
                province: None,
                city: None,
                district: None,
                limit: Some(5),
            },
        );
    }

    #[test]
    #[ignore = "debug with current local runtime data"]
    fn debug_lugouqiao_wanheng_relaxed_with_current_runtime_data() {
        debug_relaxed_trace_with_current_runtime_data(
            "lugouqiao_wanheng",
            InsurerHospitalResolveRequest {
                insurer_id: "zj".to_string(),
                name: "北京市丰台区卢沟桥街道假日万恒社区卫生服务站".to_string(),
                province: None,
                city: None,
                district: None,
                limit: Some(5),
            },
        );
    }

    #[test]
    #[ignore = "debug with current local runtime data"]
    fn debug_huilongguan_relaxed_with_current_runtime_data() {
        debug_relaxed_trace_with_current_runtime_data(
            "huilongguan",
            InsurerHospitalResolveRequest {
                insurer_id: "zj".to_string(),
                name: "北京市昌平区回龙观社区卫生服务中心".to_string(),
                province: None,
                city: None,
                district: None,
                limit: Some(5),
            },
        );
    }

    #[test]
    #[ignore = "debug with current local runtime data"]
    fn debug_liangxiang_relaxed_with_current_runtime_data() {
        debug_relaxed_trace_with_current_runtime_data(
            "liangxiang",
            InsurerHospitalResolveRequest {
                insurer_id: "zj".to_string(),
                name: "北京市房山区良乡医院".to_string(),
                province: None,
                city: None,
                district: None,
                limit: Some(5),
            },
        );
    }

    #[test]
    #[ignore = "debug with current local runtime data"]
    fn debug_pudong_people_relaxed_with_current_runtime_data() {
        debug_relaxed_trace_with_current_runtime_data(
            "pudong_people",
            InsurerHospitalResolveRequest {
                insurer_id: "zj".to_string(),
                name: "上海市浦东新区人民医院".to_string(),
                province: None,
                city: None,
                district: None,
                limit: Some(5),
            },
        );
    }

    #[test]
    #[ignore = "debug with current local runtime data"]
    fn debug_guangdong_qifu_relaxed_with_current_runtime_data() {
        debug_relaxed_trace_with_current_runtime_data(
            "guangdong_qifu",
            InsurerHospitalResolveRequest {
                insurer_id: "zj".to_string(),
                name: "广东祈福医院有限公司".to_string(),
                province: None,
                city: None,
                district: None,
                limit: Some(5),
            },
        );
    }

    #[test]
    #[ignore = "debug with current local runtime data"]
    fn debug_guangzhou_pifu_relaxed_with_current_runtime_data() {
        debug_relaxed_trace_with_current_runtime_data(
            "guangzhou_pifu",
            InsurerHospitalResolveRequest {
                insurer_id: "zj".to_string(),
                name: "广州市皮肤病医院".to_string(),
                province: None,
                city: None,
                district: None,
                limit: Some(5),
            },
        );
    }

    #[test]
    #[ignore = "debug with current local runtime data"]
    fn debug_guangzhou_zhongyi_shenzhen_futian_relaxed_with_current_runtime_data() {
        debug_relaxed_trace_with_current_runtime_data(
            "guangzhou_zhongyi_shenzhen_futian",
            InsurerHospitalResolveRequest {
                insurer_id: "zj".to_string(),
                name: "广州中医药大学深圳医院（福田）".to_string(),
                province: None,
                city: None,
                district: None,
                limit: Some(5),
            },
        );
    }
}
