#[cfg(feature = "webapi")]
use std::sync::Arc;

#[cfg(feature = "webapi")]
use axum::{
    extract::State,
    http::StatusCode,
    response::Json,
    routing::{get, post},
    Router,
};
#[cfg(feature = "webapi")]
use serde::{Deserialize, Serialize};

#[cfg(feature = "webapi")]
use crate::http::error::json_error;
#[cfg(feature = "webapi")]
use crate::model::StaticModel;

#[cfg(feature = "webapi")]
#[derive(Clone)]
struct EmbedAppState {
    model: Arc<StaticModel>,
    model_name: String,
    dimensions: usize,
}

#[cfg(feature = "webapi")]
#[derive(Serialize)]
struct EmbedHealthResponse {
    status: String,
    model: String,
    dimensions: usize,
}

#[cfg(feature = "webapi")]
#[derive(Deserialize)]
struct EmbedRequest {
    texts: Vec<String>,
    #[serde(default)]
    max_length: Option<usize>,
    #[serde(default = "default_batch_size")]
    batch_size: usize,
}

#[cfg(feature = "webapi")]
#[derive(Serialize)]
struct EmbedResponse {
    embeddings: Vec<Vec<f32>>,
    dimensions: usize,
    model: String,
    count: usize,
}

#[cfg(feature = "webapi")]
#[derive(Deserialize)]
struct EmbedSingleRequest {
    text: String,
    #[serde(default)]
    max_length: Option<usize>,
}

#[cfg(feature = "webapi")]
#[derive(Serialize)]
struct EmbedSingleResponse {
    embedding: Vec<f32>,
    dimensions: usize,
    model: String,
}

#[cfg(feature = "webapi")]
fn default_batch_size() -> usize {
    1024
}

#[cfg(feature = "webapi")]
pub async fn serve_embed(model_id: String, host: String, port: u16) -> anyhow::Result<()> {
    let model = Arc::new(StaticModel::from_pretrained(&model_id, None, None, None)?);
    let probe = model.encode_single("dim_probe");
    let dimensions = probe.len();

    let state = Arc::new(EmbedAppState {
        model,
        model_name: model_id,
        dimensions,
    });

    let app = Router::new()
        .route("/health", get(embed_health_handler))
        .route("/embed", post(embed_handler))
        .route("/embed-single", post(embed_single_handler))
        .with_state(state);

    let addr = format!("{}:{}", host, port);
    let listener = tokio::net::TcpListener::bind(&addr).await?;
    println!("model2vec-web listening on http://{addr}/");
    axum::serve(listener, app).await?;
    Ok(())
}

#[cfg(feature = "webapi")]
async fn embed_health_handler(State(state): State<Arc<EmbedAppState>>) -> Json<EmbedHealthResponse> {
    Json(EmbedHealthResponse {
        status: "ok".to_string(),
        model: state.model_name.clone(),
        dimensions: state.dimensions,
    })
}

#[cfg(feature = "webapi")]
async fn embed_handler(
    State(state): State<Arc<EmbedAppState>>,
    Json(req): Json<EmbedRequest>,
) -> Result<Json<EmbedResponse>, (StatusCode, Json<crate::http::error::ErrorResponse>)> {
    if req.texts.is_empty() {
        return Err(json_error(StatusCode::BAD_REQUEST, "texts array is empty"));
    }

    let model = Arc::clone(&state.model);
    let texts = req.texts;
    let max_length = req.max_length;
    let batch_size = req.batch_size;

    let embeddings = tokio::task::spawn_blocking(move || model.encode_with_args(&texts, max_length, batch_size))
        .await
        .map_err(|e| {
            json_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("embedding task panicked: {e}"),
            )
        })?;

    Ok(Json(EmbedResponse {
        count: embeddings.len(),
        embeddings,
        dimensions: state.dimensions,
        model: state.model_name.clone(),
    }))
}

#[cfg(feature = "webapi")]
async fn embed_single_handler(
    State(state): State<Arc<EmbedAppState>>,
    Json(req): Json<EmbedSingleRequest>,
) -> Result<Json<EmbedSingleResponse>, (StatusCode, Json<crate::http::error::ErrorResponse>)> {
    let model = Arc::clone(&state.model);
    let text = req.text;
    let max_length = req.max_length;

    let embedding = tokio::task::spawn_blocking(move || {
        if let Some(max) = max_length {
            model.encode_with_args(&[text], Some(max), 1)
        } else {
            model.encode(&[text])
        }
    })
    .await
    .map_err(|e| {
        json_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("embedding task panicked: {e}"),
        )
    })?
    .into_iter()
    .next()
    .unwrap_or_default();

    Ok(Json(EmbedSingleResponse {
        embedding,
        dimensions: state.dimensions,
        model: state.model_name.clone(),
    }))
}
