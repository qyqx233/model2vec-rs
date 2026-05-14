use std::sync::Arc;

use axum::{
    extract::State,
    http::StatusCode,
    response::Json,
    routing::{get, post},
    Router,
};
use serde::{Deserialize, Serialize};

use crate::model::StaticModel;

#[derive(Clone)]
struct AppState {
    model: Arc<StaticModel>,
    model_name: String,
    dimensions: usize,
}

#[derive(Serialize)]
struct ErrorResponse {
    error: String,
}

#[derive(Serialize)]
struct HealthResponse {
    status: String,
    model: String,
    dimensions: usize,
}

#[derive(Deserialize)]
struct EmbedRequest {
    texts: Vec<String>,
    #[serde(default)]
    max_length: Option<usize>,
    #[serde(default = "default_batch_size")]
    batch_size: usize,
}

#[derive(Serialize)]
struct EmbedResponse {
    embeddings: Vec<Vec<f32>>,
    dimensions: usize,
    model: String,
    count: usize,
}

#[derive(Deserialize)]
struct EmbedSingleRequest {
    text: String,
    #[serde(default)]
    max_length: Option<usize>,
}

#[derive(Serialize)]
struct EmbedSingleResponse {
    embedding: Vec<f32>,
    dimensions: usize,
    model: String,
}

fn default_batch_size() -> usize {
    1024
}

pub async fn serve(model_id: String, host: String, port: u16) -> anyhow::Result<()> {
    let model = Arc::new(StaticModel::from_pretrained(&model_id, None, None, None)?);
    let probe = model.encode_single("dim_probe");
    let dimensions = probe.len();

    let state = Arc::new(AppState {
        model,
        model_name: model_id,
        dimensions,
    });

    let app = Router::new()
        .route("/health", get(health_handler))
        .route("/embed", post(embed_handler))
        .route("/embed-single", post(embed_single_handler))
        .with_state(state);

    let addr = format!("{}:{}", host, port);
    let listener = tokio::net::TcpListener::bind(&addr).await?;
    println!("model2vec-web listening on http://{}/", addr);
    axum::serve(listener, app).await?;
    Ok(())
}

async fn health_handler(State(state): State<Arc<AppState>>) -> Json<HealthResponse> {
    Json(HealthResponse {
        status: "ok".to_string(),
        model: state.model_name.clone(),
        dimensions: state.dimensions,
    })
}

async fn embed_handler(
    State(state): State<Arc<AppState>>,
    Json(req): Json<EmbedRequest>,
) -> Result<Json<EmbedResponse>, (StatusCode, Json<ErrorResponse>)> {
    if req.texts.is_empty() {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(ErrorResponse {
                error: "texts array is empty".to_string(),
            }),
        ));
    }

    let model = Arc::clone(&state.model);
    let texts = req.texts;
    let max_length = req.max_length;
    let batch_size = req.batch_size;

    let embeddings = tokio::task::spawn_blocking(move || {
        model.encode_with_args(&texts, max_length, batch_size)
    })
    .await
    .map_err(|e| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(ErrorResponse {
                error: format!("embedding task panicked: {}", e),
            }),
        )
    })?;

    Ok(Json(EmbedResponse {
        count: embeddings.len(),
        embeddings,
        dimensions: state.dimensions,
        model: state.model_name.clone(),
    }))
}

async fn embed_single_handler(
    State(state): State<Arc<AppState>>,
    Json(req): Json<EmbedSingleRequest>,
) -> Result<Json<EmbedSingleResponse>, (StatusCode, Json<ErrorResponse>)> {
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
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(ErrorResponse {
                error: format!("embedding task panicked: {}", e),
            }),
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
