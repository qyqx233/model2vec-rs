use axum::{http::StatusCode, response::Json};
use serde::Serialize;

#[derive(Serialize)]
pub(crate) struct ErrorResponse {
    error: String,
}

pub(crate) fn json_error(status: StatusCode, error: impl Into<String>) -> (StatusCode, Json<ErrorResponse>) {
    (status, Json(ErrorResponse { error: error.into() }))
}
