pub mod error;

#[cfg(feature = "search")]
mod admin;
#[cfg(feature = "webapi")]
mod embed;
#[cfg(feature = "search")]
mod search;

#[cfg(feature = "webapi")]
pub use embed::serve_embed;
#[cfg(feature = "search")]
pub use search::SearchAppState;

#[cfg(feature = "search")]
pub fn build_search_router(state: std::sync::Arc<SearchAppState>) -> axum::Router {
    axum::Router::new()
        .merge(search::read_routes())
        .merge(admin::admin_routes())
        .with_state(state)
}

#[cfg(feature = "search")]
pub async fn serve_search(
    service: std::sync::Arc<crate::search::bm25::SearchService>,
    host: String,
    port: u16,
) -> anyhow::Result<()> {
    let app = build_search_router(std::sync::Arc::new(SearchAppState { service }));
    let addr = format!("{}:{}", host, port);
    let listener = tokio::net::TcpListener::bind(&addr).await?;
    println!("model2vec-search listening on http://{addr}/");
    axum::serve(listener, app).await?;
    Ok(())
}
