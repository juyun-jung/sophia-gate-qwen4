mod anthropic;
mod config;
mod cross_turn;
mod embedder;
mod gate;
mod logger;
mod proxy;
mod responses;
mod tool_parser;
mod verifier;

use std::sync::Arc;

use anyhow::Context;
use clap::Parser;
use tokio::net::TcpListener;
use tracing::info;
use tracing_subscriber::EnvFilter;

use crate::config::Config;
use crate::embedder::build_embedder;
use crate::proxy::{build_router, AppState};
use crate::verifier::{LoopVerifier, OnnxDebertaVerifier};

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .init();

    let config = Config::parse();
    info!(
        listen = %config.listen,
        upstream = %config.upstream,
        embedder = ?config.embedder,
        sim_threshold = config.sim_threshold,
        streak_trigger = config.streak_trigger,
        log_path = %config.log_path.display(),
        "starting sophia-gate"
    );

    let embedder = build_embedder(config.embedder, &config.cache_dir)
        .context("failed to initialize embedder")?;

    let verifier: Option<Arc<dyn LoopVerifier>> = if config.verifier_enabled() {
        info!(
            model_dir = %config.verifier_model_dir.display(),
            threads = config.verifier_threads,
            "loading Stage-2 ONNX loop verifier"
        );
        let v = OnnxDebertaVerifier::load(&config.verifier_model_dir, config.verifier_threads)
            .context("failed to initialize Stage-2 ONNX DeBERTa loop verifier")?;
        Some(Arc::new(v))
    } else {
        info!("Stage-2 ONNX loop verifier disabled (--no-verifier); using legacy cosine streak gate");
        None
    };

    let client = reqwest::Client::builder()
        .tcp_nodelay(true)
        .build()
        .context("failed to build HTTP client")?;

    let live_tx = Some(crate::logger::spawn_live_writer(config.live_log.clone()));
    info!(live_log = %config.live_log.display(), "live thinking log enabled");

    let listen_addr = config.listen.clone();
    let state = AppState {
        config: Arc::new(config),
        embedder,
        verifier,
        client,
        live_tx,
        last_req: Arc::new(std::sync::Mutex::new(None)),
        cross_turn: Arc::new(std::sync::Mutex::new(crate::cross_turn::CrossTurnState::default())),
    };

    let app = build_router(state);
    let listener = TcpListener::bind(&listen_addr)
        .await
        .with_context(|| format!("failed to bind {listen_addr}"))?;
    info!("sophia-gate ready on http://{listen_addr}");

    axum::serve(listener, app).await?;
    Ok(())
}
