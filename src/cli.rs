use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use std::fs::File;
use std::io::BufWriter;
use std::path::{Path, PathBuf};

#[cfg(any(feature = "webapi", feature = "search"))]
use crate::http;
use crate::model::StaticModel;
#[cfg(feature = "search")]
use crate::search::{
    bm25::SearchService, document_import::InputFormat, domain::SearchDomain, settings::SearchSettings,
};

fn write_output<T: serde::Serialize + std::fmt::Debug>(data: &T, path: Option<String>) -> Result<()> {
    match path {
        Some(p) => {
            let file = File::create(&p).context("failed to create output file")?;
            serde_json::to_writer(BufWriter::new(file), data).context("failed to write JSON")
        }
        None => {
            println!("{data:#?}");
            Ok(())
        }
    }
}

#[derive(Parser)]
#[command(author, version, about = "Model2Vec Rust CLI")]
struct Cli {
    #[command(subcommand)]
    cmd: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Encode input texts into embeddings
    Encode {
        /// Input text or path to file (one sentence per line)
        input: String,
        /// Hugging Face repo ID or local path
        model: String,
        /// Optional output file (JSON) for embeddings
        #[arg(short, long)]
        output: Option<String>,
    },
    /// Encode a single sentence
    EncodeSingle {
        /// The sentence to embed
        sentence: String,
        /// HF repo ID or local dir
        model: String,
        #[arg(short, long)]
        output: Option<String>,
    },
    /// Start HTTP server for embedding API
    #[cfg(feature = "webapi")]
    Serve {
        /// Hugging Face repo ID or local path to the model
        #[arg(short, long)]
        model: String,
        /// Host to bind
        #[arg(short = 'H', long, default_value = "127.0.0.1")]
        host: String,
        /// Port to listen on
        #[arg(short, long, default_value = "3000")]
        port: u16,
    },
    /// Build or rebuild a BM25 search index from CSV or JSONL
    #[cfg(feature = "search")]
    BuildIndex {
        /// Search domain: hospital, drug, consumable
        #[arg(long)]
        domain: String,
        /// Input file path
        #[arg(long)]
        input: PathBuf,
        /// Search data directory
        #[arg(long)]
        data_dir: Option<PathBuf>,
        /// Optional input format override: csv or jsonl
        #[arg(long)]
        format: Option<String>,
    },
    /// Start HTTP server for BM25 search API
    #[cfg(feature = "search")]
    ServeSearch {
        /// Search data directory
        #[arg(long)]
        data_dir: Option<PathBuf>,
        /// Host to bind
        #[arg(short = 'H', long, default_value = "127.0.0.1")]
        host: String,
        /// Port to listen on
        #[arg(short, long, default_value = "3000")]
        port: u16,
    },
}

pub fn run() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Commands::Encode { input, model, output } => {
            let texts = if Path::new(&input).exists() {
                std::fs::read_to_string(&input)?.lines().map(str::to_string).collect()
            } else {
                vec![input]
            };
            let embs = StaticModel::from_pretrained(&model, None, None, None)?.encode(&texts);
            write_output(&embs, output)?;
        }
        Commands::EncodeSingle {
            sentence,
            model,
            output,
        } => {
            let embedding = StaticModel::from_pretrained(&model, None, None, None)?.encode_single(&sentence);
            write_output(&embedding, output)?;
        }
        #[cfg(feature = "webapi")]
        Commands::Serve { model, host, port } => {
            let rt = tokio::runtime::Runtime::new().context("failed to create tokio runtime")?;
            rt.block_on(http::serve_embed(model, host, port))?;
        }
        #[cfg(feature = "search")]
        Commands::BuildIndex {
            domain,
            input,
            data_dir,
            format,
        } => {
            let domain: SearchDomain = domain.parse()?;
            let format = format.as_deref().map(str::parse::<InputFormat>).transpose()?;
            let settings = SearchSettings::new(data_dir.unwrap_or_else(|| SearchSettings::default_dev().data_dir));
            let service = SearchService::new(settings);
            let result = service.rebuild_from_file(domain, &input, format)?;
            println!(
                "rebuilt {} index at {} (rows_read={}, rows_indexed={})",
                result.domain.as_str(),
                result.index_dir.display(),
                result.stats.rows_read,
                result.stats.rows_indexed
            );
        }
        #[cfg(feature = "search")]
        Commands::ServeSearch { data_dir, host, port } => {
            let settings = SearchSettings::new(data_dir.unwrap_or_else(|| SearchSettings::default_dev().data_dir));
            let service = std::sync::Arc::new(SearchService::new(settings));
            service.load_existing()?;
            let rt = tokio::runtime::Runtime::new().context("failed to create tokio runtime")?;
            rt.block_on(http::serve_search(service, host, port))?;
        }
    }
    Ok(())
}
