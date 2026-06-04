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
    bm25::SearchService,
    document_import::InputFormat,
    domain::SearchDomain,
    hospital_terms::{mine_hospital_terms, parse_input_format, validate_term_mining_input},
    hospital_terms::{generate_hospital_jieba_dict, write_hospital_jieba_dict},
    settings::SearchSettings,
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
    /// Use jieba to mine frequent hospital terms from CSV or JSONL samples
    #[cfg(feature = "search")]
    MineHospitalTerms {
        /// Input CSV or JSONL file
        #[arg(long)]
        input: PathBuf,
        /// Optional input format override: csv or jsonl
        #[arg(long)]
        format: Option<String>,
        /// Minimum document frequency to keep
        #[arg(long, default_value_t = 5)]
        min_doc_freq: usize,
        /// Maximum number of terms to output; 0 means no truncation
        #[arg(long, default_value_t = 200)]
        top_k: usize,
        /// Maximum jieba ngram width to mine
        #[arg(long, default_value_t = 4)]
        max_ngram: usize,
        /// Exclude aliases and only mine canonical names
        #[arg(long, default_value_t = false)]
        no_aliases: bool,
        /// Optional output file (JSON)
        #[arg(short, long)]
        output: Option<String>,
    },
    /// Generate a built-in jieba hospital dictionary from high-frequency terms
    #[cfg(feature = "search")]
    GenerateHospitalJiebaDict {
        /// Input CSV or JSONL file
        #[arg(long)]
        input: PathBuf,
        /// Optional input format override: csv or jsonl
        #[arg(long)]
        format: Option<String>,
        /// Minimum document frequency to keep
        #[arg(long, default_value_t = 20)]
        min_doc_freq: usize,
        /// Maximum jieba ngram width to mine
        #[arg(long, default_value_t = 4)]
        max_ngram: usize,
        /// Exclude aliases and only mine canonical names
        #[arg(long, default_value_t = false)]
        no_aliases: bool,
        /// Output dict path
        #[arg(long, default_value = "assets/data/hospital_jieba_dict.txt")]
        output: PathBuf,
        /// Optional JSON report path
        #[arg(long)]
        report_output: Option<String>,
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
        #[cfg(feature = "search")]
        Commands::MineHospitalTerms {
            input,
            format,
            min_doc_freq,
            top_k,
            max_ngram,
            no_aliases,
            output,
        } => {
            let input = validate_term_mining_input(input)?;
            let format = parse_input_format(format)?;
            let report = mine_hospital_terms(&input, format, min_doc_freq, top_k, max_ngram, !no_aliases)?;
            match output {
                Some(path) => write_output(&report, Some(path))?,
                None => println!("{}", serde_json::to_string_pretty(&report).context("failed to render JSON")?),
            }
        }
        #[cfg(feature = "search")]
        Commands::GenerateHospitalJiebaDict {
            input,
            format,
            min_doc_freq,
            max_ngram,
            no_aliases,
            output,
            report_output,
        } => {
            let input = validate_term_mining_input(input)?;
            let format = parse_input_format(format)?;
            let report = generate_hospital_jieba_dict(&input, format, min_doc_freq, max_ngram, !no_aliases)?;
            write_hospital_jieba_dict(&output, &report)?;
            if let Some(path) = report_output {
                write_output(&report, Some(path))?;
            } else {
                println!(
                    "generated {} entries into {}",
                    report.entries.len(),
                    output.display()
                );
            }
        }
    }
    Ok(())
}
