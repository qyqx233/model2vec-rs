use std::{env, path::PathBuf, process};

use anyhow::Context;
use medical_search_sqlite::InsurerHospitalStore;

fn main() {
    if let Err(err) = run() {
        eprintln!("error: {err:#}");
        process::exit(1);
    }
}

fn run() -> anyhow::Result<()> {
    let mut input: Option<PathBuf> = None;
    let mut index_dir: Option<PathBuf> = None;
    let mut insurer_id: Option<String> = None;
    let mut workers: Option<usize> = None;
    let mut batch_size: Option<usize> = None;

    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--input" => {
                let value = args
                    .next()
                    .ok_or_else(|| anyhow::anyhow!("missing value for --input"))?;
                input = Some(PathBuf::from(value));
            }
            "--index-dir" => {
                let value = args
                    .next()
                    .ok_or_else(|| anyhow::anyhow!("missing value for --index-dir"))?;
                index_dir = Some(PathBuf::from(value));
            }
            "--insurer-id" => {
                let value = args
                    .next()
                    .ok_or_else(|| anyhow::anyhow!("missing value for --insurer-id"))?;
                insurer_id = Some(value);
            }
            "--workers" => {
                let value = args
                    .next()
                    .ok_or_else(|| anyhow::anyhow!("missing value for --workers"))?;
                workers = Some(value.parse().context("failed to parse --workers")?);
            }
            "--batch-size" => {
                let value = args
                    .next()
                    .ok_or_else(|| anyhow::anyhow!("missing value for --batch-size"))?;
                batch_size = Some(value.parse().context("failed to parse --batch-size")?);
            }
            "--help" | "-h" => {
                print_usage();
                return Ok(());
            }
            other => return Err(anyhow::anyhow!("unsupported argument: {other}")),
        }
    }

    let input = input.ok_or_else(|| anyhow::anyhow!("--input is required"))?;
    let index_dir = index_dir.ok_or_else(|| anyhow::anyhow!("--index-dir is required"))?;
    let insurer_id = insurer_id.unwrap_or_else(|| infer_insurer_id(&input));
    if insurer_id.trim().is_empty() {
        return Err(anyhow::anyhow!(
            "unable to infer insurer_id from input path; pass --insurer-id explicitly"
        ));
    }

    let index = InsurerHospitalStore::create_in_dir(&index_dir)?;
    let stats = match (workers, batch_size) {
        (None, None) => index.rebuild_insurer_hospital_documents_from_jsonl(&input, &insurer_id)?,
        _ => index.rebuild_insurer_hospital_documents_from_jsonl_parallel(
            &input,
            &insurer_id,
            workers.unwrap_or_else(default_worker_count),
            batch_size.unwrap_or(1_000),
        )?,
    };
    println!(
        "imported insurer hospital catalog for {} into {} (rows_read={}, rows_indexed={})",
        insurer_id,
        index_dir.display(),
        stats.rows_read,
        stats.rows_indexed
    );
    Ok(())
}

fn infer_insurer_id(input: &std::path::Path) -> String {
    input
        .file_stem()
        .and_then(|value| value.to_str())
        .unwrap_or_default()
        .trim()
        .to_string()
}

fn print_usage() {
    eprintln!(
        "Usage: cargo run -p medical-search-sqlite --bin import_insurer_hospital -- \\\n  --input <path/to/zj.jsonl> \\\n  --index-dir <path/to/sqlite-index> \\\n  [--insurer-id <zj>] \\\n  [--workers <n>] \\\n  [--batch-size <n>]"
    );
}

fn default_worker_count() -> usize {
    std::thread::available_parallelism()
        .map(|count| count.get())
        .unwrap_or(1)
}
