use std::{
    env,
    fs::File,
    path::{Path, PathBuf},
    process,
};

use anyhow::{bail, Context};
use csv::StringRecord;
use medical_search_sqlite::{InsurerHospitalStore, SqliteDocument, SqliteInsurerHospitalAnswer};

const NO_HOSPITAL_CODE: &str = "NO_HOSPITAL";
const OTHER_HOSPITAL_NAMES: [&str; 2] = ["其他医院", "其它医院"];

#[derive(Debug, Default)]
struct ImportAnswerStats {
    rows_read: u64,
    rows_imported: u64,
    failures: Vec<ImportAnswerFailure>,
}

#[derive(Debug)]
struct ImportAnswerFailure {
    line_number: u64,
    query_name: String,
    insurer_hospital_name: String,
    reason: String,
}

fn main() {
    if let Err(err) = run() {
        eprintln!("error: {err:#}");
        process::exit(1);
    }
}

fn run() -> anyhow::Result<()> {
    let mut input: Option<PathBuf> = None;
    let mut index_dir: Option<PathBuf> = None;
    let mut insurer_id = String::from("zj");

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
                insurer_id = args
                    .next()
                    .ok_or_else(|| anyhow::anyhow!("missing value for --insurer-id"))?;
            }
            "--help" | "-h" => {
                print_usage();
                return Ok(());
            }
            other => bail!("unsupported argument: {other}"),
        }
    }

    let input = input.ok_or_else(|| anyhow::anyhow!("--input is required"))?;
    let index_dir = index_dir.ok_or_else(|| anyhow::anyhow!("--index-dir is required"))?;
    if insurer_id.trim().is_empty() {
        bail!("--insurer-id cannot be empty");
    }

    let store = InsurerHospitalStore::open_in_dir(&index_dir)?;
    let stats = import_answers_from_csv(&store, &input, &insurer_id)?;
    print_summary(&index_dir, &insurer_id, &stats);
    if !stats.failures.is_empty() {
        bail!("import completed with {} failed rows", stats.failures.len());
    }
    Ok(())
}

fn import_answers_from_csv(
    store: &InsurerHospitalStore,
    input: &Path,
    insurer_id: &str,
) -> anyhow::Result<ImportAnswerStats> {
    let file = File::open(input).with_context(|| format!("failed to open {}", input.display()))?;
    let mut reader = csv::ReaderBuilder::new().has_headers(false).from_reader(file);

    let mut stats = ImportAnswerStats::default();
    for (index, record) in reader.records().enumerate() {
        let line_number = index as u64 + 1;
        match record {
            Ok(record) => {
                stats.rows_read += 1;
                if let Err(reason) = import_answer_record(store, insurer_id, line_number, &record) {
                    stats.failures.push(reason);
                } else {
                    stats.rows_imported += 1;
                }
            }
            Err(err) => {
                stats.rows_read += 1;
                stats.failures.push(ImportAnswerFailure {
                    line_number,
                    query_name: String::new(),
                    insurer_hospital_name: String::new(),
                    reason: format!("failed to parse csv row: {err}"),
                });
            }
        }
    }

    Ok(stats)
}

fn import_answer_record(
    store: &InsurerHospitalStore,
    insurer_id: &str,
    line_number: u64,
    record: &StringRecord,
) -> Result<(), ImportAnswerFailure> {
    if record.len() != 2 {
        return Err(ImportAnswerFailure {
            line_number,
            query_name: record.get(0).unwrap_or_default().trim().to_string(),
            insurer_hospital_name: record.get(1).unwrap_or_default().trim().to_string(),
            reason: format!("expected exactly 2 columns, got {}", record.len()),
        });
    }

    let query_name = record.get(0).unwrap_or_default().trim().to_string();
    let insurer_hospital_name = record.get(1).unwrap_or_default().trim().to_string();
    if query_name.is_empty() || insurer_hospital_name.is_empty() {
        return Err(ImportAnswerFailure {
            line_number,
            query_name,
            insurer_hospital_name,
            reason: "query name or insurer hospital name is empty".to_string(),
        });
    }

    if is_no_hospital_placeholder(&insurer_hospital_name) {
        store
            .upsert_insurer_hospital_answer(answer_for_missing_hospital(insurer_id, &query_name))
            .map_err(|err| ImportAnswerFailure {
                line_number,
                query_name,
                insurer_hospital_name,
                reason: format!("failed to upsert missing hospital answer: {err:#}"),
            })?;
        return Ok(());
    }

    let matches = store
        .find_insurer_hospital_documents_by_name(insurer_id, &insurer_hospital_name)
        .map_err(|err| ImportAnswerFailure {
            line_number,
            query_name: query_name.clone(),
            insurer_hospital_name: insurer_hospital_name.clone(),
            reason: format!("failed to query insurer hospital documents: {err:#}"),
        })?;

    let matched_doc = match matches.len() {
        0 => {
            return Err(ImportAnswerFailure {
                line_number,
                query_name,
                insurer_hospital_name,
                reason: "no insurer hospital matched by normalized exact name".to_string(),
            });
        }
        1 => matches.into_iter().next().unwrap(),
        count => {
            return Err(ImportAnswerFailure {
                line_number,
                query_name,
                insurer_hospital_name,
                reason: format!("matched {count} insurer hospital rows by normalized exact name"),
            });
        }
    };

    store
        .upsert_insurer_hospital_answer(answer_from_match(insurer_id, &query_name, &matched_doc))
        .map_err(|err| ImportAnswerFailure {
            line_number,
            query_name,
            insurer_hospital_name,
            reason: format!("failed to upsert insurer hospital answer: {err:#}"),
        })?;

    Ok(())
}

fn answer_from_match(insurer_id: &str, query_name: &str, matched_doc: &SqliteDocument) -> SqliteInsurerHospitalAnswer {
    SqliteInsurerHospitalAnswer {
        insurer_id: insurer_id.to_string(),
        query_name: query_name.to_string(),
        matched_insurer_hospital_id: matched_doc.id.clone(),
        matched_insurer_hospital_code: payload_text(&matched_doc.payload, "insurer_hospital_code").unwrap_or_default(),
        matched_insurer_hospital_name: matched_doc.canonical_name.clone(),
        standard_hospital_id: payload_text(&matched_doc.payload, "standard_hospital_id"),
        standard_hospital_name: payload_text(&matched_doc.payload, "standard_hospital_name"),
        answer_type: "manual".to_string(),
        source: "import".to_string(),
        confidence: 100,
    }
}

fn answer_for_missing_hospital(insurer_id: &str, query_name: &str) -> SqliteInsurerHospitalAnswer {
    SqliteInsurerHospitalAnswer {
        insurer_id: insurer_id.to_string(),
        query_name: query_name.to_string(),
        matched_insurer_hospital_id: format!("{insurer_id}\t{NO_HOSPITAL_CODE}\t{query_name}"),
        matched_insurer_hospital_code: NO_HOSPITAL_CODE.to_string(),
        matched_insurer_hospital_name: query_name.to_string(),
        standard_hospital_id: None,
        standard_hospital_name: None,
        answer_type: "missing_hospital".to_string(),
        source: "import".to_string(),
        confidence: 100,
    }
}

fn is_no_hospital_placeholder(value: &str) -> bool {
    OTHER_HOSPITAL_NAMES.contains(&value.trim())
}

fn payload_text(payload: &serde_json::Value, key: &str) -> Option<String> {
    payload
        .get(key)
        .and_then(|value| value.as_str())
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(ToString::to_string)
}

fn print_summary(index_dir: &Path, insurer_id: &str, stats: &ImportAnswerStats) {
    println!(
        "imported insurer hospital answers for {} into {} (rows_read={}, rows_imported={}, rows_failed={})",
        insurer_id,
        index_dir.display(),
        stats.rows_read,
        stats.rows_imported,
        stats.failures.len()
    );
    for failure in &stats.failures {
        eprintln!(
            "line {} failed: query_name={:?} insurer_hospital_name={:?} reason={}",
            failure.line_number, failure.query_name, failure.insurer_hospital_name, failure.reason
        );
    }
}

fn print_usage() {
    eprintln!(
        "Usage: cargo run -p medical-search-sqlite --bin import_insurer_hospital_answers -- \\\n  --input <path/to/answers.csv> \\\n  --index-dir <path/to/sqlite-index> \\\n  [--insurer-id <zj>]"
    );
}

#[cfg(test)]
mod tests {
    use std::fs;

    use medical_search_sqlite::SqliteDocument;
    use serde_json::json;
    use tempfile::tempdir;

    use super::{
        answer_for_missing_hospital, answer_from_match, import_answers_from_csv, InsurerHospitalStore, NO_HOSPITAL_CODE,
    };

    fn sample_doc(id: &str, code: &str, name: &str) -> SqliteDocument {
        SqliteDocument {
            id: id.to_string(),
            canonical_name: name.to_string(),
            aliases: Vec::new(),
            payload: json!({
                "insurer_id": "zj",
                "insurer_hospital_code": code,
                "standard_hospital_id": "std-1",
                "standard_hospital_name": "标准医院",
            }),
        }
    }

    #[test]
    fn test_import_answers_from_csv_upserts_unique_matches() {
        let dir = tempdir().unwrap();
        let store = InsurerHospitalStore::create_in_dir(dir.path()).unwrap();
        store
            .rebuild_insurer_hospital_documents_from_documents(&[
                sample_doc("zj\t001", "001", "北京工人疗养院"),
                sample_doc("zj\t002", "002", "广东天河区妇幼保健院"),
            ])
            .unwrap();

        let input_path = dir.path().join("answers.csv");
        fs::write(
            &input_path,
            "首都医科大学附属北京康复医院,北京工人疗养院\n天河妇幼,广东天河区妇幼保健院\n",
        )
        .unwrap();

        let stats = import_answers_from_csv(&store, &input_path, "zj").unwrap();
        assert_eq!(stats.rows_read, 2);
        assert_eq!(stats.rows_imported, 2);
        assert!(stats.failures.is_empty());

        let answer = store
            .get_insurer_hospital_answer("zj", "首都医科大学附属北京康复医院")
            .unwrap()
            .unwrap();
        assert_eq!(answer.matched_insurer_hospital_id, "zj\t001");
        assert_eq!(answer.matched_insurer_hospital_code, "001");
        assert_eq!(answer.matched_insurer_hospital_name, "北京工人疗养院");
        assert_eq!(answer.standard_hospital_id.as_deref(), Some("std-1"));
        assert_eq!(answer.confidence, 100);
    }

    #[test]
    fn test_import_answers_from_csv_records_missing_and_ambiguous_rows() {
        let dir = tempdir().unwrap();
        let store = InsurerHospitalStore::create_in_dir(dir.path()).unwrap();
        store
            .rebuild_insurer_hospital_documents_from_documents(&[
                sample_doc("zj\t001", "001", "同名医院"),
                SqliteDocument {
                    id: "zj\tNO_HOSPITAL\t同名医院\t北京市\t北京市\t朝阳区".to_string(),
                    canonical_name: "同名医院".to_string(),
                    aliases: Vec::new(),
                    payload: json!({
                        "insurer_id": "zj",
                        "insurer_hospital_code": "NO_HOSPITAL",
                        "pv": "北京市",
                        "ct": "北京市",
                        "dt": "朝阳区",
                    }),
                },
            ])
            .unwrap();

        let input_path = dir.path().join("answers.csv");
        fs::write(&input_path, "查询一,不存在医院\n查询二,同名医院\n").unwrap();

        let stats = import_answers_from_csv(&store, &input_path, "zj").unwrap();
        assert_eq!(stats.rows_read, 2);
        assert_eq!(stats.rows_imported, 0);
        assert_eq!(stats.failures.len(), 2);
        assert!(stats.failures[0].reason.contains("no insurer hospital matched"));
        assert!(stats.failures[1].reason.contains("matched 2 insurer hospital rows"));
    }

    #[test]
    fn test_answer_from_match_uses_document_payload() {
        let answer = answer_from_match("zj", "查询医院", &sample_doc("zj\t001", "001", "保司医院"));
        assert_eq!(answer.insurer_id, "zj");
        assert_eq!(answer.query_name, "查询医院");
        assert_eq!(answer.matched_insurer_hospital_id, "zj\t001");
        assert_eq!(answer.matched_insurer_hospital_code, "001");
        assert_eq!(answer.matched_insurer_hospital_name, "保司医院");
        assert_eq!(answer.standard_hospital_name.as_deref(), Some("标准医院"));
        assert_eq!(answer.answer_type, "manual");
        assert_eq!(answer.source, "import");
        assert_eq!(answer.confidence, 100);
    }

    #[test]
    fn test_import_answers_from_csv_treats_other_hospital_as_missing_hospital() {
        let dir = tempdir().unwrap();
        let store = InsurerHospitalStore::create_in_dir(dir.path()).unwrap();

        let input_path = dir.path().join("answers.csv");
        fs::write(&input_path, "北京西京中医医院,其他医院\n").unwrap();

        let stats = import_answers_from_csv(&store, &input_path, "zj").unwrap();
        assert_eq!(stats.rows_read, 1);
        assert_eq!(stats.rows_imported, 1);
        assert!(stats.failures.is_empty());

        let answer = store
            .get_insurer_hospital_answer("zj", "北京西京中医医院")
            .unwrap()
            .unwrap();
        assert_eq!(answer.matched_insurer_hospital_code, NO_HOSPITAL_CODE);
        assert_eq!(answer.matched_insurer_hospital_name, "北京西京中医医院");
        assert_eq!(answer.answer_type, "missing_hospital");
    }

    #[test]
    fn test_answer_for_missing_hospital_uses_query_name() {
        let answer = answer_for_missing_hospital("zj", "北京西京中医医院");
        assert_eq!(answer.matched_insurer_hospital_code, NO_HOSPITAL_CODE);
        assert_eq!(answer.matched_insurer_hospital_name, "北京西京中医医院");
        assert_eq!(answer.answer_type, "missing_hospital");
        assert_eq!(answer.source, "import");
    }
}
