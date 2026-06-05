use std::{
    collections::{HashMap, HashSet},
    fs::File,
    io::{BufRead, BufReader},
    path::{Path, PathBuf},
};

use anyhow::{anyhow, Context};
use jieba_rs::Jieba;
use serde::Serialize;
use serde_json::Value;

use crate::search::{
    document_import::InputFormat,
    hospital_normalize::{jieba_normalized_tokens, normalize_text},
};

const PRIMARY_NAME_KEYS: [&str; 6] = [
    "canonical_name",
    "insurer_hospital_name",
    "hospital_name",
    "name",
    "收款单位",
    "医院名称",
];
const ALIAS_KEYS: [&str; 4] = ["aliases", "alias", "标准医院别名", "标准别名"];
const DICT_HOSPITAL_TAILS: [&str; 10] = [
    "医院",
    "卫生院",
    "保健院",
    "服务中心",
    "服务站",
    "门诊部",
    "门诊",
    "诊所",
    "防治所",
    "医学中心",
];
const DICT_REJECT_TERMS: [&str; 1] = ["结合医院"];

#[derive(Debug, Clone, Serialize)]
pub struct HospitalTermStat {
    pub term: String,
    pub kind: String,
    pub doc_freq: u64,
    pub total_freq: u64,
    pub examples: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct HospitalTermMiningReport {
    pub input_path: String,
    pub format: String,
    pub rows_read: u64,
    pub names_read: u64,
    pub unique_terms: usize,
    pub min_doc_freq: usize,
    pub max_ngram: usize,
    pub include_aliases: bool,
    pub terms: Vec<HospitalTermStat>,
}

#[derive(Debug, Clone, Serialize)]
pub struct HospitalJiebaDictEntry {
    pub term: String,
    pub doc_freq: u64,
    pub total_freq: u64,
    pub source_kind: String,
    pub baseline_tokens: Vec<String>,
    pub examples: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct HospitalJiebaDictReport {
    pub input_path: String,
    pub format: String,
    pub rows_read: u64,
    pub names_read: u64,
    pub min_doc_freq: usize,
    pub max_ngram: usize,
    pub include_aliases: bool,
    pub unique_candidates: usize,
    pub entries: Vec<HospitalJiebaDictEntry>,
}

#[derive(Debug, Default)]
struct TermAccumulator {
    total_freq: u64,
    doc_freq: u64,
    examples: Vec<String>,
}

pub fn mine_hospital_terms(
    input: &Path,
    format: Option<InputFormat>,
    min_doc_freq: usize,
    top_k: usize,
    max_ngram: usize,
    include_aliases: bool,
) -> anyhow::Result<HospitalTermMiningReport> {
    let format = match format {
        Some(format) => format,
        None => InputFormat::detect(input)?,
    };
    let mut rows_read = 0_u64;
    let mut names_read = 0_u64;
    let mut stats: HashMap<(String, String), TermAccumulator> = HashMap::new();

    match format {
        InputFormat::Csv => {
            let file = File::open(input).with_context(|| format!("failed to open {}", input.display()))?;
            let mut reader = csv::ReaderBuilder::new().flexible(true).from_reader(file);
            let headers = reader
                .headers()
                .context("failed to read CSV headers")?
                .iter()
                .map(|value| value.to_string())
                .collect::<Vec<_>>();
            for row in reader.records() {
                rows_read += 1;
                let row = row.context("failed to parse CSV row")?;
                let names = extract_names_from_csv_row(&headers, &row, include_aliases);
                names_read += names.len() as u64;
                for name in names {
                    collect_name_terms(&name, max_ngram, &mut stats);
                }
            }
        }
        InputFormat::Jsonl => {
            let file = File::open(input).with_context(|| format!("failed to open {}", input.display()))?;
            for line in BufReader::new(file).lines() {
                let line = line.context("failed to read JSONL line")?;
                if line.trim().is_empty() {
                    continue;
                }
                rows_read += 1;
                let value: Value = serde_json::from_str(&line).context("failed to parse JSONL row")?;
                let names = extract_names_from_json_value(&value, include_aliases);
                names_read += names.len() as u64;
                for name in names {
                    collect_name_terms(&name, max_ngram, &mut stats);
                }
            }
        }
    }

    let mut terms = stats
        .into_iter()
        .filter_map(|((term, kind), acc)| {
            (acc.doc_freq >= min_doc_freq as u64).then_some(HospitalTermStat {
                term,
                kind,
                doc_freq: acc.doc_freq,
                total_freq: acc.total_freq,
                examples: acc.examples,
            })
        })
        .collect::<Vec<_>>();
    let unique_terms = terms.len();

    terms.sort_by(|left, right| {
        right
            .doc_freq
            .cmp(&left.doc_freq)
            .then_with(|| right.total_freq.cmp(&left.total_freq))
            .then_with(|| right.term.chars().count().cmp(&left.term.chars().count()))
            .then_with(|| left.kind.cmp(&right.kind))
            .then_with(|| left.term.cmp(&right.term))
    });
    if top_k > 0 && terms.len() > top_k {
        terms.truncate(top_k);
    }

    Ok(HospitalTermMiningReport {
        input_path: input.display().to_string(),
        format: format_name(format).to_string(),
        rows_read,
        names_read,
        unique_terms,
        min_doc_freq,
        max_ngram,
        include_aliases,
        terms,
    })
}

fn format_name(format: InputFormat) -> &'static str {
    match format {
        InputFormat::Csv => "csv",
        InputFormat::Jsonl => "jsonl",
    }
}

fn extract_names_from_csv_row(headers: &[String], row: &csv::StringRecord, include_aliases: bool) -> Vec<String> {
    let mut names = Vec::new();
    for key in PRIMARY_NAME_KEYS {
        if let Some(value) = csv_value(headers, row, key) {
            push_name(&mut names, value);
        }
    }
    if include_aliases {
        for key in ALIAS_KEYS {
            if let Some(value) = csv_value(headers, row, key) {
                for alias in split_aliases(value) {
                    push_name(&mut names, &alias);
                }
            }
        }
    }
    names
}

fn extract_names_from_json_value(value: &Value, include_aliases: bool) -> Vec<String> {
    let mut names = Vec::new();
    for key in PRIMARY_NAME_KEYS {
        if let Some(raw) = value.get(key) {
            push_json_name(&mut names, raw);
        }
    }
    if include_aliases {
        for key in ALIAS_KEYS {
            if let Some(raw) = value.get(key) {
                match raw {
                    Value::Array(items) => {
                        for item in items {
                            push_json_name(&mut names, item);
                        }
                    }
                    _ => push_json_name(&mut names, raw),
                }
            }
        }
    }
    names
}

fn csv_value<'a>(headers: &[String], row: &'a csv::StringRecord, key: &str) -> Option<&'a str> {
    let index = headers.iter().position(|header| header == key)?;
    row.get(index).map(str::trim).filter(|value| !value.is_empty())
}

fn push_json_name(names: &mut Vec<String>, raw: &Value) {
    match raw {
        Value::String(value) => {
            for part in split_aliases(value) {
                push_name(names, &part);
            }
        }
        _ => {}
    }
}

fn split_aliases(raw: &str) -> Vec<String> {
    let mut values = Vec::new();
    let mut current = String::new();
    for ch in raw.chars() {
        if matches!(ch, '|' | ',' | '，' | '、' | ';' | '；' | '\n' | '\r' | '\t') {
            push_name(&mut values, &current);
            current.clear();
        } else {
            current.push(ch);
        }
    }
    push_name(&mut values, &current);
    values
}

fn push_name(names: &mut Vec<String>, raw: &str) {
    let trimmed = raw.trim();
    if trimmed.is_empty() || names.iter().any(|existing| existing == trimmed) {
        return;
    }
    names.push(trimmed.to_string());
}

fn collect_name_terms(name: &str, max_ngram: usize, stats: &mut HashMap<(String, String), TermAccumulator>) {
    let tokens = jieba_normalized_tokens(name)
        .into_iter()
        .filter(|token| token.chars().count() >= 2)
        .collect::<Vec<_>>();
    if tokens.is_empty() {
        return;
    }

    let mut doc_seen = HashSet::new();
    for token in &tokens {
        register_term(stats, &mut doc_seen, token, "token", name);
    }

    let upper = max_ngram.max(1).min(6);
    for width in 2..=upper {
        if tokens.len() < width {
            continue;
        }
        for window in tokens.windows(width) {
            let term = window.join("");
            if term.chars().count() < 2 {
                continue;
            }
            let kind = format!("{width}gram");
            register_term(stats, &mut doc_seen, &term, &kind, name);
        }
    }
}

fn register_term(
    stats: &mut HashMap<(String, String), TermAccumulator>,
    doc_seen: &mut HashSet<(String, String)>,
    raw_term: &str,
    kind: &str,
    example_name: &str,
) {
    let term = normalize_text(raw_term);
    if term.is_empty() {
        return;
    }
    let key = (term, kind.to_string());
    let entry = stats.entry(key.clone()).or_default();
    entry.total_freq += 1;
    if doc_seen.insert(key.clone()) {
        entry.doc_freq += 1;
        if entry.examples.len() < 3 && !entry.examples.iter().any(|value| value == example_name) {
            entry.examples.push(example_name.to_string());
        }
    }
}

pub fn parse_input_format(value: Option<String>) -> anyhow::Result<Option<InputFormat>> {
    value.as_deref().map(str::parse::<InputFormat>).transpose()
}

pub fn validate_term_mining_input(input: PathBuf) -> anyhow::Result<PathBuf> {
    if !input.exists() {
        return Err(anyhow!("input path does not exist: {}", input.display()));
    }
    Ok(input)
}

pub fn generate_hospital_jieba_dict(
    input: &Path,
    format: Option<InputFormat>,
    min_doc_freq: usize,
    max_ngram: usize,
    include_aliases: bool,
) -> anyhow::Result<HospitalJiebaDictReport> {
    let mined = mine_hospital_terms(input, format, min_doc_freq, 0, max_ngram, include_aliases)?;
    let baseline = Jieba::new();
    let mut entries = mined
        .terms
        .into_iter()
        .filter_map(|term| build_dict_entry(&baseline, term))
        .collect::<Vec<_>>();

    entries.sort_by(|left, right| {
        right
            .doc_freq
            .cmp(&left.doc_freq)
            .then_with(|| right.total_freq.cmp(&left.total_freq))
            .then_with(|| right.term.chars().count().cmp(&left.term.chars().count()))
            .then_with(|| left.term.cmp(&right.term))
    });
    entries.dedup_by(|left, right| left.term == right.term);

    Ok(HospitalJiebaDictReport {
        input_path: mined.input_path,
        format: mined.format,
        rows_read: mined.rows_read,
        names_read: mined.names_read,
        min_doc_freq: mined.min_doc_freq,
        max_ngram: mined.max_ngram,
        include_aliases: mined.include_aliases,
        unique_candidates: entries.len(),
        entries,
    })
}

pub fn write_hospital_jieba_dict(path: &Path, report: &HospitalJiebaDictReport) -> anyhow::Result<()> {
    let mut lines = vec![
        "# Generated by `cargo run --features search -- generate-hospital-jieba-dict`".to_string(),
        format!("# input_path={}", report.input_path),
        format!("# min_doc_freq={}", report.min_doc_freq),
        format!("# max_ngram={}", report.max_ngram),
        String::new(),
    ];
    for entry in &report.entries {
        lines.push(entry.term.clone());
    }
    std::fs::write(path, lines.join("\n") + "\n").with_context(|| format!("failed to write {}", path.display()))
}

fn build_dict_entry(baseline: &Jieba, term: HospitalTermStat) -> Option<HospitalJiebaDictEntry> {
    if !is_hospital_like_dict_term(&term.term) {
        return None;
    }
    let baseline_tokens = baseline
        .cut(&term.term, false)
        .into_iter()
        .map(normalize_text)
        .filter(|token| !token.is_empty())
        .collect::<Vec<_>>();
    if baseline_tokens.len() <= 1 && baseline_tokens.first().map(String::as_str) == Some(term.term.as_str()) {
        return None;
    }
    Some(HospitalJiebaDictEntry {
        term: term.term,
        doc_freq: term.doc_freq,
        total_freq: term.total_freq,
        source_kind: term.kind,
        baseline_tokens,
        examples: term.examples,
    })
}

fn is_hospital_like_dict_term(term: &str) -> bool {
    term.chars().count() >= 3
        && !DICT_REJECT_TERMS.contains(&term)
        && DICT_HOSPITAL_TAILS.iter().any(|suffix| term.ends_with(suffix))
}

#[cfg(test)]
mod tests {
    use std::io::Write;

    use tempfile::NamedTempFile;

    use super::{generate_hospital_jieba_dict, mine_hospital_terms};
    use crate::search::document_import::InputFormat;

    #[test]
    fn test_mine_hospital_terms_collects_tokens_and_ngrams() {
        let mut file = NamedTempFile::new().expect("temp file");
        writeln!(
            file,
            "{{\"canonical_name\":\"沧州市妇幼保健医院\",\"aliases\":[\"沧州市妇幼保健院\"]}}"
        )
        .expect("write first row");
        writeln!(
            file,
            "{{\"canonical_name\":\"安宁市妇幼保健院\",\"aliases\":[\"安宁市妇幼保健医院\"]}}"
        )
        .expect("write second row");

        let report = mine_hospital_terms(file.path(), Some(InputFormat::Jsonl), 1, 0, 3, true).expect("mine terms");
        assert!(report
            .terms
            .iter()
            .any(|item| item.term == "妇幼保健" && item.kind == "token"));
        assert!(report.terms.iter().any(|item| item.kind == "2gram"));
    }

    #[test]
    fn test_generate_hospital_jieba_dict_only_keeps_split_hospital_like_terms() {
        let mut file = NamedTempFile::new().expect("temp file");
        writeln!(file, "{{\"canonical_name\":\"上海市第二人民医院\"}}").expect("write row1");
        writeln!(file, "{{\"canonical_name\":\"上海市第二人民医院\"}}").expect("write row2");
        writeln!(file, "{{\"canonical_name\":\"上海市人民医院\"}}").expect("write row3");

        let report =
            generate_hospital_jieba_dict(file.path(), Some(InputFormat::Jsonl), 1, 3, false).expect("generate dict");
        assert!(report.entries.iter().any(|item| item.term == "第二人民医院"));
        assert!(!report.entries.iter().any(|item| item.term == "第二人民"));
    }
}
