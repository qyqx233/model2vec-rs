use std::{
    fs::File,
    io::{BufRead, BufReader, Lines},
    path::Path,
    str::FromStr,
};

use anyhow::{anyhow, Context};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::search::domain::SearchDomain;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchDocument {
    pub id: String,
    pub domain: SearchDomain,
    pub canonical_name: String,
    pub aliases: Vec<String>,
    pub payload: Value,
}

#[derive(Debug, Clone, Copy)]
pub enum InputFormat {
    Csv,
    Jsonl,
}

#[derive(Debug, Default, Clone, Copy)]
pub struct ImportStats {
    pub rows_read: u64,
    pub rows_indexed: u64,
}

pub struct DocumentStream {
    inner: DocumentStreamInner,
    domain: SearchDomain,
}

enum DocumentStreamInner {
    Csv(csv::DeserializeRecordsIntoIter<File, CsvRow>),
    Jsonl(Lines<BufReader<File>>),
}

#[derive(Debug, Deserialize)]
struct CsvRow {
    id: String,
    canonical_name: String,
    #[serde(default)]
    aliases: String,
    #[serde(default)]
    payload_json: String,
}

#[derive(Debug, Deserialize)]
struct JsonlRow {
    id: String,
    canonical_name: String,
    #[serde(default)]
    aliases: Vec<String>,
    #[serde(default = "default_payload")]
    payload: Value,
}

fn default_payload() -> Value {
    json!({})
}

impl FromStr for InputFormat {
    type Err = anyhow::Error;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.trim().to_ascii_lowercase().as_str() {
            "csv" => Ok(Self::Csv),
            "jsonl" | "jsonlines" => Ok(Self::Jsonl),
            other => Err(anyhow!("unsupported input format: {other}")),
        }
    }
}

impl InputFormat {
    pub fn detect(path: &Path) -> anyhow::Result<Self> {
        let ext = path
            .extension()
            .and_then(|value| value.to_str())
            .ok_or_else(|| anyhow!("cannot infer file format from path: {}", path.display()))?;

        Self::from_str(ext)
    }
}

impl DocumentStream {
    pub fn open(path: &Path, domain: SearchDomain, format: Option<InputFormat>) -> anyhow::Result<Self> {
        let format = format.unwrap_or(InputFormat::detect(path)?);
        let file = File::open(path).with_context(|| format!("failed to open {}", path.display()))?;

        let inner = match format {
            InputFormat::Csv => {
                let reader = csv::ReaderBuilder::new().flexible(true).from_reader(file);
                DocumentStreamInner::Csv(reader.into_deserialize())
            }
            InputFormat::Jsonl => DocumentStreamInner::Jsonl(BufReader::new(file).lines()),
        };

        Ok(Self { inner, domain })
    }

    pub fn next_document(&mut self) -> anyhow::Result<Option<SearchDocument>> {
        match &mut self.inner {
            DocumentStreamInner::Csv(rows) => match rows.next() {
                Some(row) => {
                    let row: CsvRow = row.context("failed to parse CSV row")?;
                    Ok(Some(SearchDocument {
                        id: required_value("id", row.id)?,
                        domain: self.domain,
                        canonical_name: required_value("canonical_name", row.canonical_name)?,
                        aliases: parse_aliases_csv(&row.aliases),
                        payload: parse_payload_json(&row.payload_json)?,
                    }))
                }
                None => Ok(None),
            },
            DocumentStreamInner::Jsonl(lines) => loop {
                match lines.next() {
                    Some(line) => {
                        let line = line.context("failed to read JSONL line")?;
                        if line.trim().is_empty() {
                            continue;
                        }
                        let row: JsonlRow = serde_json::from_str(&line).context("failed to parse JSONL row")?;
                        return Ok(Some(SearchDocument {
                            id: required_value("id", row.id)?,
                            domain: self.domain,
                            canonical_name: required_value("canonical_name", row.canonical_name)?,
                            aliases: row.aliases,
                            payload: row.payload,
                        }));
                    }
                    None => return Ok(None),
                }
            },
        }
    }
}

pub fn parse_aliases_csv(raw: &str) -> Vec<String> {
    let mut values = Vec::new();
    for item in raw.split('|') {
        let item = item.trim();
        if item.is_empty() || values.iter().any(|existing| existing == item) {
            continue;
        }
        values.push(item.to_string());
    }
    values
}

fn parse_payload_json(raw: &str) -> anyhow::Result<Value> {
    if raw.trim().is_empty() {
        return Ok(json!({}));
    }
    serde_json::from_str(raw).context("failed to parse payload_json")
}

fn required_value(field_name: &str, value: String) -> anyhow::Result<String> {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        return Err(anyhow!("{field_name} is empty"));
    }
    Ok(trimmed.to_string())
}
