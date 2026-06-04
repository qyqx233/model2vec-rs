use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::Value;

use super::NO_HOSPITAL_CODE;

pub(crate) fn text_value(value: impl AsRef<str>) -> String {
    value.as_ref().trim().to_string()
}

pub(crate) fn now_iso() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    chrono_like_iso(secs)
}

fn chrono_like_iso(secs: u64) -> String {
    use std::fmt::Write as _;
    let ts = secs as i64;
    let days = ts.div_euclid(86_400);
    let secs_of_day = ts.rem_euclid(86_400);
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = mp + if mp < 10 { 3 } else { -9 };
    let year = y + if month <= 2 { 1 } else { 0 };

    let hour = (secs_of_day / 3_600) as u32;
    let minute = ((secs_of_day % 3_600) / 60) as u32;
    let second = (secs_of_day % 60) as u32;

    let mut out = String::with_capacity(19);
    let _ = write!(
        out,
        "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}",
        year, month, day, hour, minute, second
    );
    out
}

pub(crate) fn map_doc_id(insurer_id: &str, code: &str) -> String {
    format!("{insurer_id}\t{code}")
}

pub(crate) fn is_no_hospital_code(code: &str) -> bool {
    code.trim() == NO_HOSPITAL_CODE
}

pub(crate) fn split_doc_id(id: &str) -> Option<(String, String)> {
    let (insurer_id, code) = id.split_once('\t')?;
    Some((insurer_id.to_string(), code.to_string()))
}

pub(crate) fn normalize_text(value: &str) -> String {
    let mut normalized = String::with_capacity(value.len());
    for ch in value.trim().chars() {
        let ch = match ch {
            '（' | '[' | '【' => '(',
            '）' | ']' | '】' => ')',
            '\u{3000}' | '\u{00a0}' | ' ' | '/' | '\\' | '·' => continue,
            '\u{FF01}'..='\u{FF5E}' => char::from_u32((ch as u32) - 0xFEE0).unwrap_or(ch),
            _ => ch,
        };
        normalized.extend(ch.to_lowercase());
    }
    normalized
}

pub(crate) fn payload_text(payload: &Value, keys: &[&str]) -> Option<String> {
    keys.iter().find_map(|key| {
        payload.get(*key).and_then(|value| match value {
            Value::String(s) if !s.trim().is_empty() => Some(s.trim().to_string()),
            Value::Number(n) => Some(n.to_string()),
            Value::Bool(b) => Some(b.to_string()),
            _ => None,
        })
    })
}
