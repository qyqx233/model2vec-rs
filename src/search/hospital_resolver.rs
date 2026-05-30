use std::collections::{HashMap, HashSet};

use anyhow::Context;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::search::{
    bm25::{AgentSearchHit, SearchQuery, SearchService},
    domain::SearchDomain,
};

const HOSPITAL_TAIL_KEYWORDS: [&str; 8] = [
    "社区卫生服务中心",
    "社区卫生服务站",
    "医学中心",
    "门诊部",
    "卫生院",
    "保健院",
    "防治所",
    "医院",
];
const BRANCH_SUFFIXES: [&str; 11] = [
    "总院区",
    "总院",
    "院区",
    "分院",
    "门诊部",
    "门诊",
    "本部",
    "东区",
    "西区",
    "南区",
    "北区",
];

#[derive(Debug, Clone, Deserialize)]
pub struct HospitalNormalizeRequest {
    pub name: String,
    #[serde(default)]
    pub province: Option<String>,
    #[serde(default)]
    pub city: Option<String>,
    #[serde(default)]
    pub district: Option<String>,
    #[serde(default)]
    pub limit: Option<usize>,
}

#[derive(Debug, Clone, Serialize)]
pub struct HospitalNormalizeResponse {
    pub query: String,
    pub normalized_query: String,
    pub candidates: Vec<HospitalCandidate>,
}

#[derive(Debug, Clone, Serialize)]
pub struct HospitalCandidate {
    pub id: String,
    pub name: String,
    pub confidence: f32,
    pub score: u8,
    pub match_details: HospitalMatchDetails,
    pub reasons: Vec<String>,
    pub payload: Value,
}

#[derive(Debug, Clone, Serialize)]
pub struct HospitalMatchDetails {
    pub name_match: f32,
    pub alias_match: f32,
    pub province_match: bool,
    pub city_match: bool,
}

pub fn normalize_hospital(
    service: &SearchService,
    req: HospitalNormalizeRequest,
) -> anyhow::Result<HospitalNormalizeResponse> {
    let limit = req
        .limit
        .unwrap_or(SearchDomain::Hospital.config().default_limit)
        .min(SearchDomain::Hospital.config().max_limit)
        .max(1);
    let recall_limit = (limit * 3).max(20).min(SearchDomain::Hospital.config().max_limit);

    let normalized_query = normalize_hospital_text(&req.name);
    let variants = hospital_query_variants(&req.name);
    let hits = recall_variant_hits(service, &variants, recall_limit)?;
    let mut candidates = score_candidates(&req, &normalized_query, &variants, hits);
    candidates.truncate(limit);

    Ok(HospitalNormalizeResponse {
        query: req.name,
        normalized_query,
        candidates,
    })
}

fn recall_variant_hits(
    service: &SearchService,
    variants: &[String],
    recall_limit: usize,
) -> anyhow::Result<Vec<AgentSearchHit>> {
    let mut by_id: HashMap<String, AgentSearchHit> = HashMap::new();
    for variant in variants {
        let result = service.search_for_agent(
            SearchDomain::Hospital,
            SearchQuery {
                raw_query: variant.clone(),
                limit: recall_limit,
            },
        )?;
        for hit in result.hits {
            by_id
                .entry(hit.document.id.clone())
                .and_modify(|existing| {
                    if hit.score > existing.score {
                        *existing = hit.clone();
                    }
                })
                .or_insert(hit);
        }
    }

    let mut hits: Vec<_> = by_id.into_values().collect();
    hits.sort_by(|left, right| right.score.total_cmp(&left.score));
    Ok(hits)
}

fn score_candidates(
    req: &HospitalNormalizeRequest,
    normalized_query: &str,
    variants: &[String],
    hits: Vec<AgentSearchHit>,
) -> Vec<HospitalCandidate> {
    let max_tantivy_score = hits.iter().map(|hit| hit.score).fold(0.0_f32, f32::max).max(1.0);
    let variant_set: HashSet<&str> = variants.iter().map(String::as_str).collect();
    let mut seen = HashSet::new();
    let mut candidates = Vec::new();

    for hit in hits {
        let doc = hit.document;
        if !seen.insert(doc.id.clone()) {
            continue;
        }
        if !matches_required_context(req.province.as_deref(), &doc.payload, &["pv", "province"]) {
            continue;
        }
        if !matches_required_context(req.city.as_deref(), &doc.payload, &["ct", "city"]) {
            continue;
        }

        let mut score = 20.0 + 25.0 * (hit.score / max_tantivy_score);
        let mut exactish = false;
        let mut reasons = Vec::new();
        let canonical = normalize_hospital_text(&doc.canonical_name);
        let mut name_match = 0.0_f32;

        if variant_set.contains(canonical.as_str()) {
            name_match = 1.0;
            score = score.max(92.0);
            exactish = true;
            reasons.push("variant_exact".to_string());
        } else if canonical == normalized_query {
            name_match = 1.0;
            score = score.max(90.0);
            exactish = true;
            reasons.push("name_exact".to_string());
        } else if contains_normalized_variant(&canonical, &variant_set) {
            name_match = 0.8;
            score = score.max(76.0);
            reasons.push("name_contains_query".to_string());
        }

        let normalized_aliases: Vec<String> = doc.aliases.iter().map(|alias| normalize_hospital_text(alias)).collect();
        let mut alias_match = 0.0_f32;
        if normalized_aliases
            .iter()
            .any(|alias| variant_set.contains(alias.as_str()) || alias == normalized_query)
        {
            alias_match = 1.0;
            score = score.max(90.0);
            exactish = true;
            reasons.push("alias_exact".to_string());
        } else if normalized_aliases
            .iter()
            .any(|alias| contains_normalized_variant(alias, &variant_set))
        {
            alias_match = 0.8;
            score = score.max(76.0);
            reasons.push("alias_contains_query".to_string());
        }

        let province_match = has_context_match(req.province.as_deref(), &doc.payload, &["pv", "province"]);
        let city_match = has_context_match(req.city.as_deref(), &doc.payload, &["ct", "city"]);
        add_context_score(
            req.province.as_deref(),
            &doc.payload,
            &mut score,
            &mut reasons,
            &["pv", "province"],
            "same_province",
            4.0,
        );
        add_context_score(
            req.city.as_deref(),
            &doc.payload,
            &mut score,
            &mut reasons,
            &["ct", "city"],
            "same_city",
            8.0,
        );

        if !exactish {
            score = score.min(90.0);
        }
        score = score.clamp(0.0, 100.0);
        let rounded = score.round() as u8;

        candidates.push(HospitalCandidate {
            id: doc.id,
            name: doc.canonical_name,
            confidence: (rounded as f32) / 100.0,
            score: rounded,
            match_details: HospitalMatchDetails {
                name_match,
                alias_match,
                province_match,
                city_match,
            },
            reasons,
            payload: doc.payload,
        });
    }

    candidates.sort_by(|left, right| right.score.cmp(&left.score).then_with(|| left.name.cmp(&right.name)));
    candidates
}

fn contains_normalized_variant(value: &str, variants: &HashSet<&str>) -> bool {
    variants
        .iter()
        .any(|variant| !variant.is_empty() && value != *variant && value.contains(*variant))
}

fn matches_required_context(input: Option<&str>, payload: &Value, keys: &[&str]) -> bool {
    let Some(input) = input.map(str::trim).filter(|value| !value.is_empty()) else {
        return true;
    };
    has_context_match(Some(input), payload, keys)
}

fn has_context_match(input: Option<&str>, payload: &Value, keys: &[&str]) -> bool {
    let Some(input) = input.map(str::trim).filter(|value| !value.is_empty()) else {
        return false;
    };
    payload_text_any(payload, keys)
        .as_deref()
        .map(|value| normalize_hospital_text(value) == normalize_hospital_text(input))
        .unwrap_or(false)
}

fn add_context_score(
    input: Option<&str>,
    payload: &Value,
    score: &mut f32,
    reasons: &mut Vec<String>,
    keys: &[&str],
    reason: &str,
    points: f32,
) {
    if has_context_match(input, payload, keys) {
        *score += points;
        reasons.push(reason.to_string());
    }
}

fn payload_text_any(payload: &Value, keys: &[&str]) -> Option<String> {
    keys.iter().find_map(|key| payload_text(payload, key))
}

fn payload_text(payload: &Value, key: &str) -> Option<String> {
    payload.get(key)?.as_str().map(str::trim).and_then(|value| {
        if value.is_empty() {
            None
        } else {
            Some(value.to_string())
        }
    })
}

fn normalize_hospital_text(name: &str) -> String {
    let mut normalized = String::with_capacity(name.len());
    for ch in name.trim().chars() {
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

fn hospital_query_variants(query: &str) -> Vec<String> {
    let base = normalize_hospital_text(query);
    let mut candidates = Vec::new();
    push_unique(&mut candidates, base.clone());

    let mut current = base.clone();
    while let Some((outer, inner)) = strip_trailing_parenthesized(&current) {
        push_unique(&mut candidates, outer.clone());
        if contains_hospital_tail(&inner) {
            push_unique(&mut candidates, normalize_hospital_text(&inner));
        }
        current = outer;
    }

    if base.ends_with("门诊") {
        push_unique(&mut candidates, format!("{base}部"));
    }

    if let Some(main_name) = strip_branch_suffix(&base) {
        push_unique(&mut candidates, main_name);
    }

    if let Some((left, right)) = split_compound_hospital_name(&base) {
        push_unique(&mut candidates, left);
        push_unique(&mut candidates, right);
    }

    candidates
}

fn push_unique(candidates: &mut Vec<String>, value: String) {
    let value = value.trim();
    if value.is_empty() || candidates.iter().any(|existing| existing == value) {
        return;
    }
    candidates.push(value.to_string());
}

fn contains_hospital_tail(name: &str) -> bool {
    HOSPITAL_TAIL_KEYWORDS.iter().any(|keyword| name.contains(keyword))
}

fn strip_trailing_parenthesized(name: &str) -> Option<(String, String)> {
    if !name.ends_with(')') {
        return None;
    }

    let mut depth = 0usize;
    for (idx, ch) in name.char_indices().rev() {
        match ch {
            ')' => depth += 1,
            '(' => {
                depth = depth.checked_sub(1)?;
                if depth == 0 {
                    let outer = name[..idx].trim().to_string();
                    let inner = name[idx + '('.len_utf8()..name.len() - ')'.len_utf8()]
                        .trim()
                        .to_string();
                    return Some((outer, inner));
                }
            }
            _ => {}
        }
    }

    None
}

fn split_compound_hospital_name(name: &str) -> Option<(String, String)> {
    let mut end_positions = Vec::new();
    for keyword in HOSPITAL_TAIL_KEYWORDS {
        let mut start = 0usize;
        while start < name.len() {
            let Some(pos) = name[start..].find(keyword) else {
                break;
            };
            let end = start + pos + keyword.len();
            end_positions.push(end);
            start += pos + keyword.len();
        }
    }
    end_positions.sort_unstable();
    end_positions.dedup();

    for end in end_positions {
        let left = name[..end].trim();
        let right = name[end..].trim_matches(|ch| matches!(ch, '(' | ')' | '/' | ' ' | '·'));
        if !left.is_empty() && !right.is_empty() && contains_hospital_tail(right) {
            return Some((left.to_string(), right.to_string()));
        }
    }
    None
}

fn strip_branch_suffix(name: &str) -> Option<String> {
    for suffix in BRANCH_SUFFIXES {
        if !name.ends_with(suffix) {
            continue;
        }
        let stem = &name[..name.len() - suffix.len()];
        if let Some((left, _)) = split_compound_hospital_name(stem) {
            return Some(left);
        }
        if let Some(pos) = stem.rfind("医院") {
            return Some(stem[..pos + "医院".len()].to_string());
        }
        if let Some(pos) = stem.rfind("中心") {
            return Some(stem[..pos + "中心".len()].to_string());
        }
    }
    None
}

pub fn validate_request(req: &HospitalNormalizeRequest) -> anyhow::Result<()> {
    if req.name.trim().is_empty() {
        anyhow::bail!("name is empty");
    }
    if let Some(limit) = req.limit {
        if limit == 0 {
            anyhow::bail!("limit must be greater than 0");
        }
    }
    req.name.chars().next().context("name is empty after validation")?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::hospital_query_variants;

    #[test]
    fn test_hospital_query_variants_strip_branch_suffix() {
        let variants = hospital_query_variants("苏州市立医院北区");
        assert!(variants.contains(&"苏州市立医院".to_string()));
    }

    #[test]
    fn test_hospital_query_variants_expand_clinic_suffix() {
        let variants = hospital_query_variants("苏州市立医院门诊");
        assert!(variants.contains(&"苏州市立医院门诊部".to_string()));
    }
}
