use serde_json::Value;

use crate::hospital_normalize::normalized_tokens;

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

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum HospitalQueryVariantTier {
    Weak,
    Medium,
    Strong,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum HospitalLocationMatchLevel {
    Unknown,
    ProvinceOnly,
    ExactCity,
    ExactDistrict,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HospitalQueryVariant {
    pub value: String,
    pub tier: HospitalQueryVariantTier,
}

pub fn normalize_hospital_text(name: &str) -> String {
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

pub fn hospital_query_variants_with_tier(query: &str) -> Vec<HospitalQueryVariant> {
    let base = normalize_hospital_text(query);
    let mut candidates = Vec::new();
    push_unique_variant(&mut candidates, base.clone(), HospitalQueryVariantTier::Strong);

    let mut current = base.clone();
    while let Some((outer, inner)) = strip_trailing_parenthesized(&current) {
        push_unique_variant(&mut candidates, outer.clone(), HospitalQueryVariantTier::Strong);
        if contains_hospital_tail(&inner) {
            push_unique_variant(
                &mut candidates,
                normalize_hospital_text(&inner),
                HospitalQueryVariantTier::Strong,
            );
        }
        current = outer;
    }

    if base.ends_with("门诊") {
        push_expanded_variant(&mut candidates, format!("{base}部"));
    }

    if let Some(main_name) = strip_branch_suffix(&base) {
        push_expanded_variant(&mut candidates, main_name);
    }

    if let Some((left, right)) = split_compound_hospital_name(&base) {
        push_expanded_variant(&mut candidates, left);
        push_expanded_variant(&mut candidates, right);
    }

    candidates
}

pub fn effective_hospital_query_variants(
    variants: &[HospitalQueryVariant],
    min_tier: HospitalQueryVariantTier,
) -> Vec<String> {
    variants
        .iter()
        .filter(|variant| {
            variant.tier >= min_tier
                && (variant.tier == HospitalQueryVariantTier::Strong
                    || !is_generic_only_hospital_variant(&variant.value))
        })
        .map(|variant| variant.value.clone())
        .collect()
}

pub fn request_location_match_level(
    province: Option<&str>,
    city: Option<&str>,
    district: Option<&str>,
    payload: &Value,
) -> HospitalLocationMatchLevel {
    let province_match = input_payload_field_matches(province, payload, &["pv", "province"]);
    let city_match = input_payload_field_matches(city, payload, &["ct", "city"]);
    let district_match = input_payload_field_matches(district, payload, &["dt", "district"]);

    if matches!(province_match, Some(false))
        || matches!(city_match, Some(false))
        || matches!(district_match, Some(false))
    {
        return HospitalLocationMatchLevel::Unknown;
    }
    if matches!(district_match, Some(true)) {
        return HospitalLocationMatchLevel::ExactDistrict;
    }
    if matches!(city_match, Some(true)) {
        return HospitalLocationMatchLevel::ExactCity;
    }
    if matches!(province_match, Some(true)) {
        return HospitalLocationMatchLevel::ProvinceOnly;
    }
    HospitalLocationMatchLevel::Unknown
}

fn push_unique_variant(candidates: &mut Vec<HospitalQueryVariant>, value: String, tier: HospitalQueryVariantTier) {
    let value = value.trim();
    if value.is_empty() {
        return;
    }
    if let Some(existing) = candidates.iter_mut().find(|candidate| candidate.value == value) {
        if tier > existing.tier {
            existing.tier = tier;
        }
        return;
    }
    candidates.push(HospitalQueryVariant {
        value: value.to_string(),
        tier,
    });
}

fn push_expanded_variant(candidates: &mut Vec<HospitalQueryVariant>, value: String) {
    let tier = if is_generic_only_hospital_variant(&value) {
        HospitalQueryVariantTier::Weak
    } else {
        HospitalQueryVariantTier::Medium
    };
    push_unique_variant(candidates, value, tier);
}

fn is_generic_only_hospital_variant(name: &str) -> bool {
    contains_hospital_tail(name)
        && normalized_tokens(name).into_iter().all(|token| {
            token.ends_with("医院") || HOSPITAL_TAIL_KEYWORDS.iter().any(|keyword| token.contains(keyword))
        })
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
            let absolute = start + pos + keyword.len();
            end_positions.push(absolute);
            start += pos + keyword.len();
        }
    }
    end_positions.sort_unstable();
    end_positions.dedup();

    for end in end_positions {
        if end >= name.len() {
            continue;
        }
        let left = name[..end].trim().to_string();
        let right = name[end..].trim().to_string();
        if !left.is_empty() && !right.is_empty() && contains_hospital_tail(&left) && contains_hospital_tail(&right) {
            return Some((left, right));
        }
    }
    None
}

fn strip_branch_suffix(name: &str) -> Option<String> {
    for suffix in BRANCH_SUFFIXES {
        if let Some(stripped) = name.strip_suffix(suffix) {
            let stripped = stripped.trim();
            if !stripped.is_empty() && contains_hospital_tail(stripped) {
                return Some(stripped.to_string());
            }
        }
    }
    None
}

fn input_payload_field_matches(input: Option<&str>, payload: &Value, keys: &[&str]) -> Option<bool> {
    let input = input.map(str::trim).filter(|value| !value.is_empty())?;
    let payload_value = payload_text_any(payload, keys)?;
    Some(normalize_hospital_text(input) == normalize_hospital_text(&payload_value))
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

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::{
        effective_hospital_query_variants, hospital_query_variants_with_tier, request_location_match_level,
        HospitalLocationMatchLevel, HospitalQueryVariantTier,
    };

    #[test]
    fn test_hospital_query_variants_strip_branch_suffix() {
        let variants = hospital_query_variants_with_tier("北京大学第三医院北院");
        let values: Vec<_> = variants.into_iter().map(|item| item.value).collect();
        assert!(values.iter().any(|value| value == "北京大学第三医院北院"));
    }

    #[test]
    fn test_effective_hospital_query_variants_drop_generic_only_tail_variants() {
        let variants = hospital_query_variants_with_tier("某某门诊");
        let values = effective_hospital_query_variants(&variants, HospitalQueryVariantTier::Weak);
        assert!(values.iter().any(|value| value == "某某门诊"));
    }

    #[test]
    fn test_request_location_match_level() {
        let payload = json!({"pv":"北京市","ct":"北京市","dt":"海淀区"});
        assert_eq!(
            request_location_match_level(Some("北京市"), Some("北京市"), Some("海淀区"), &payload),
            HospitalLocationMatchLevel::ExactDistrict
        );
    }
}
