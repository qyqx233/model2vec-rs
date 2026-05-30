use std::collections::HashSet;

use crate::search::domain::SearchDomain;

const HOSPITAL_PREFIX_RULES: [(&str, &[&str], bool); 5] = [
    ("北京大学", &["北大"], false),
    ("复旦大学", &["复旦"], true),
    ("上海交通大学医学院", &["上交医", "上交大医学院"], true),
    ("上海交通大学", &["上交大"], true),
    ("中南大学", &["中南大"], false),
];

#[derive(Debug, Clone)]
pub struct NormalizedDocument {
    pub canonical_name_raw: String,
    pub aliases: Vec<String>,
    pub search_texts: Vec<String>,
}

pub fn normalize_query(domain: SearchDomain, input: &str) -> String {
    query_variants(domain, input).into_iter().next().unwrap_or_default()
}

pub fn query_variants(domain: SearchDomain, input: &str) -> Vec<String> {
    match domain {
        SearchDomain::Hospital | SearchDomain::InsurerHospital => hospital_query_variants(input),
        SearchDomain::Drug => single_value_variants(normalize_drug_name(input)),
        SearchDomain::Consumable => single_value_variants(normalize_consumable_name(input)),
    }
}

pub fn normalize_document(domain: SearchDomain, canonical_name: &str, aliases: &[String]) -> NormalizedDocument {
    let canonical_name_raw = normalize_for_domain(domain, canonical_name);
    let normalized_aliases = document_alias_variants(domain, canonical_name, aliases);

    let mut seen = HashSet::new();
    let mut search_texts = Vec::new();
    for value in std::iter::once(canonical_name)
        .chain(std::iter::once(canonical_name_raw.as_str()))
        .chain(aliases.iter().map(String::as_str))
        .chain(normalized_aliases.iter().map(String::as_str))
    {
        let trimmed = value.trim();
        if trimmed.is_empty() {
            continue;
        }
        if seen.insert(trimmed.to_string()) {
            search_texts.push(trimmed.to_string());
        }
    }

    NormalizedDocument {
        canonical_name_raw,
        aliases: normalized_aliases,
        search_texts,
    }
}

fn normalize_for_domain(domain: SearchDomain, input: &str) -> String {
    match domain {
        SearchDomain::Hospital | SearchDomain::InsurerHospital => normalize_hospital_name(input),
        SearchDomain::Drug => normalize_drug_name(input),
        SearchDomain::Consumable => normalize_consumable_name(input),
    }
}

fn normalize_hospital_name(input: &str) -> String {
    compact_hospital_text(&normalize_basic(input))
}

fn normalize_drug_name(input: &str) -> String {
    normalize_basic(input)
}

fn normalize_consumable_name(input: &str) -> String {
    normalize_basic(input)
}

fn normalize_basic(input: &str) -> String {
    let mut normalized = String::with_capacity(input.len());
    for ch in input.trim().chars() {
        let ch = match ch {
            '（' => '(',
            '）' => ')',
            '，' | '、' => ',',
            '：' => ':',
            '；' => ';',
            '\u{3000}' => ' ',
            '\u{FF01}'..='\u{FF5E}' => char::from_u32((ch as u32) - 0xFEE0).unwrap_or(ch),
            '【' => '[',
            '】' => ']',
            '“' | '”' => '"',
            '‘' | '’' => '\'',
            '·' => ' ',
            _ => ch,
        };

        let ch = if matches!(ch, ',' | ';' | '/' | '\\') { ' ' } else { ch };
        normalized.extend(ch.to_lowercase());
    }

    normalized
        .split_whitespace()
        .filter(|part| !part.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
}

fn single_value_variants(value: String) -> Vec<String> {
    if value.is_empty() {
        Vec::new()
    } else {
        vec![value]
    }
}

fn document_alias_variants(domain: SearchDomain, canonical_name: &str, aliases: &[String]) -> Vec<String> {
    match domain {
        SearchDomain::Hospital | SearchDomain::InsurerHospital => hospital_document_aliases(canonical_name, aliases),
        SearchDomain::Drug => aliases
            .iter()
            .map(|alias| normalize_drug_name(alias))
            .filter(|alias| !alias.is_empty())
            .collect(),
        SearchDomain::Consumable => aliases
            .iter()
            .map(|alias| normalize_consumable_name(alias))
            .filter(|alias| !alias.is_empty())
            .collect(),
    }
}

fn hospital_query_variants(input: &str) -> Vec<String> {
    let normalized = normalize_hospital_name(input);
    let mut variants = Vec::new();
    push_unique(&mut variants, normalized.clone());

    if normalized.is_empty() {
        return variants;
    }

    for expanded in exact_hospital_query_expansions(&normalized) {
        push_unique(&mut variants, expanded.to_string());
    }

    for (full, shorts, allow_affiliated_shortcut) in HOSPITAL_PREFIX_RULES {
        for short in shorts {
            if let Some(rest) = normalized.strip_prefix(short) {
                push_unique(&mut variants, format!("{full}{rest}"));
                if allow_affiliated_shortcut && !rest.is_empty() && !rest.starts_with("附属") {
                    push_unique(&mut variants, format!("{full}附属{rest}"));
                }
            }

            let short_affiliated = format!("{short}附属");
            if let Some(rest) = normalized.strip_prefix(&short_affiliated) {
                push_unique(&mut variants, format!("{full}附属{rest}"));
            }
        }
    }

    variants
}

fn hospital_document_aliases(canonical_name: &str, aliases: &[String]) -> Vec<String> {
    let normalized_canonical = normalize_hospital_name(canonical_name);
    let mut variants = Vec::new();

    for alias in aliases {
        push_unique(&mut variants, normalize_hospital_name(alias));
    }

    for generated in generated_hospital_aliases(&normalized_canonical) {
        push_unique(&mut variants, generated);
    }

    variants
}

fn generated_hospital_aliases(canonical_name: &str) -> Vec<String> {
    let mut variants = Vec::new();

    for alias in exact_hospital_document_aliases(canonical_name) {
        push_unique(&mut variants, alias.to_string());
    }

    for (full, shorts, allow_affiliated_shortcut) in HOSPITAL_PREFIX_RULES {
        if let Some(rest) = canonical_name.strip_prefix(full) {
            for short in shorts {
                push_unique(&mut variants, format!("{short}{rest}"));

                if let Some(affiliated_rest) = rest.strip_prefix("附属") {
                    push_unique(&mut variants, format!("{short}附属{affiliated_rest}"));
                    push_unique(&mut variants, format!("{short}{affiliated_rest}"));
                }

                if allow_affiliated_shortcut && !rest.is_empty() && !rest.starts_with("附属") {
                    push_unique(&mut variants, format!("{short}附属{rest}"));
                }
            }
        }
    }

    if let Some(ordinal_aliases) = beida_ordinal_aliases(canonical_name) {
        for alias in ordinal_aliases {
            push_unique(&mut variants, alias);
        }
    }

    if let Some(xiangya_alias) = xiangya_alias(canonical_name) {
        push_unique(&mut variants, xiangya_alias);
    }

    variants
}

fn exact_hospital_document_aliases(canonical_name: &str) -> &'static [&'static str] {
    match canonical_name {
        "北京大学第一医院" => &["北大医院", "北医一院"],
        "北京大学第六医院" => &["北大六院", "北医六院"],
        "北京协和医院" => &["协和医院", "北京协和"],
        "中国医学科学院北京协和医院" => &["北京协和医院", "协和医院", "北京协和"],
        "中国人民解放军总医院" => &["301医院", "解放军总医院"],
        _ => &[],
    }
}

fn exact_hospital_query_expansions(normalized: &str) -> &'static [&'static str] {
    match normalized {
        "北医一院" | "北大医院" => &["北京大学第一医院"],
        "北医三院" | "北大三院" => &["北京大学第三医院"],
        "北医六院" | "北大六院" => &["北京大学第六医院"],
        "湘雅医院" => &["中南大学湘雅医院"],
        "湘雅二院" => &["中南大学湘雅二医院"],
        "湘雅三院" => &["中南大学湘雅三医院"],
        "301医院" | "解放军总医院" => &["中国人民解放军总医院"],
        "复旦附属中山医院" | "复旦中山医院" => &["复旦大学附属中山医院"],
        _ => &[],
    }
}

fn beida_ordinal_aliases(canonical_name: &str) -> Option<[String; 2]> {
    let rest = canonical_name.strip_prefix("北京大学第")?;
    let ordinal = rest.strip_suffix("医院")?;
    Some([format!("北大{ordinal}院"), format!("北医{ordinal}院")])
}

fn xiangya_alias(canonical_name: &str) -> Option<String> {
    if canonical_name == "中南大学湘雅医院" {
        return Some("湘雅医院".to_string());
    }

    let rest = canonical_name.strip_prefix("中南大学湘雅")?;
    let ordinal = rest.strip_suffix("医院")?;
    if ordinal.is_empty() {
        None
    } else {
        Some(format!("湘雅{ordinal}院"))
    }
}

fn compact_hospital_text(input: &str) -> String {
    input.chars().filter(|ch| is_hospital_text_char(*ch)).collect()
}

fn is_hospital_text_char(ch: char) -> bool {
    ch.is_ascii_alphanumeric() || matches!(ch as u32, 0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xF900..=0xFAFF)
}

fn push_unique(values: &mut Vec<String>, value: impl Into<String>) {
    let value = value.into();
    if value.is_empty() || values.iter().any(|existing| existing == &value) {
        return;
    }
    values.push(value);
}

#[cfg(test)]
mod tests {
    use super::{hospital_document_aliases, hospital_query_variants};

    #[test]
    fn test_hospital_query_variants_expand_known_abbreviations() {
        let variants = hospital_query_variants("北医三院");
        assert!(variants.iter().any(|value| value == "北京大学第三医院"));

        let variants = hospital_query_variants("复旦附属中山医院");
        assert!(variants.iter().any(|value| value == "复旦大学附属中山医院"));
    }

    #[test]
    fn test_hospital_document_aliases_generate_common_shortcuts() {
        let aliases = hospital_document_aliases("北京大学第三医院", &[]);
        assert!(aliases.iter().any(|value| value == "北医三院"));
        assert!(aliases.iter().any(|value| value == "北大三院"));

        let aliases = hospital_document_aliases("复旦大学附属中山医院", &[]);
        assert!(aliases.iter().any(|value| value == "复旦附属中山医院"));
        assert!(aliases.iter().any(|value| value == "复旦中山医院"));
    }
}
