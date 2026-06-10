use std::collections::HashSet;

use jieba_rs::Jieba;
use medical_search_logic::hospital_normalize::shared_hospital_jieba;

pub fn hospital_jieba() -> &'static Jieba {
    shared_hospital_jieba()
}

pub fn normalize_storage_text(value: &str) -> String {
    let mut normalized = String::with_capacity(value.len());
    for ch in value.trim().chars() {
        match ch {
            '\u{3000}' | '\u{00a0}' | ' ' | '\t' | '\n' | '\r' => {}
            '（' => normalized.push('('),
            '）' => normalized.push(')'),
            '【' => normalized.push('['),
            '】' => normalized.push(']'),
            '\u{FF01}'..='\u{FF5E}' => {
                if let Some(ascii) = char::from_u32((ch as u32) - 0xFEE0) {
                    normalized.extend(ascii.to_lowercase());
                }
            }
            _ => normalized.extend(ch.to_lowercase()),
        }
    }
    normalized
}

pub fn compact_text(value: &str) -> String {
    let mut normalized = String::with_capacity(value.len());
    for ch in value.trim().chars() {
        match ch {
            '\u{3000}' | '\u{00a0}' | ' ' | '\t' | '\n' | '\r' => {}
            '（' | '）' | '【' | '】' => {}
            '，' | '、' => normalized.push(','),
            '·' | '/' | '\\' | '[' | ']' | '(' | ')' | ',' | '-' | '_' => {}
            _ => normalized.extend(ch.to_lowercase()),
        }
    }
    normalized
}

pub fn normalized_jieba(value: &str, jieba: &Jieba) -> Vec<String> {
    jieba
        .cut(value, false)
        .into_iter()
        .map(compact_text)
        .filter(|token| !token.is_empty())
        .collect()
}

pub fn index_terms(value: &str, jieba: &Jieba) -> Vec<String> {
    index_terms_with_pretokenized(value, &[], jieba)
}

pub fn index_terms_with_pretokenized(value: &str, pretokenized: &[String], jieba: &Jieba) -> Vec<String> {
    let compact = compact_text(value);
    let mut out = Vec::new();
    let mut seen = HashSet::new();

    push_unique(&mut out, &mut seen, compact.clone());

    let base_tokens = if pretokenized.is_empty() {
        normalized_jieba(value, jieba)
    } else {
        pretokenized
            .iter()
            .map(|token| compact_text(token))
            .filter(|token| !token.is_empty())
            .collect()
    };

    for token in base_tokens {
        push_unique(&mut out, &mut seen, token);
    }

    for prefix in prefixes(&compact) {
        push_unique(&mut out, &mut seen, prefix);
    }

    // Only short names benefit enough from character grams to justify the
    // storage cost; long hospital names rely on whole-name, jieba, and prefix
    // terms instead.
    if compact.chars().count() <= 8 {
        for gram in grams(&compact, 2, 2) {
            push_unique(&mut out, &mut seen, gram);
        }
    }

    out
}

pub fn search_terms(canonical_name: &str, aliases: &[String], jieba: &Jieba) -> Vec<String> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();

    for token in index_terms(canonical_name, jieba) {
        push_unique(&mut out, &mut seen, token);
    }
    for alias in aliases {
        for token in index_terms(alias, jieba) {
            push_unique(&mut out, &mut seen, token);
        }
    }

    out
}

pub fn query_terms(value: &str, jieba: &Jieba) -> Vec<String> {
    index_terms(value, jieba)
}

pub fn build_match_query(tokens: &[String]) -> String {
    tokens
        .iter()
        .map(|token| format!("\"{}\"", escape_match_token(token)))
        .collect::<Vec<_>>()
        .join(" OR ")
}

fn escape_match_token(token: &str) -> String {
    token.replace('"', "\"\"")
}

fn prefixes(compact: &str) -> Vec<String> {
    let chars: Vec<char> = compact.chars().collect();
    let mut out = Vec::new();
    if chars.len() < 4 {
        return out;
    }
    for len in [4_usize, 6] {
        if chars.len() >= len {
            out.push(chars[..len].iter().collect());
        }
    }
    out
}

fn grams(compact: &str, min_width: usize, max_width: usize) -> Vec<String> {
    let chars: Vec<char> = compact.chars().collect();
    let mut out = Vec::new();
    for width in min_width..=max_width {
        if chars.len() < width {
            continue;
        }
        for start in 0..=chars.len() - width {
            out.push(chars[start..start + width].iter().collect());
        }
    }
    out
}

fn push_unique(out: &mut Vec<String>, seen: &mut HashSet<String>, value: String) {
    if !value.is_empty() && seen.insert(value.clone()) {
        out.push(value);
    }
}

#[cfg(test)]
mod tests {
    use super::{
        build_match_query, compact_text, hospital_jieba, index_terms, index_terms_with_pretokenized,
        normalize_storage_text, normalized_jieba,
    };

    #[test]
    fn test_normalize_storage_text_preserves_parentheses() {
        assert_eq!(
            normalize_storage_text(" 北京大学第三医院（北医三院） "),
            "北京大学第三医院(北医三院)"
        );
        assert_eq!(normalize_storage_text("北京协和医院【西院】"), "北京协和医院[西院]");
    }

    #[test]
    fn test_compact_text_normalizes_hospital_name() {
        assert_eq!(
            compact_text(" 北京市昌平区延寿社区卫生服务中心 "),
            "北京市昌平区延寿社区卫生服务中心"
        );
        assert_eq!(compact_text("北京大学第三医院（北医三院）"), "北京大学第三医院北医三院");
    }

    #[test]
    fn test_index_terms_include_jieba_tokens_and_grams() {
        let jieba = hospital_jieba();
        let terms = index_terms("北京大学第三医院", &jieba);
        assert!(terms.iter().any(|token| token == "北京大学第三医院"));
        assert!(terms.iter().any(|token| token == "北京大学"));
        assert!(terms.iter().any(|token| token == "第三"));
        assert!(terms.iter().any(|token| token == "北京"));
    }

    #[test]
    fn test_build_match_query_quotes_terms() {
        let query = build_match_query(&["北京大学".to_string(), "第三医院".to_string()]);
        assert_eq!(query, "\"北京大学\" OR \"第三医院\"");
    }

    #[test]
    fn test_normalized_jieba_uses_custom_dictionary() {
        let jieba = hospital_jieba();
        let tokens = normalized_jieba("北京市昌平区延寿社区卫生服务中心", &jieba);
        assert!(tokens.iter().any(|token| token.contains("延寿")));
        assert!(tokens.iter().any(|token| token.contains("卫生服务中心")));
    }

    #[test]
    fn test_compacted_index_terms_for_long_hospital_name() {
        let jieba = hospital_jieba();
        let terms = index_terms("上海伊莱美医疗美容医院有限公司", &jieba);

        assert_eq!(
            terms,
            vec![
                "上海伊莱美医疗美容医院有限公司",
                "上海",
                "伊莱",
                "美",
                "医疗",
                "美容",
                "医院",
                "有限公司",
                "上海伊莱",
                "上海伊莱美医",
            ]
        );
    }

    #[test]
    fn test_index_terms_with_pretokenized_uses_given_tokens() {
        let jieba = hospital_jieba();
        let terms = index_terms_with_pretokenized(
            "上海中治职工医院",
            &[
                "上海".to_string(),
                "中治".to_string(),
                "职工".to_string(),
                "医院".to_string(),
            ],
            &jieba,
        );
        assert!(terms.iter().any(|token| token == "上海中治职工医院"));
        assert!(terms.iter().any(|token| token == "中治"));
        assert!(terms.iter().any(|token| token == "职工"));
        assert!(terms.iter().any(|token| token == "上海中治"));
    }

    #[test]
    fn test_short_name_still_keeps_two_grams() {
        let jieba = hospital_jieba();
        let terms = index_terms("北医三院", &jieba);
        assert!(terms.iter().any(|token| token == "北医"));
        assert!(terms.iter().any(|token| token == "医三"));
        assert!(terms.iter().any(|token| token == "三院"));
    }
}
