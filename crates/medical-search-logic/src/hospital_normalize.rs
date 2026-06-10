use std::{
    borrow::Cow,
    collections::{HashMap, HashSet},
    sync::{Mutex, OnceLock},
};

use jieba_rs::Jieba;
use serde_json::Value;

const ADMIN_DIVISION_JSON: &str = include_str!("../../../assets/data/administrative_division.json");
const HOSPITAL_JIEBA_DICT: &str = include_str!("../../../assets/data/hospital_jieba_dict.txt");
const COMPANY_SUFFIXES: [&str; 5] = ["有限责任公司", "股份有限公司", "有限公司", "有限合伙", "普通合伙"];
const HOSPITAL_TAIL_KEYWORDS: [&str; 9] = [
    "社区卫生服务中心",
    "社区卫生服务站",
    "医学中心",
    "诊所",
    "门诊部",
    "卫生院",
    "保健院",
    "防治所",
    "医院",
];
const BRANCH_SUFFIXES: [&str; 14] = [
    "总院区",
    "分院",
    "分部",
    "院区",
    "分中心",
    "门诊部",
    "门诊",
    "肺科门诊",
    "执业点",
    "互联网医院",
    "北院",
    "南院",
    "东院",
    "西院",
];
const PRIMARY_CARE_SUFFIXES: [&str; 4] = ["地段医院", "社区卫生服务中心", "社区卫生服务站", "卫生院"];
const DEVELOPMENT_ZONE_TOKENS: [&str; 1] = ["经济开发区"];
const MUNICIPALITIES: [(&str, &str); 4] = [
    ("北京市", "北京"),
    ("上海市", "上海"),
    ("天津市", "天津"),
    ("重庆市", "重庆"),
];
const ADMIN_VARIANT_SUFFIXES: [&str; 18] = [
    "特别行政区",
    "自治州",
    "自治县",
    "自治区",
    "地区",
    "新区",
    "林区",
    "矿区",
    "街道",
    "苏木",
    "盟",
    "旗",
    "省",
    "市",
    "区",
    "县",
    "乡",
    "镇",
];
const SAFE_EXTRA_TOKENS: [&str; 10] = [
    "有限公司",
    "有限责任公司",
    "股份有限公司",
    "分院",
    "分中心",
    "门诊",
    "门诊部",
    "执业点",
    "互联网医院",
    "北院",
];
const SAFE_EXTRA_TOKENS_2: [&str; 8] = ["南院", "东院", "西院", "北", "南", "东", "西", "院"];
const GENERIC_CORE_TOKENS: [&str; 15] = [
    "医院",
    "中心",
    "卫生院",
    "诊所",
    "门诊",
    "门诊部",
    "传染病",
    "精神卫生",
    "妇幼保健",
    "妇幼",
    "康复",
    "中医医院",
    "中医院",
    "中西医结合医院",
    "人民",
];
const GENERIC_CORE_TOKENS_2: [&str; 1] = ["人民医院"];
const GENERIC_WHOLE_NAMES: [&str; 20] = [
    "医院",
    "中医院",
    "中医医院",
    "中西结合医院",
    "中西医结合医院",
    "人民医院",
    "妇幼保健院",
    "妇幼保健所",
    "妇幼保健站",
    "妇幼保健计划生育服务中心",
    "妇女儿童保健中心",
    "社区卫生服务中心",
    "社区卫生服务站",
    "中心卫生院",
    "卫生院",
    "蒙医院",
    "蒙医医院",
    "蒙医综合医院",
    "中蒙医院",
    "中蒙医医院",
];
const GENERIC_WHOLE_NAMES_2: [&str; 3] = ["中蒙医综合医院", "中医蒙医院", "中医蒙医医院"];
const GENERIC_WHOLE_NAMES_3: [&str; 1] = ["中医蒙医综合医院"];
const PAREN_ALIAS_REJECT_TERMS: [&str; 18] = [
    "三级",
    "三甲",
    "三级甲等",
    "二甲",
    "医保定点",
    "营业中",
    "暂停",
    "新院区",
    "老院区",
    "总院区",
    "北院区",
    "南院区",
    "东院区",
    "西院区",
    "住院部",
    "门诊时间",
    "体检中心",
    "院内",
];
const PAREN_ALIAS_STRUCTURE_TERMS: [&str; 5] = ["附属", "临床医学院", "医学院", "医学中心", "中医院"];

static ADMIN_DATA: OnceLock<Value> = OnceLock::new();
static ADMIN_DIVISION_NAMES: OnceLock<Vec<String>> = OnceLock::new();
static MUNICIPALITY_DISTRICTS: OnceLock<HashMap<String, HashSet<String>>> = OnceLock::new();
static MUNICIPALITY_NORMALIZED: OnceLock<HashMap<String, String>> = OnceLock::new();
static NORMALIZED_SAFE_EXTRA_TOKENS: OnceLock<HashSet<String>> = OnceLock::new();
static NORMALIZED_GENERIC_CORE_TOKENS: OnceLock<HashSet<String>> = OnceLock::new();
static NORMALIZED_GENERIC_WHOLE_NAMES: OnceLock<HashSet<String>> = OnceLock::new();
static JIEBA: OnceLock<Jieba> = OnceLock::new();
static TOKEN_CACHE: OnceLock<Mutex<HashMap<String, Vec<String>>>> = OnceLock::new();

pub fn normalize_text(value: &str) -> String {
    let mut normalized = String::with_capacity(value.len());
    for ch in value.trim().chars() {
        match ch {
            '\u{3000}' | '\u{00a0}' | ' ' | '\t' | '\n' | '\r' => continue,
            '（' => normalized.push('('),
            '）' => normalized.push(')'),
            '【' => normalized.push('['),
            '】' => normalized.push(']'),
            '，' | '、' => normalized.push(','),
            '·' | '/' | '\\' | '[' | ']' | '(' | ')' | ',' => {}
            _ => normalized.extend(ch.to_lowercase()),
        }
    }
    normalized
}

pub fn name_variants(name: &str) -> HashSet<String> {
    let seed = name.trim();
    let mut queue = Vec::new();
    let mut seen = HashSet::new();
    let mut out = HashSet::new();
    push(&mut queue, &mut seen, seed);

    while let Some(current) = queue.pop() {
        let current = current.trim();
        if current.is_empty() {
            continue;
        }
        out.insert(current.to_string());

        let (outer, inners) = parenthesized_parts(current);
        if !outer.is_empty() && outer != current {
            push(&mut queue, &mut seen, &outer);
        }
        for inner in inners {
            for chunk in split_chunks(&inner) {
                if looks_like_complete_alias(&chunk, current) {
                    push(&mut queue, &mut seen, &chunk);
                }
            }
        }

        for suffix in COMPANY_SUFFIXES {
            if let Some(stripped) = current.strip_suffix(suffix) {
                push(&mut queue, &mut seen, stripped);
            }
        }

        push_equivalent_name_variants(&mut queue, &mut seen, current);

        for token in DEVELOPMENT_ZONE_TOKENS {
            if current.contains(token) {
                push(&mut queue, &mut seen, &current.replace(token, ""));
            }
        }

        for (city_full, city_short) in MUNICIPALITIES {
            if let Some(rest) = current.strip_prefix(city_full) {
                push(&mut queue, &mut seen, rest);
                push(&mut queue, &mut seen, &format!("{city_short}{rest}"));
                if !rest.is_empty() && contains_hospital_tail(rest) {
                    push(&mut queue, &mut seen, rest);
                }
            } else if current.starts_with(city_short) && !current.starts_with(city_full) {
                push(
                    &mut queue,
                    &mut seen,
                    &format!("{city_full}{}", &current[city_short.len()..]),
                );
            }
        }

        for admin_full in admin_division_names() {
            if !current.starts_with(admin_full) {
                continue;
            }
            let rest = current[admin_full.len()..].trim();
            let admin_short = short_admin_name(admin_full);
            if !rest.is_empty() && admin_short.as_str() != admin_full.as_str() && has_distinctive_core(rest) {
                push(&mut queue, &mut seen, &format!("{admin_short}{rest}"));
            }
            break;
        }

        if let Some(admin_stripped) = strip_leading_admin_prefix(current) {
            if has_distinctive_core(&admin_stripped) {
                push(&mut queue, &mut seen, &admin_stripped);
            }
        }

        for (municipality, districts) in municipality_districts() {
            for district in districts {
                if current.starts_with(district) {
                    push(&mut queue, &mut seen, &format!("{municipality}{current}"));
                    if let Some(short) = municipality_short(municipality) {
                        push(&mut queue, &mut seen, &format!("{short}{current}"));
                    }
                }
            }
        }

        if let Some(idx) = current.find("附属") {
            push(&mut queue, &mut seen, &current[idx..]);
        }

        if let Some(stem) = current.strip_suffix("人民医院") {
            push(&mut queue, &mut seen, &format!("{stem}医院"));
        }

        push_replace(&mut queue, &mut seen, current, "大学医院", "医院");
        push_replace(&mut queue, &mut seen, current, "学院医院", "医院");

        for replacement in PRIMARY_CARE_SUFFIXES {
            if let Some(variant) = replace_primary_care_suffix(current, replacement) {
                push(&mut queue, &mut seen, &variant);
            }
        }

        for suffix in PRIMARY_CARE_SUFFIXES {
            if let Some(pos) = current.find(suffix) {
                if pos > 0 {
                    push(&mut queue, &mut seen, &current[..pos + suffix.len()]);
                }
            }
        }

        if let Some(stripped) = strip_branch_suffix(current) {
            push(&mut queue, &mut seen, &stripped);
        }

        if let Some((left, right)) = split_compound_hospital_name(current) {
            push(&mut queue, &mut seen, &left);
            push(&mut queue, &mut seen, &right);
        }
    }

    out.into_iter()
        .filter_map(|value| {
            let normalized = normalize_text(&value);
            (!normalized.is_empty()).then_some(normalized)
        })
        .collect()
}

pub fn equivalent_name_variants(name: &str) -> Vec<String> {
    let seed = name.trim();
    let mut queue = Vec::new();
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    push(&mut queue, &mut seen, seed);

    while let Some(current) = queue.pop() {
        let current = current.trim();
        if current.is_empty() {
            continue;
        }
        if !out.iter().any(|existing| existing == current) {
            out.push(current.to_string());
        }
        push_equivalent_name_variants(&mut queue, &mut seen, current);
    }

    out
}

pub fn normalized_tokens(name: &str) -> Vec<String> {
    let key: String = name.to_string();
    if let Some(tokens) = token_cache()
        .lock()
        .expect("token cache lock poisoned")
        .get(&key)
        .cloned()
    {
        return tokens;
    }

    let mut derived_names = Vec::new();
    push_token_source(&mut derived_names, name);
    if let Some(stripped) = strip_branch_suffix(name) {
        push_token_source(&mut derived_names, &stripped);
    }
    if let Some(stripped) = strip_company_suffix(name) {
        push_token_source(&mut derived_names, &stripped);
        if let Some(admin_stripped) = strip_leading_admin_prefix(&stripped) {
            push_token_source(&mut derived_names, &admin_stripped);
        }
    }
    if let Some(admin_stripped) = strip_leading_admin_prefix(name) {
        push_token_source(&mut derived_names, &admin_stripped);
    }

    let mut tokens = Vec::new();
    let mut seen = HashSet::new();
    for derived in derived_names {
        for token in raw_normalized_tokens(&derived) {
            if seen.insert(token.clone()) {
                tokens.push(token);
            }
        }
    }

    token_cache()
        .lock()
        .expect("token cache lock poisoned")
        .insert(key, tokens.clone());
    tokens
}

pub fn token_superset_match(source_name: &str, candidate_name: &str) -> bool {
    if !has_distinctive_core(source_name) || !has_distinctive_core(candidate_name) {
        return false;
    }
    if distinctive_tokens(source_name).is_disjoint(&distinctive_tokens(candidate_name)) {
        return false;
    }

    let source_tokens: HashSet<String> = normalized_tokens(source_name).into_iter().collect();
    let candidate_tokens: HashSet<String> = normalized_tokens(candidate_name).into_iter().collect();
    if source_tokens.is_empty() || candidate_tokens.is_empty() {
        return false;
    }

    if source_tokens.is_subset(&candidate_tokens) {
        let extras: HashSet<String> = candidate_tokens.difference(&source_tokens).cloned().collect();
        return extras
            .iter()
            .all(|token| normalized_safe_extra_tokens().contains(token));
    }
    if candidate_tokens.is_subset(&source_tokens) {
        let extras: HashSet<String> = source_tokens.difference(&candidate_tokens).cloned().collect();
        return extras
            .iter()
            .all(|token| normalized_safe_extra_tokens().contains(token));
    }
    false
}

pub fn company_augmented_match(source_name: &str, candidate_name: &str) -> bool {
    if !COMPANY_SUFFIXES.iter().any(|suffix| candidate_name.ends_with(suffix)) {
        return false;
    }
    if !has_distinctive_core(source_name) || !has_distinctive_core(candidate_name) {
        return false;
    }
    if distinctive_tokens(source_name).is_disjoint(&distinctive_tokens(candidate_name)) {
        return false;
    }

    let source_tokens: HashSet<String> = normalized_tokens(source_name).into_iter().collect();
    let candidate_tokens: HashSet<String> = normalized_tokens(candidate_name).into_iter().collect();
    if source_tokens.is_empty() || candidate_tokens.is_empty() || !source_tokens.is_subset(&candidate_tokens) {
        return false;
    }

    let extras = candidate_tokens.difference(&source_tokens);
    let non_generic = extras
        .filter(|token| !normalized_safe_extra_tokens().contains(*token))
        .count();
    non_generic == 1
}

pub fn match_score(source_name: &str, candidate_name: &str) -> i32 {
    let source_variants = name_variants(source_name);
    let candidate_variants = name_variants(candidate_name);
    if !source_variants.is_disjoint(&candidate_variants) {
        return 100;
    }

    for source in &source_variants {
        for candidate in &candidate_variants {
            if token_superset_match(source, candidate) {
                return 80;
            }
            if company_augmented_match(source, candidate) {
                return 75;
            }
        }
    }
    0
}

pub fn same_hospital(source_name: &str, candidate_name: &str) -> bool {
    match_score(source_name, candidate_name) > 0
}

pub fn matched_candidates<'a>(source_name: &str, candidate_names: &'a [String]) -> Vec<&'a str> {
    candidate_names
        .iter()
        .filter_map(|candidate| same_hospital(source_name, candidate).then_some(candidate.as_str()))
        .collect()
}

pub fn scored_candidates<'a>(source_name: &str, candidate_names: &'a [String]) -> Vec<(&'a str, i32)> {
    candidate_names
        .iter()
        .filter_map(|candidate| {
            let score = match_score(source_name, candidate);
            (score > 0).then_some((candidate.as_str(), score))
        })
        .collect()
}

fn push(queue: &mut Vec<String>, seen: &mut HashSet<String>, value: &str) {
    let trimmed = value.trim();
    if !trimmed.is_empty() && seen.insert(trimmed.to_string()) {
        queue.push(trimmed.to_string());
    }
}

fn push_replace(queue: &mut Vec<String>, seen: &mut HashSet<String>, current: &str, from: &str, to: &str) {
    if current.contains(from) {
        push(queue, seen, &current.replace(from, to));
    }
}

fn push_replace_many(
    queue: &mut Vec<String>,
    seen: &mut HashSet<String>,
    current: &str,
    from: &str,
    replacements: &[&str],
) {
    if current.contains(from) {
        for to in replacements {
            push(queue, seen, &current.replace(from, to));
        }
    }
}

fn push_equivalent_name_variants(queue: &mut Vec<String>, seen: &mut HashSet<String>, current: &str) {
    push_replace(queue, seen, current, "中医院", "中医医院");
    push_replace(queue, seen, current, "中医医院", "中医院");
    push_replace(queue, seen, current, "市市医院", "市医院");
    push_replace(queue, seen, current, "保键", "保健");
    push_replace(queue, seen, current, "服区", "服务");
    push_replace_many(queue, seen, current, "妇幼保健院", &["妇幼保健计划生育服务中心"]);
    push_replace_many(queue, seen, current, "妇幼保健计划生育服务中心", &["妇幼保健院"]);
    push_replace(queue, seen, current, "精神病院", "精神卫生中心");
    push_replace(queue, seen, current, "精神卫生中心", "精神病院");
    push_replace(queue, seen, current, "皮肤病性病医院", "皮肤病医院");
    push_replace(queue, seen, current, "皮肤病医院", "皮肤病性病医院");
    push_replace_many(queue, seen, current, "蒙医院", &["蒙医医院", "蒙医综合医院"]);
    push_replace_many(queue, seen, current, "蒙医医院", &["蒙医院", "蒙医综合医院"]);
    push_replace_many(queue, seen, current, "蒙医综合医院", &["蒙医院", "蒙医医院"]);
    push_replace(queue, seen, current, "中蒙医院", "中医蒙医医院");
    push_replace(queue, seen, current, "中医蒙医医院", "中蒙医院");
    push_replace(queue, seen, current, "中西结合医院", "中西医结合医院");
    push_replace(queue, seen, current, "中西医结合医院", "中西结合医院");
    push_replace(queue, seen, current, "街社区卫生服务中心", "街道社区卫生服务中心");
    push_replace(queue, seen, current, "街道社区卫生服务中心", "街社区卫生服务中心");
    push_replace(queue, seen, current, "镇中心卫生院", "镇卫生院");
    push_replace(queue, seen, current, "镇卫生院", "镇中心卫生院");
    push_replace(queue, seen, current, "乡中心卫生院", "乡卫生院");
    push_replace(queue, seen, current, "乡卫生院", "乡中心卫生院");
    push_replace(queue, seen, current, "街办事处", "街道办事处");
    push_replace(queue, seen, current, "街道办事处", "街办事处");

    if let Some(stem) = current.strip_suffix("乡医院") {
        push(queue, seen, &format!("{stem}乡卫生院"));
        push(queue, seen, &format!("{stem}乡中心卫生院"));
    }
    if let Some(stem) = current.strip_suffix("镇医院") {
        push(queue, seen, &format!("{stem}镇卫生院"));
        push(queue, seen, &format!("{stem}镇中心卫生院"));
    }
    if let Some(stem) = current.strip_suffix("急救中心站") {
        push(queue, seen, &format!("{stem}急救中心"));
    }
    if let Some(stem) = current.strip_suffix("皮肤病院") {
        push(queue, seen, &format!("{stem}皮肤病医院"));
        push(queue, seen, &format!("{stem}皮肤病防治院"));
    }

    if current.ends_with("门诊") {
        push(queue, seen, &format!("{current}部"));
    }
}

fn split_chunks(value: &str) -> Vec<String> {
    value
        .split(|ch| matches!(ch, ',' | '，' | '、' | ';' | '；'))
        .map(str::trim)
        .filter(|chunk| !chunk.is_empty())
        .map(ToString::to_string)
        .collect()
}

fn looks_like_complete_alias(inner: &str, outer: &str) -> bool {
    let normalized = normalize_text(inner);
    if normalized.is_empty() || normalized.chars().count() < 4 {
        return false;
    }

    if PAREN_ALIAS_REJECT_TERMS
        .iter()
        .any(|term| normalized.contains(&normalize_text(term)))
    {
        return false;
    }

    if !has_distinctive_core(inner) {
        return false;
    }

    let looks_like_org = contains_hospital_tail(inner)
        || PAREN_ALIAS_STRUCTURE_TERMS
            .iter()
            .any(|term| normalized.contains(&normalize_text(term)));
    if !looks_like_org {
        return false;
    }

    let inner_tokens = distinctive_tokens(inner);
    let outer_tokens = distinctive_tokens(outer);
    if inner_tokens.is_empty() || outer_tokens.is_empty() {
        return false;
    }

    !inner_tokens.is_disjoint(&outer_tokens)
}

fn parenthesized_parts(value: &str) -> (String, Vec<String>) {
    let mut stripped = String::new();
    let mut inners = Vec::new();
    let mut cursor = 0usize;
    let mut active: Option<(usize, usize)> = None;

    for (idx, ch) in value.char_indices() {
        if active.is_none() {
            if is_open_paren(ch) {
                stripped.push_str(&value[cursor..idx]);
                active = Some((idx, idx + ch.len_utf8()));
                cursor = idx + ch.len_utf8();
            }
        } else if is_close_paren(ch) {
            let (_open_idx, content_start) = active.take().expect("checked above");
            inners.push(value[content_start..idx].to_string());
            cursor = idx + ch.len_utf8();
        }
    }

    if let Some((open_idx, _content_start)) = active {
        stripped.push_str(&value[open_idx..]);
    } else {
        stripped.push_str(&value[cursor..]);
    }

    (stripped.trim().to_string(), inners)
}

fn is_open_paren(ch: char) -> bool {
    matches!(ch, '(' | '（')
}

fn is_close_paren(ch: char) -> bool {
    matches!(ch, ')' | '）')
}

fn contains_hospital_tail(name: &str) -> bool {
    HOSPITAL_TAIL_KEYWORDS.iter().any(|keyword| name.contains(keyword))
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
            start = end;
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
        let Some(stem) = name.strip_suffix(suffix) else {
            continue;
        };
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

fn strip_leading_admin_prefix(name: &str) -> Option<String> {
    let trimmed = name.trim();
    let prefix: String = trimmed.chars().take(12).collect();
    for suffix in ["市", "县", "镇"] {
        if !prefix.contains(suffix) {
            continue;
        }
        if let Some(pos) = trimmed.find(suffix) {
            if pos > 0 {
                let rest = trimmed[pos + suffix.len()..].trim();
                if !rest.is_empty() {
                    return Some(rest.to_string());
                }
            }
        }
    }
    None
}

fn replace_primary_care_suffix(name: &str, replacement: &str) -> Option<String> {
    for suffix in PRIMARY_CARE_SUFFIXES {
        if let Some(stem) = name.strip_suffix(suffix) {
            return Some(format!("{stem}{replacement}"));
        }
    }
    None
}

fn strip_company_suffix(name: &str) -> Option<String> {
    for suffix in COMPANY_SUFFIXES {
        if let Some(stem) = name.strip_suffix(suffix) {
            return Some(stem.trim().to_string());
        }
    }
    None
}

fn has_distinctive_core(name: &str) -> bool {
    if normalized_generic_whole_names().contains(&normalize_text(name)) {
        return false;
    }
    for token in normalized_tokens(name) {
        if normalized_safe_extra_tokens().contains(&token) {
            continue;
        }
        if normalized_generic_core_tokens().contains(&token) {
            continue;
        }
        if token.chars().count() >= 2 {
            return true;
        }
    }
    false
}

fn distinctive_tokens(name: &str) -> HashSet<String> {
    normalized_tokens(name)
        .into_iter()
        .filter(|token| {
            !normalized_safe_extra_tokens().contains(token) && !normalized_generic_core_tokens().contains(token)
        })
        .collect()
}

fn administrative_division_data() -> &'static Value {
    ADMIN_DATA.get_or_init(|| serde_json::from_str(ADMIN_DIVISION_JSON).expect("invalid administrative_division.json"))
}

fn collect_admin_names(node: &Value, out: &mut HashSet<String>) {
    match node {
        Value::Object(map) => {
            for (key, value) in map {
                out.insert(key.clone());
                collect_admin_names(value, out);
            }
        }
        Value::Array(items) => {
            for item in items {
                match item {
                    Value::String(value) => {
                        out.insert(value.clone());
                    }
                    _ => collect_admin_names(item, out),
                }
            }
        }
        _ => {}
    }
}

fn admin_division_names() -> &'static [String] {
    ADMIN_DIVISION_NAMES.get_or_init(|| {
        let mut names = HashSet::new();
        collect_admin_names(administrative_division_data(), &mut names);
        let mut ordered: Vec<String> = names.into_iter().collect();
        ordered.sort_by(|left, right| right.len().cmp(&left.len()).then_with(|| left.cmp(right)));
        ordered
    })
}

fn municipality_districts() -> &'static HashMap<String, HashSet<String>> {
    MUNICIPALITY_DISTRICTS.get_or_init(|| {
        let mut result = HashMap::new();
        let Some(root) = administrative_division_data().as_object() else {
            return result;
        };
        for (municipality, _) in MUNICIPALITIES {
            let Some(value) = root.get(municipality) else {
                continue;
            };
            if let Some(districts) = value.as_array() {
                let set = districts
                    .iter()
                    .filter_map(|item| item.as_str().map(ToString::to_string))
                    .collect::<HashSet<_>>();
                result.insert(municipality.to_string(), set);
            }
        }
        result
    })
}

fn municipality_short(value: &str) -> Option<&'static str> {
    MUNICIPALITIES
        .iter()
        .find_map(|(full, short)| (*full == value).then_some(*short))
}

fn raw_normalized_tokens(name: &str) -> Vec<String> {
    let municipality_tokens = municipality_normalized();
    let mut tokens = jieba()
        .cut(name, false)
        .into_iter()
        .filter_map(|raw| {
            let mut token = normalize_text(raw);
            if token.is_empty() {
                return None;
            }
            if let Some(short) = municipality_tokens.get(&token) {
                token = short.clone();
            }
            Some(token)
        })
        .collect::<Vec<_>>();

    let mut combined = Vec::new();
    let mut buffer = String::new();
    for token in &tokens {
        if token.chars().count() == 1 {
            buffer.push_str(token);
        } else {
            if buffer.chars().count() > 1 {
                combined.push(buffer.clone());
            }
            buffer.clear();
        }
    }
    if buffer.chars().count() > 1 {
        combined.push(buffer);
    }

    for token in combined {
        if !tokens.iter().any(|existing| existing == &token) {
            tokens.push(token);
        }
    }

    tokens
}

pub fn jieba_normalized_tokens(name: &str) -> Vec<String> {
    raw_normalized_tokens(name)
}

fn push_token_source(values: &mut Vec<String>, value: &str) {
    let trimmed = value.trim();
    if trimmed.is_empty() || values.iter().any(|existing| existing == trimmed) {
        return;
    }
    values.push(trimmed.to_string());
}

fn municipality_normalized() -> &'static HashMap<String, String> {
    MUNICIPALITY_NORMALIZED.get_or_init(|| {
        MUNICIPALITIES
            .iter()
            .map(|(full, short)| (normalize_text(full), normalize_text(short)))
            .collect()
    })
}

fn short_admin_name(value: &str) -> String {
    let current = value.trim();
    for suffix in ADMIN_VARIANT_SUFFIXES {
        if current.ends_with(suffix) && current.len() > suffix.len() {
            return current[..current.len() - suffix.len()].to_string();
        }
    }
    current.to_string()
}

fn normalized_safe_extra_tokens() -> &'static HashSet<String> {
    NORMALIZED_SAFE_EXTRA_TOKENS.get_or_init(|| {
        let mut tokens = SAFE_EXTRA_TOKENS
            .iter()
            .chain(SAFE_EXTRA_TOKENS_2.iter())
            .map(|value| normalize_text(value))
            .collect::<HashSet<_>>();
        for (_, short) in MUNICIPALITIES {
            tokens.insert(normalize_text(short));
        }
        tokens
    })
}

fn normalized_generic_core_tokens() -> &'static HashSet<String> {
    NORMALIZED_GENERIC_CORE_TOKENS.get_or_init(|| {
        GENERIC_CORE_TOKENS
            .iter()
            .chain(GENERIC_CORE_TOKENS_2.iter())
            .map(|value| normalize_text(value))
            .collect()
    })
}

fn normalized_generic_whole_names() -> &'static HashSet<String> {
    NORMALIZED_GENERIC_WHOLE_NAMES.get_or_init(|| {
        GENERIC_WHOLE_NAMES
            .iter()
            .chain(GENERIC_WHOLE_NAMES_2.iter())
            .chain(GENERIC_WHOLE_NAMES_3.iter())
            .map(|value| normalize_text(value))
            .collect()
    })
}

fn jieba() -> &'static Jieba {
    JIEBA.get_or_init(|| {
        let mut jieba = Jieba::new();
        for line in HOSPITAL_JIEBA_DICT.lines() {
            let word = line.trim();
            if word.is_empty() || word.starts_with('#') {
                continue;
            }
            jieba.add_word(word, None, None);
        }
        jieba
    })
}

pub fn shared_hospital_jieba() -> &'static Jieba {
    jieba()
}

pub fn jieba_baseline_cut(name: &str) -> Vec<String> {
    Jieba::new()
        .cut(name, false)
        .into_iter()
        .map(|raw| normalize_text(raw))
        .filter(|token| !token.is_empty())
        .collect()
}

pub fn hospital_jieba_dict_words() -> Vec<Cow<'static, str>> {
    HOSPITAL_JIEBA_DICT
        .lines()
        .map(str::trim)
        .filter(|word| !word.is_empty() && !word.starts_with('#'))
        .map(Cow::from)
        .collect()
}

fn token_cache() -> &'static Mutex<HashMap<String, Vec<String>>> {
    TOKEN_CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

#[cfg(test)]
mod tests {
    use super::{
        company_augmented_match, equivalent_name_variants, jieba_normalized_tokens, match_score, matched_candidates,
        name_variants, same_hospital, scored_candidates, token_superset_match,
    };

    #[test]
    fn test_name_variants_match_python_branch_case() {
        let variants = name_variants("苏州市立医院北区");
        assert!(variants.contains("苏州市立医院北区"));
        assert!(variants.contains("苏州立医院北区"));
        assert!(variants.contains("立医院北区"));
    }

    #[test]
    fn test_name_variants_match_python_parentheses_case() {
        let variants = name_variants("北京大学第三医院(北京大学第三临床医学院)");
        assert!(variants.contains("北京大学第三医院"));
        assert!(variants.contains("北京大学第三临床医学院"));
        assert!(variants.contains("北京大学第三医院北京大学第三临床医学院"));
    }

    #[test]
    fn test_name_variants_reject_parenthesized_descriptions() {
        let variants = name_variants("某医院(三级甲等)");
        assert!(variants.contains("某医院"));
        assert!(!variants.contains("三级甲等"));

        let variants = name_variants("某医院(医保定点)");
        assert!(!variants.contains("医保定点"));

        let variants = name_variants("苏州市立医院(北院区)");
        assert!(!variants.contains("北院区"));

        let variants = name_variants("某医院(住院部)");
        assert!(!variants.contains("住院部"));
    }

    #[test]
    fn test_name_variants_accept_parenthesized_aliases() {
        let variants = name_variants("复旦大学附属中山医院(中山医院)");
        assert!(variants.contains("中山医院"));
    }

    #[test]
    fn test_equivalent_name_variants_expand_integrated_medicine_aliases() {
        let variants = equivalent_name_variants("北京市大兴区中西医结合医院");
        assert!(variants.contains(&"北京市大兴区中西结合医院".to_string()));

        let reverse_variants = equivalent_name_variants("北京市大兴区中西结合医院");
        assert!(reverse_variants.contains(&"北京市大兴区中西医结合医院".to_string()));
    }

    #[test]
    fn test_equivalent_name_variants_limit_maternal_child_aliases() {
        let variants = equivalent_name_variants("广州市越秀区妇幼保健院");
        assert!(variants.contains(&"广州市越秀区妇幼保健计划生育服务中心".to_string()));
        assert!(!variants.contains(&"广州市越秀区妇幼保健所".to_string()));
        assert!(!variants.contains(&"广州市越秀区妇幼保健站".to_string()));
        assert!(!variants.contains(&"广州市越秀区妇女儿童保健中心".to_string()));

        let reverse_variants = equivalent_name_variants("广州市越秀区妇幼保健计划生育服务中心");
        assert!(reverse_variants.contains(&"广州市越秀区妇幼保健院".to_string()));
        assert!(!reverse_variants.contains(&"广州市越秀区妇幼保健所".to_string()));
        assert!(!reverse_variants.contains(&"广州市越秀区妇幼保健站".to_string()));
        assert!(!reverse_variants.contains(&"广州市越秀区妇女儿童保健中心".to_string()));
    }

    #[test]
    fn test_token_superset_match_matches_python() {
        assert!(token_superset_match("北京大学第三医院", "北京大学第三医院北院"));
    }

    #[test]
    fn test_company_augmented_match_matches_python() {
        assert!(company_augmented_match("海吉亚医院", "苏州海吉亚医院有限公司"));
        assert!(!company_augmented_match("北京大学第三医院", "北京大学第三医院有限公司"));
    }

    #[test]
    fn test_match_score_matches_python() {
        assert_eq!(
            match_score("北京大学第三医院", "北京大学第三医院(北京大学第三临床医学院)"),
            100
        );
        assert_eq!(match_score("海吉亚医院", "苏州海吉亚医院有限公司"), 75);
    }

    #[test]
    fn test_same_hospital_matches_python() {
        assert!(same_hospital("人民医院", "北京人民医院"));
    }

    #[test]
    fn test_candidate_helpers_match_python() {
        let candidates = vec![
            "北京大学第三医院(北京大学第三临床医学院)".to_string(),
            "苏州市立医院".to_string(),
        ];
        assert_eq!(
            matched_candidates("北京大学第三医院", &candidates),
            vec!["北京大学第三医院(北京大学第三临床医学院)"]
        );

        let candidates = ["苏州海吉亚医院有限公司".to_string(), "北京大学第三医院".to_string()];
        let scored = scored_candidates("海吉亚医院", &candidates);
        assert_eq!(scored, vec![("苏州海吉亚医院有限公司", 75)]);
    }

    #[test]
    fn test_jieba_builtin_hospital_dict_keeps_second_people_hospital_together() {
        let tokens = jieba_normalized_tokens("上海市第二人民医院");
        assert!(tokens.iter().any(|token| token == "第二人民医院"));
    }
}
