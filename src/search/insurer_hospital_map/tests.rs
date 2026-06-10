use std::{collections::HashSet, path::PathBuf, time::Instant};

use serde_json::json;

use super::{
    admin_light_form, classify_insurer_candidate_name_match, compare_candidates_by_grouped_token_rerank,
    compare_insurer_result_docs_for_query, distinctive_name_search_tokens, extract_explicit_ordinals,
    grouped_token_rerank_score_value, has_explicit_ordinal_conflict,
    insurer_candidate_location_conflicts_with_hospital, insurer_name_search_variants, insurer_search_query_variants,
    is_absolutely_safe_hospital_conversion, limit_insurer_bm25_queries, query_candidate_grouped_token_rerank_score,
    query_candidate_strength, query_embedded_location, query_embedded_location_match_level,
    request_location_match_level, resolve_candidate_has_explicit_ordinal_conflict,
    search_insurer_hospitals_single_query, should_keep_raw_query_result,
    should_prefer_raw_candidate_over_resolved_hospital, InsurerHospitalSearchCandidate, InsurerHospitalSearchRequest,
    InsurerHospitalSingleQuerySearchRequest, LocationMatchLevel, QueryVariantTier,
    INSURER_CANDIDATE_SOURCE_NAME_SEARCH,
};
use crate::search::{
    bm25::{SearchQuery, SearchService},
    document_import::SearchDocument,
    domain::SearchDomain,
    hospital_resolver::{normalize_hospital, HospitalNormalizeRequest},
    insurer_hospital_map::{import_from_file, InsurerHospitalMapImportRequest},
    settings::SearchSettings,
};

#[test]
fn test_admin_light_form_matches_old_and_new_admin_suffixes() {
    assert_eq!(
        admin_light_form("北京市延庆区中医医院"),
        admin_light_form("北京市延庆县中医医院")
    );
}

#[test]
fn test_insurer_search_query_variants_extract_parenthesized_alias() {
    let variants = insurer_search_query_variants("北京中医医院延庆医院（北京市延庆区中医医院）");
    assert!(variants.contains(&"北京中医医院延庆医院（北京市延庆区中医医院）".to_string()));
    assert!(variants.contains(&"北京中医医院延庆医院".to_string()));
    assert!(variants.contains(&"北京市延庆区中医医院".to_string()));
}

#[test]
fn test_insurer_name_search_variants_adds_university_hospital_fallback() {
    let variants = insurer_name_search_variants("南通大学附属医院");
    assert!(variants.contains(&"南通大学医院".to_string()));
}

#[test]
fn test_insurer_name_search_variants_expand_integrated_medicine_aliases() {
    let variants = insurer_name_search_variants("北京市大兴区中西医结合医院");
    assert!(variants.contains(&"北京市大兴区中西结合医院".to_string()));
    assert!(variants.contains(&"大兴区中西结合医院".to_string()));
}

#[test]
fn test_insurer_name_search_variants_trim_admin_suffix_and_expand_tcm_outpatient_to_hospital() {
    let variants = insurer_name_search_variants("天津市河西长青区中医门诊部");
    assert!(variants.contains(&"天津市河西长青区中医医院".to_string()));
    assert!(variants.contains(&"天津市河西长青中医门诊部".to_string()));
    assert!(variants.contains(&"天津市河西长青中医医院".to_string()));
}

#[test]
fn test_limit_insurer_bm25_queries_truncates_to_max() {
    let limited = limit_insurer_bm25_queries(
        vec![
            "q1".to_string(),
            "q2".to_string(),
            "q3".to_string(),
            "q4".to_string(),
            "q5".to_string(),
        ],
        3,
    );
    assert_eq!(limited, vec!["q1", "q2", "q3"]);
}

#[test]
fn test_request_location_match_level_prefers_district_and_flags_conflict() {
    let payload = json!({
        "pv": "广东省",
        "ct": "广州市",
        "dt": "南沙区"
    });
    assert_eq!(
        request_location_match_level(Some("广东省"), Some("广州市"), Some("南沙区"), &payload),
        LocationMatchLevel::ExactDistrict
    );
    assert_eq!(
        request_location_match_level(Some("广东省"), Some("广州市"), Some("番禺区"), &payload),
        LocationMatchLevel::Conflict
    );
    assert_eq!(
        request_location_match_level(Some("广东省"), Some("广州市"), Some(""), &payload),
        LocationMatchLevel::ExactCity
    );
}

#[test]
fn test_query_embedded_location_extracts_province_city_and_district() {
    let qifu = query_embedded_location("广东祈福医院有限公司");
    assert_eq!(qifu.province.as_deref(), Some("广东省"));
    assert_eq!(qifu.city.as_deref(), None);
    assert_eq!(qifu.district.as_deref(), None);

    let pudong = query_embedded_location("上海市浦东新区人民医院");
    assert_eq!(pudong.province.as_deref(), Some("上海市"));
    assert_eq!(pudong.city.as_deref(), Some("上海市"));
    assert_eq!(pudong.district.as_deref(), Some("浦东新区"));

    let guangzhou = query_embedded_location("广州市皮肤病医院");
    assert_eq!(guangzhou.province.as_deref(), None);
    assert_eq!(guangzhou.city.as_deref(), Some("广州"));
    assert_eq!(guangzhou.district.as_deref(), None);
}

#[test]
fn test_query_embedded_location_match_level_flags_city_conflict() {
    let payload = json!({
        "pv": "上海市",
        "ct": "上海市",
        "dt": "静安区"
    });
    assert_eq!(
        query_embedded_location_match_level("广州市皮肤病医院", &payload),
        LocationMatchLevel::Conflict
    );
}

#[test]
fn test_resolve_hospital_query_variants_filters_generic_only_tail_variants() {
    let variants = super::resolve_hospital_query_variants("广州市天河区冼村街道社区卫生服务中心");
    assert!(variants.iter().all(|variant| variant.value != "卫生服务中心"));
    assert!(variants.iter().any(|variant| variant.tier == QueryVariantTier::Strong));
}

#[test]
fn test_is_absolutely_safe_hospital_conversion_accepts_exact_parenthesized_and_known_equivalents() {
    assert!(is_absolutely_safe_hospital_conversion(
        "广东省第二中医院",
        "广东省第二中医院（广东省中医药工程技术研究院）"
    ));
    assert!(is_absolutely_safe_hospital_conversion(
        "北京中医医院延庆医院（北京市延庆区中医医院）",
        "北京市延庆区中医医院"
    ));
    assert!(is_absolutely_safe_hospital_conversion(
        "北京市大兴区中西医结合医院",
        "北京市大兴区中西结合医院"
    ));
}

#[test]
fn test_is_absolutely_safe_hospital_conversion_rejects_branch_ordinal_and_conflicting_hospitals() {
    assert!(!is_absolutely_safe_hospital_conversion(
        "广州市中医医院",
        "广州市中医医院同德门诊部"
    ));
    assert!(!is_absolutely_safe_hospital_conversion(
        "广州市第八人民医院(嘉禾院区)",
        "广州市第八人民医院"
    ));
    assert!(!is_absolutely_safe_hospital_conversion(
        "长春中医药大学附属医院",
        "长春中医药大学第一附属医院"
    ));
    assert!(!is_absolutely_safe_hospital_conversion(
        "广州市番禺区第二人民医院",
        "广州市南沙区人民医院"
    ));
}

#[test]
fn test_distinctive_name_search_tokens_ignore_generic_affiliated_hospital_terms() {
    let tokens = distinctive_name_search_tokens("南通大学附属医院");
    assert!(tokens.contains("南通"));
    assert!(!tokens.contains("大学"));
    assert!(!tokens.contains("附属"));
    assert!(!tokens.contains("医院"));
}

#[test]
fn test_distinctive_name_search_tokens_treat_traditional_chinese_medicine_outpatient_as_generic() {
    let tokens = distinctive_name_search_tokens("天津市河西长青区中医门诊部");
    assert!(tokens.contains("长青"));
    assert!(!tokens.contains("门诊部"));
    assert!(!tokens.contains("中医门诊部"));
}

#[test]
fn test_classify_insurer_candidate_name_match_prefers_admin_light_exact_match() {
    let doc = SearchDocument {
        id: "zj\tZ001".to_string(),
        domain: SearchDomain::InsurerHospital,
        canonical_name: "北京市延庆县中医医院".to_string(),
        aliases: vec![
            "延庆县中医院".to_string(),
            "北京中医医院延庆医院（北京市延庆区中医医院）".to_string(),
        ],
        payload: json!({
            "insurer_id": "zj"
        }),
    };

    let rule_rank = classify_insurer_candidate_name_match(&["北京市延庆区中医医院".to_string()], &doc).unwrap();
    assert_eq!(rule_rank.tier, 0);
    assert_eq!(rule_rank.rule_score, 100);
    assert!(rule_rank.core_overlap > 0);
}

#[test]
fn test_classify_insurer_candidate_name_match_rejects_generic_only_overlap() {
    let doc = SearchDocument {
        id: "zj\tZ002".to_string(),
        domain: SearchDomain::InsurerHospital,
        canonical_name: "北华大学附属医院".to_string(),
        aliases: vec![],
        payload: json!({
            "insurer_hospital_name": "北华大学附属医院"
        }),
    };

    assert!(classify_insurer_candidate_name_match(&["南通大学附属医院".to_string()], &doc).is_none());
}

#[test]
fn test_classify_insurer_candidate_name_match_does_not_promote_low_information_exact_variant() {
    let doc = SearchDocument {
        id: "zj\t0008946".to_string(),
        domain: SearchDomain::InsurerHospital,
        canonical_name: "泸县妇幼保健院".to_string(),
        aliases: vec![],
        payload: json!({
            "insurer_hospital_name": "泸县妇幼保健院"
        }),
    };

    let rule_rank = classify_insurer_candidate_name_match(
        &[
            "沧州市妇幼保健院".to_string(),
            "沧州市妇幼保健计划生育服务中心".to_string(),
            "妇幼保健院".to_string(),
        ],
        &doc,
    )
    .unwrap();

    assert!(rule_rank.tier >= 2);
    assert!(rule_rank.rule_score < 80);
}

#[test]
fn test_query_candidate_strength_prefers_wanshoulu_over_shangdi_for_primary_care_query() {
    let query = "北京市海淀区寿路社区卫生服务中心复兴路社区卫生服务站";
    let expected = InsurerHospitalSearchCandidate {
        id: "zj\tW001".to_string(),
        canonical_code: "W001".to_string(),
        insurer_hospital_code: "W001".to_string(),
        insurer_hospital_name: "北京市海淀区万寿路社区卫生服务中心(北京市海淀区万寿路医院)".to_string(),
        standard_hospital_id: None,
        standard_hospital_name: None,
        source: INSURER_CANDIDATE_SOURCE_NAME_SEARCH.to_string(),
        score: 0.0,
        payload: json!({}),
    };
    let wrong = InsurerHospitalSearchCandidate {
        id: "zj\tW002".to_string(),
        canonical_code: "W002".to_string(),
        insurer_hospital_code: "W002".to_string(),
        insurer_hospital_name: "北京市海淀区上地社区卫生服务中心(北京市海淀区东北旺中心卫生院)".to_string(),
        standard_hospital_id: None,
        standard_hospital_name: None,
        source: INSURER_CANDIDATE_SOURCE_NAME_SEARCH.to_string(),
        score: 0.0,
        payload: json!({}),
    };

    let expected_strength = query_candidate_strength(query, &expected);
    let wrong_strength = query_candidate_strength(query, &wrong);
    assert!(expected_strength.group_edit_score > wrong_strength.group_edit_score);
    assert!(expected_strength.composite_score > wrong_strength.composite_score);
}

#[test]
fn test_query_candidate_strength_prefers_zunyi_affiliated_candidate_over_generic_zhuhai_hospital() {
    let query = "遵义医科大学第五附属（珠海）医院";
    let expected = InsurerHospitalSearchCandidate {
        id: "zj\tZH001".to_string(),
        canonical_code: "ZH001".to_string(),
        insurer_hospital_code: "ZH001".to_string(),
        insurer_hospital_name: "遵义医学院第五附属(珠海)医院(遵义医学院第五附属医院)".to_string(),
        standard_hospital_id: None,
        standard_hospital_name: None,
        source: INSURER_CANDIDATE_SOURCE_NAME_SEARCH.to_string(),
        score: 0.0,
        payload: json!({}),
    };
    let wrong = InsurerHospitalSearchCandidate {
        id: "zj\tZH002".to_string(),
        canonical_code: "ZH002".to_string(),
        insurer_hospital_code: "ZH002".to_string(),
        insurer_hospital_name: "广东省中医院珠海医院".to_string(),
        standard_hospital_id: None,
        standard_hospital_name: None,
        source: INSURER_CANDIDATE_SOURCE_NAME_SEARCH.to_string(),
        score: 0.0,
        payload: json!({}),
    };

    let expected_strength = query_candidate_strength(query, &expected);
    let wrong_strength = query_candidate_strength(query, &wrong);
    assert!(expected_strength.group_edit_score > wrong_strength.group_edit_score);
    assert!(expected_strength.composite_score > wrong_strength.composite_score);
}

#[test]
fn test_grouped_token_rerank_prefers_suzhou_city_hospital_over_maternity_hospital() {
    let query = "苏州市立医院";
    let east = InsurerHospitalSearchCandidate {
        id: "zj\t0021882".to_string(),
        canonical_code: "0021882".to_string(),
        insurer_hospital_code: "0021882".to_string(),
        insurer_hospital_name: "苏州市立医院(东区)".to_string(),
        standard_hospital_id: None,
        standard_hospital_name: None,
        source: INSURER_CANDIDATE_SOURCE_NAME_SEARCH.to_string(),
        score: 44.54,
        payload: json!({}),
    };
    let north = InsurerHospitalSearchCandidate {
        id: "zj\t0021883".to_string(),
        canonical_code: "0021883".to_string(),
        insurer_hospital_code: "0021883".to_string(),
        insurer_hospital_name: "苏州市立医院(北区)".to_string(),
        standard_hospital_id: None,
        standard_hospital_name: None,
        source: INSURER_CANDIDATE_SOURCE_NAME_SEARCH.to_string(),
        score: 44.54,
        payload: json!({}),
    };
    let maternity = InsurerHospitalSearchCandidate {
        id: "zj\t0021262".to_string(),
        canonical_code: "0021262".to_string(),
        insurer_hospital_code: "0021262".to_string(),
        insurer_hospital_name: "苏州市妇幼保健院".to_string(),
        standard_hospital_id: None,
        standard_hospital_name: None,
        source: INSURER_CANDIDATE_SOURCE_NAME_SEARCH.to_string(),
        score: 56.43,
        payload: json!({}),
    };

    let east_strength = query_candidate_grouped_token_rerank_score(query, &east);
    let north_strength = query_candidate_grouped_token_rerank_score(query, &north);
    let maternity_strength = query_candidate_grouped_token_rerank_score(query, &maternity);

    assert!(east_strength.group_edit_score > maternity_strength.group_edit_score);
    assert!(east_strength.composite_score > maternity_strength.composite_score);
    assert!(north_strength.group_edit_score > maternity_strength.group_edit_score);
    assert!(north_strength.composite_score > maternity_strength.composite_score);

    assert_eq!(
        compare_candidates_by_grouped_token_rerank(query, &east, &maternity),
        std::cmp::Ordering::Less
    );
    assert_eq!(
        compare_candidates_by_grouped_token_rerank(query, &north, &maternity),
        std::cmp::Ordering::Less
    );
}

#[test]
fn test_grouped_token_rerank_prefers_qifu_hospital_over_guangdong_sports_hospital() {
    let query = "广东祈福医院有限公司";
    let qifu = InsurerHospitalSearchCandidate {
        id: "zj\t0017050".to_string(),
        canonical_code: "0017050".to_string(),
        insurer_hospital_code: "0017050".to_string(),
        insurer_hospital_name: "广州中医药大学祈福医院".to_string(),
        standard_hospital_id: None,
        standard_hospital_name: None,
        source: INSURER_CANDIDATE_SOURCE_NAME_SEARCH.to_string(),
        score: 11.22,
        payload: json!({}),
    };
    let sports = InsurerHospitalSearchCandidate {
        id: "zj\t0016544".to_string(),
        canonical_code: "0016544".to_string(),
        insurer_hospital_code: "0016544".to_string(),
        insurer_hospital_name: "广东体育医院".to_string(),
        standard_hospital_id: None,
        standard_hospital_name: None,
        source: INSURER_CANDIDATE_SOURCE_NAME_SEARCH.to_string(),
        score: 7.30,
        payload: json!({}),
    };

    let qifu_strength = query_candidate_grouped_token_rerank_score(query, &qifu);
    let sports_strength = query_candidate_grouped_token_rerank_score(query, &sports);

    assert!(
        grouped_token_rerank_score_value(qifu_strength, false)
            > grouped_token_rerank_score_value(sports_strength, false)
    );
    assert_eq!(
        compare_candidates_by_grouped_token_rerank(query, &qifu, &sports),
        std::cmp::Ordering::Less
    );
}

#[test]
fn test_should_keep_raw_query_result_rejects_weak_single_generic_candidate() {
    let candidate = InsurerHospitalSearchCandidate {
        id: "zj\tR001".to_string(),
        canonical_code: "R001".to_string(),
        insurer_hospital_code: "R001".to_string(),
        insurer_hospital_name: "广州市中医医院".to_string(),
        standard_hospital_id: None,
        standard_hospital_name: None,
        source: INSURER_CANDIDATE_SOURCE_NAME_SEARCH.to_string(),
        score: 0.0,
        payload: json!({}),
    };

    assert!(!should_keep_raw_query_result(
        "广州市天河区冼村街道社区卫生服务中心",
        &[candidate]
    ));
}

#[test]
fn test_extract_explicit_ordinals_supports_eighth_hospital_patterns() {
    assert_eq!(
        extract_explicit_ordinals("广州医科大学附属市八医院"),
        HashSet::from([8])
    );
    assert_eq!(extract_explicit_ordinals("广州市第八人民医院"), HashSet::from([8]));
    assert_eq!(
        extract_explicit_ordinals("广州医科大学附属第二医院"),
        HashSet::from([2])
    );
    assert!(extract_explicit_ordinals("广州医科大学附属口腔医院").is_empty());
}

#[test]
fn test_has_explicit_ordinal_conflict_only_when_both_sides_are_explicit_and_different() {
    assert!(has_explicit_ordinal_conflict(
        "广州医科大学附属市八医院",
        &["广州医科大学附属第二医院"]
    ));
    assert!(!has_explicit_ordinal_conflict(
        "广州医科大学附属市八医院",
        &["广州市第八人民医院(嘉禾院区)"]
    ));
    assert!(!has_explicit_ordinal_conflict(
        "广州医科大学附属市八医院",
        &["广州医科大学附属口腔医院"]
    ));
}

#[test]
fn test_resolve_candidate_explicit_ordinal_conflict_checks_standard_name_too() {
    let candidate = InsurerHospitalSearchCandidate {
        id: "zj\tG001".to_string(),
        canonical_code: "G001".to_string(),
        insurer_hospital_code: "G001".to_string(),
        insurer_hospital_name: "广州市第八人民医院(嘉禾院区)".to_string(),
        standard_hospital_id: Some("h1".to_string()),
        standard_hospital_name: Some("广州市第八人民医院".to_string()),
        source: INSURER_CANDIDATE_SOURCE_NAME_SEARCH.to_string(),
        score: 0.0,
        payload: json!({}),
    };
    let wrong_candidate = InsurerHospitalSearchCandidate {
        id: "zj\tG002".to_string(),
        canonical_code: "G002".to_string(),
        insurer_hospital_code: "G002".to_string(),
        insurer_hospital_name: "广州医科大学附属第二医院".to_string(),
        standard_hospital_id: None,
        standard_hospital_name: None,
        source: INSURER_CANDIDATE_SOURCE_NAME_SEARCH.to_string(),
        score: 0.0,
        payload: json!({}),
    };

    assert!(!resolve_candidate_has_explicit_ordinal_conflict(
        "广州医科大学附属市八医院",
        &candidate
    ));
    assert!(resolve_candidate_has_explicit_ordinal_conflict(
        "广州医科大学附属市八医院",
        &wrong_candidate
    ));
}

fn sample_path(relative: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(relative)
}

#[test]
#[ignore = "debug ranking for 妇幼保健院 mismatch"]
fn debug_fuyou_baojianyuan_keyword_mismatch_ranking() {
    let dir = tempfile::tempdir().unwrap();
    let data_dir = dir.path().join("data");
    let service = SearchService::new(SearchSettings::new(data_dir));

    let docs = vec![
        SearchDocument {
            id: "zj\t0008946".to_string(),
            domain: SearchDomain::InsurerHospital,
            canonical_name: "泸县妇幼保健院".to_string(),
            aliases: vec![],
            payload: json!({
                "insurer_id": "zj",
                "insurer_hospital_code": "0008946",
                "insurer_hospital_name": "泸县妇幼保健院",
                "pv": "四川省",
                "ct": "泸州市",
                "dt": "泸县"
            }),
        },
        SearchDocument {
            id: "zj\t0024046".to_string(),
            domain: SearchDomain::InsurerHospital,
            canonical_name: "沧州市妇幼保健医院".to_string(),
            aliases: vec![],
            payload: json!({
                "insurer_id": "zj",
                "insurer_hospital_code": "0024046",
                "insurer_hospital_name": "沧州市妇幼保健医院",
                "pv": "河北省",
                "ct": "沧州市",
                "dt": "运河区"
            }),
        },
        SearchDocument {
            id: "zj\t0031368".to_string(),
            domain: SearchDomain::InsurerHospital,
            canonical_name: "安宁市妇幼保健院".to_string(),
            aliases: vec![],
            payload: json!({
                "insurer_id": "zj",
                "insurer_hospital_code": "0031368",
                "insurer_hospital_name": "安宁市妇幼保健院",
                "pv": "",
                "ct": "",
                "dt": ""
            }),
        },
    ];
    service
        .rebuild_from_documents(SearchDomain::InsurerHospital, docs.clone())
        .unwrap();

    let query = "沧州市妇幼保健院";
    let query_variants = insurer_search_query_variants(query);
    eprintln!("[debug][fuyou] query_variants={query_variants:?}");

    for doc in &docs {
        let candidate = InsurerHospitalSearchCandidate {
            id: doc.id.clone(),
            canonical_code: doc.id.split('\t').nth(1).unwrap_or_default().to_string(),
            insurer_hospital_code: super::payload_text(&doc.payload, &["insurer_hospital_code"]).unwrap_or_default(),
            insurer_hospital_name: super::payload_text(&doc.payload, &["insurer_hospital_name"])
                .unwrap_or_else(|| doc.canonical_name.clone()),
            standard_hospital_id: None,
            standard_hospital_name: None,
            source: INSURER_CANDIDATE_SOURCE_NAME_SEARCH.to_string(),
            score: 0.0,
            payload: doc.payload.clone(),
        };
        let strength = query_candidate_strength(query, &candidate);
        let rule_rank = classify_insurer_candidate_name_match(&query_variants, doc);
        let location_without_context = request_location_match_level(None, None, None, &doc.payload);
        let location_with_context =
            request_location_match_level(Some("河北省"), Some("沧州市"), Some("运河区"), &doc.payload);
        eprintln!(
            "[debug][fuyou] candidate code={} name={} rule_rank={:?} strength={{exact_rank={}, full_match={}, match_count={}, total_count={}, distinctive_match_count={}, distinctive_total_count={}, rule_score={}, edit_similarity={}, group_edit_score={}, composite_score={}}} location_no_ctx={:?} location_with_ctx={:?}",
            candidate.insurer_hospital_code,
            candidate.insurer_hospital_name,
            rule_rank,
            strength.exact_rank,
            strength.full_match,
            strength.match_count,
            strength.total_count,
            strength.distinctive_match_count,
            strength.distinctive_total_count,
            strength.rule_score,
            strength.edit_similarity,
            strength.group_edit_score,
            strength.composite_score,
            location_without_context,
            location_with_context,
        );
    }

    let simple_without_context = search_insurer_hospitals_single_query(
        &service,
        InsurerHospitalSingleQuerySearchRequest {
            insurer_id: "zj".to_string(),
            name: query.to_string(),
            province: None,
            city: None,
            district: None,
        },
    )
    .unwrap();
    eprintln!(
        "[debug][fuyou] simple_without_context={:?}",
        simple_without_context
            .candidates
            .iter()
            .map(|candidate| format!(
                "{}:{}",
                candidate.insurer_hospital_code, candidate.insurer_hospital_name
            ))
            .collect::<Vec<_>>()
    );

    let simple_with_context = search_insurer_hospitals_single_query(
        &service,
        InsurerHospitalSingleQuerySearchRequest {
            insurer_id: "zj".to_string(),
            name: query.to_string(),
            province: Some("河北省".to_string()),
            city: Some("沧州市".to_string()),
            district: Some("运河区".to_string()),
        },
    )
    .unwrap();
    eprintln!(
        "[debug][fuyou] simple_with_context={:?}",
        simple_with_context
            .candidates
            .iter()
            .map(|candidate| format!(
                "{}:{}",
                candidate.insurer_hospital_code, candidate.insurer_hospital_name
            ))
            .collect::<Vec<_>>()
    );

    let inner_without_context = super::search_api::search_insurer_hospitals_inner(
        &service,
        InsurerHospitalSearchRequest {
            insurer_id: "zj".to_string(),
            name: query.to_string(),
            province: None,
            city: None,
            district: None,
            limit: Some(5),
        },
        None,
    )
    .unwrap();
    eprintln!(
        "[debug][fuyou] inner_without_context={:?}",
        inner_without_context
            .candidates
            .iter()
            .map(|candidate| format!(
                "{}:{}",
                candidate.insurer_hospital_code, candidate.insurer_hospital_name
            ))
            .collect::<Vec<_>>()
    );

    let inner_with_context = super::search_api::search_insurer_hospitals_inner(
        &service,
        InsurerHospitalSearchRequest {
            insurer_id: "zj".to_string(),
            name: query.to_string(),
            province: Some("河北省".to_string()),
            city: Some("沧州市".to_string()),
            district: Some("运河区".to_string()),
            limit: Some(5),
        },
        None,
    )
    .unwrap();
    eprintln!(
        "[debug][fuyou] inner_with_context={:?}",
        inner_with_context
            .candidates
            .iter()
            .map(|candidate| format!(
                "{}:{}",
                candidate.insurer_hospital_code, candidate.insurer_hospital_name
            ))
            .collect::<Vec<_>>()
    );
}

#[test]
#[ignore = "debug local timing for long primary care hospital query"]
fn debug_long_primary_care_hospital_query_timing_with_local_data() {
    let hospital_path = sample_path("data/samples/all.jsonl");
    assert!(hospital_path.exists(), "missing {}", hospital_path.display());

    let dir = tempfile::tempdir().unwrap();
    let data_dir = dir.path().join("data");
    let service = SearchService::new(SearchSettings::new(data_dir));

    let t0 = Instant::now();
    service
        .rebuild_from_file(SearchDomain::Hospital, &hospital_path, None)
        .unwrap();
    eprintln!(
        "[debug][primary-care-timeout] hospital rebuild: {:.3}s",
        t0.elapsed().as_secs_f64()
    );

    let query = "广州市天河区冼村街道社区卫生服务中心";
    let request = super::InsurerHospitalResolveRequest {
        insurer_id: "debug".to_string(),
        name: query.to_string(),
        province: Some("广东省".to_string()),
        city: Some("广州市".to_string()),
        district: Some("天河区".to_string()),
        limit: Some(5),
    };

    let insurer_variants = super::insurer_search_query_variants(query);
    eprintln!(
        "[debug][primary-care-timeout] insurer variants ({}): {:?}",
        insurer_variants.len(),
        insurer_variants
    );

    let resolve_variants = super::resolve_hospital_query_variants(query);
    eprintln!(
        "[debug][primary-care-timeout] resolve hospital variants ({}): {:?}",
        resolve_variants.len(),
        resolve_variants
    );

    let t0 = Instant::now();
    let original = normalize_hospital(
        &service,
        HospitalNormalizeRequest {
            name: query.to_string(),
            province: request.province.clone(),
            city: request.city.clone(),
            district: request.district.clone(),
            limit: request.limit,
        },
    )
    .unwrap();
    eprintln!(
        "[debug][primary-care-timeout] normalize original: {:.3}s top1={:?}",
        t0.elapsed().as_secs_f64(),
        original
            .candidates
            .first()
            .map(|candidate| (&candidate.id, &candidate.name, candidate.score))
    );

    for variant in &resolve_variants {
        let t0 = Instant::now();
        let response = normalize_hospital(
            &service,
            HospitalNormalizeRequest {
                name: variant.value.clone(),
                province: request.province.clone(),
                city: request.city.clone(),
                district: request.district.clone(),
                limit: request.limit,
            },
        )
        .unwrap();
        eprintln!(
            "[debug][primary-care-timeout] normalize variant={:?}: {:.3}s top1={:?}",
            variant,
            t0.elapsed().as_secs_f64(),
            response
                .candidates
                .first()
                .map(|candidate| (&candidate.id, &candidate.name, candidate.score))
        );
    }

    let t0 = Instant::now();
    let resolved = super::resolve_hospital_candidates(&service, &request, 5).unwrap();
    eprintln!(
        "[debug][primary-care-timeout] resolve_hospital_candidates: {:.3}s top1={:?}",
        t0.elapsed().as_secs_f64(),
        resolved
            .candidates
            .first()
            .map(|candidate| (&candidate.id, &candidate.name, candidate.score))
    );
}

#[test]
#[ignore = "debug local insurer raw bm25 ranking for cangzhou fuyou"]
fn debug_cangzhou_fuyou_insurer_bm25_rank_with_local_data() {
    let insurer_path = sample_path("data/samples/zj.import.jsonl");
    assert!(insurer_path.exists(), "missing {}", insurer_path.display());

    let dir = tempfile::tempdir().unwrap();
    let data_dir = dir.path().join("data");
    let settings = SearchSettings::new(data_dir);
    let service = SearchService::new(settings.clone());

    import_from_file(
        &settings,
        &service,
        InsurerHospitalMapImportRequest {
            input_path: insurer_path.display().to_string(),
            format: Some("jsonl".to_string()),
            insurer_id_key: "insurer_id".to_string(),
            code_key: "insurer_hospital_code".to_string(),
            name_key: "insurer_hospital_name".to_string(),
            province_key: "province".to_string(),
            city_key: "city".to_string(),
            district_key: "district".to_string(),
            level_key: "lv".to_string(),
            ownership_key: "ow".to_string(),
            preserve_manual: true,
            auto_match: false,
            limit: None,
        },
    )
    .unwrap();

    let query = "沧州市妇幼保健院";
    let result = service
        .search_for_agent(
            SearchDomain::InsurerHospital,
            SearchQuery {
                raw_query: query.to_string(),
                limit: 200,
            },
        )
        .unwrap();

    let top10 = result
        .hits
        .iter()
        .take(10)
        .map(|hit| {
            let code = super::payload_text(&hit.document.payload, &["insurer_hospital_code"]).unwrap_or_default();
            format!("{code}:{} score={:.2}", hit.document.canonical_name, hit.score)
        })
        .collect::<Vec<_>>();
    let target_rank = result
        .hits
        .iter()
        .position(|hit| {
            super::payload_text(&hit.document.payload, &["insurer_hospital_code"]).as_deref() == Some("0024046")
        })
        .map(|index| index + 1);
    let target_hit = result
        .hits
        .iter()
        .find(|hit| {
            super::payload_text(&hit.document.payload, &["insurer_hospital_code"]).as_deref() == Some("0024046")
        })
        .map(|hit| format!("{} score={:.2}", hit.document.canonical_name, hit.score));

    eprintln!("[debug][cangzhou-bm25] query={query:?} top10={top10:?}");
    eprintln!(
        "[debug][cangzhou-bm25] target_rank={target_rank:?} target_hit={target_hit:?} total_hits={}",
        result.hits.len()
    );
}

#[test]
fn test_should_prefer_raw_candidate_over_resolved_hospital_for_alias_location_conflict() {
    let raw_candidate = InsurerHospitalSearchCandidate {
        id: "zj\t0017082".to_string(),
        canonical_code: "0017082".to_string(),
        insurer_hospital_code: "0017082".to_string(),
        insurer_hospital_name: "广州市番禺区第二人民医院".to_string(),
        standard_hospital_id: None,
        standard_hospital_name: None,
        source: INSURER_CANDIDATE_SOURCE_NAME_SEARCH.to_string(),
        score: 0.0,
        payload: json!({
            "pv": "广东省",
            "ct": "广州市",
            "dt": "番禺区"
        }),
    };
    let hospital_doc = SearchDocument {
        id: "h1".to_string(),
        domain: SearchDomain::Hospital,
        canonical_name: "广州市南沙区人民医院".to_string(),
        aliases: vec!["广州市番禺区第二人民医院".to_string()],
        payload: json!({
            "pv": "广东省",
            "ct": "广州市",
            "dt": "南沙区"
        }),
    };

    assert!(insurer_candidate_location_conflicts_with_hospital(
        &raw_candidate,
        &hospital_doc
    ));
    assert!(should_prefer_raw_candidate_over_resolved_hospital(
        "广州市番禺区第二人民医院",
        &raw_candidate,
        &hospital_doc
    ));
}

#[test]
fn test_should_not_prefer_raw_candidate_when_location_matches_legacy_alias() {
    let raw_candidate = InsurerHospitalSearchCandidate {
        id: "zj\tP001".to_string(),
        canonical_code: "P001".to_string(),
        insurer_hospital_code: "P001".to_string(),
        insurer_hospital_name: "北京市通州区潞河医院".to_string(),
        standard_hospital_id: None,
        standard_hospital_name: None,
        source: INSURER_CANDIDATE_SOURCE_NAME_SEARCH.to_string(),
        score: 0.0,
        payload: json!({
            "pv": "北京市",
            "ct": "北京市",
            "dt": "通州区"
        }),
    };
    let hospital_doc = SearchDocument {
        id: "h1".to_string(),
        domain: SearchDomain::Hospital,
        canonical_name: "北京胸科医院".to_string(),
        aliases: vec!["北京市通州区潞河医院".to_string()],
        payload: json!({
            "pv": "北京市",
            "ct": "北京市",
            "dt": "通州区"
        }),
    };

    assert!(!insurer_candidate_location_conflicts_with_hospital(
        &raw_candidate,
        &hospital_doc
    ));
    assert!(!should_prefer_raw_candidate_over_resolved_hospital(
        "北京市通州区潞河医院",
        &raw_candidate,
        &hospital_doc
    ));
}

#[test]
fn test_candidate_matches_hospital_identity_allows_same_city_with_structural_match() {
    let candidate = InsurerHospitalSearchCandidate {
        id: "zj\tT001".to_string(),
        canonical_code: "T001".to_string(),
        insurer_hospital_code: "T001".to_string(),
        insurer_hospital_name: "广州市天河区冼村社区卫生服务中心".to_string(),
        standard_hospital_id: None,
        standard_hospital_name: None,
        source: INSURER_CANDIDATE_SOURCE_NAME_SEARCH.to_string(),
        score: 0.0,
        payload: json!({
            "pv": "广东省",
            "ct": "广州市",
            "dt": "天河区"
        }),
    };
    let hospital_doc = SearchDocument {
        id: "h-tianhe".to_string(),
        domain: SearchDomain::Hospital,
        canonical_name: "广州市天河区冼村街道社区卫生服务中心".to_string(),
        aliases: vec![],
        payload: json!({
            "pv": "广东省",
            "ct": "广州市",
            "dt": "天河区"
        }),
    };

    assert!(super::candidate_matches_hospital_identity(&candidate, &hospital_doc));
}

#[test]
fn test_candidate_matches_hospital_identity_rejects_same_city_branch_conflict() {
    let candidate = InsurerHospitalSearchCandidate {
        id: "zj\tB001".to_string(),
        canonical_code: "B001".to_string(),
        insurer_hospital_code: "B001".to_string(),
        insurer_hospital_name: "广州市第八人民医院(嘉禾院区)".to_string(),
        standard_hospital_id: None,
        standard_hospital_name: None,
        source: INSURER_CANDIDATE_SOURCE_NAME_SEARCH.to_string(),
        score: 0.0,
        payload: json!({
            "pv": "广东省",
            "ct": "广州市",
            "dt": "白云区"
        }),
    };
    let hospital_doc = SearchDocument {
        id: "h-branch".to_string(),
        domain: SearchDomain::Hospital,
        canonical_name: "广州市第八人民医院".to_string(),
        aliases: vec![],
        payload: json!({
            "pv": "广东省",
            "ct": "广州市",
            "dt": "白云区"
        }),
    };

    assert!(!super::candidate_matches_hospital_identity(&candidate, &hospital_doc));
}

#[test]
fn test_compare_insurer_result_docs_prefers_short_exact_display_name_over_branch_variant() {
    let exact_doc = SearchDocument {
        id: "zj\t0017284".to_string(),
        domain: SearchDomain::InsurerHospital,
        canonical_name: "广州市中医医院".to_string(),
        aliases: vec![],
        payload: json!({
            "insurer_hospital_name": "广州市中医医院"
        }),
    };
    let branch_doc = SearchDocument {
        id: "zj\t0017149".to_string(),
        domain: SearchDomain::InsurerHospital,
        canonical_name: "广州市中医医院同德门诊部".to_string(),
        aliases: vec![],
        payload: json!({
            "insurer_hospital_name": "广州市中医医院同德门诊部",
            "standard_hospital_name": "广州市中医医院"
        }),
    };

    assert_eq!(
        compare_insurer_result_docs_for_query("广州市中医医院", &exact_doc, &branch_doc),
        std::cmp::Ordering::Less
    );
}
