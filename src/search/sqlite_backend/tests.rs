use std::path::Path;

use medical_search_sqlite::{InsurerHospitalStore, SqliteInsurerHospitalAnswer};
use serde_json::json;
use tempfile::tempdir;

use super::{all_documents, rebuild_from_documents, search, upsert_document};
use crate::search::{
    bm25::{SearchQuery, SearchService},
    document_import::SearchDocument,
    domain::SearchDomain,
    hospital_resolver::{normalize_hospital, HospitalNormalizeRequest},
    settings::SearchSettings,
};

#[test]
fn test_sqlite_hospital_upsert_and_search() {
    let dir = tempdir().unwrap();
    let settings = SearchSettings::with_sqlite_domains(dir.path().join("data"), [SearchDomain::Hospital]);
    let doc = SearchDocument {
        id: "h1".to_string(),
        domain: SearchDomain::Hospital,
        canonical_name: "北京大学第三医院".to_string(),
        aliases: vec!["北医三院".to_string()],
        payload: json!({"pv": "北京市", "ct": "北京市", "dt": "海淀区"}),
    };
    upsert_document(&settings, doc).unwrap();

    let result = search(
        &settings,
        SearchDomain::Hospital,
        SearchQuery {
            raw_query: "北医三院".to_string(),
            limit: 5,
        },
    )
    .unwrap();
    assert_eq!(result.hits[0].id, "h1");

    let docs = all_documents(&settings, SearchDomain::Hospital).unwrap();
    assert_eq!(docs.len(), 1);
    assert_eq!(docs[0].aliases, vec!["北医三院"]);
}

#[test]
fn test_sqlite_hospital_normalize_reuses_existing_rerank_logic() {
    let dir = tempdir().unwrap();
    let settings = SearchSettings::with_sqlite_domains(dir.path().join("data"), [SearchDomain::Hospital]);
    rebuild_from_documents(
        &settings,
        SearchDomain::Hospital,
        vec![
            SearchDocument {
                id: "h1".to_string(),
                domain: SearchDomain::Hospital,
                canonical_name: "首都医科大学附属北京康复医院(北京工人疗养院)".to_string(),
                aliases: vec!["北京工人疗养院".to_string(), "北京康复中心".to_string()],
                payload: json!({"pv": "北京市", "ct": "北京市", "dt": "石景山区"}),
            },
            SearchDocument {
                id: "h2".to_string(),
                domain: SearchDomain::Hospital,
                canonical_name: "首都医科大学附属北京儿童医院".to_string(),
                aliases: vec!["北京儿童医院".to_string()],
                payload: json!({"pv": "北京市", "ct": "北京市", "dt": "西城区"}),
            },
            SearchDocument {
                id: "h3".to_string(),
                domain: SearchDomain::Hospital,
                canonical_name: "首都医科大学附属北京天坛医院".to_string(),
                aliases: vec!["北京天坛医院".to_string()],
                payload: json!({"pv": "北京市", "ct": "北京市", "dt": "丰台区"}),
            },
        ],
    )
    .unwrap();

    let service = SearchService::new(settings);
    let result = normalize_hospital(
        &service,
        HospitalNormalizeRequest {
            name: "首都医科大学附属北京康复医院".to_string(),
            province: Some("北京市".to_string()),
            city: Some("北京市".to_string()),
            district: None,
            limit: Some(5),
        },
    )
    .unwrap();

    println!(
        "sqlite_hospital_normalize_hits={}",
        serde_json::to_string_pretty(&result.candidates).unwrap()
    );
    assert!(!result.candidates.is_empty());
    assert_eq!(result.candidates[0].id, "h1");
}

#[test]
#[ignore = "requires populated local/data/sqlite-hospital"]
fn test_local_sqlite_hospital_search_for_beijing_rehab_hospital() {
    let sqlite_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("local/data/sqlite-hospital");
    assert!(sqlite_dir.exists(), "missing {}", sqlite_dir.display());

    let settings = SearchSettings::with_sqlite_domains(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("local/data"),
        [SearchDomain::Hospital],
    );
    let service = SearchService::new(settings);
    let result = normalize_hospital(
        &service,
        HospitalNormalizeRequest {
            name: "首都医科大学附属北京康复医院".to_string(),
            province: Some("北京市".to_string()),
            city: Some("北京市".to_string()),
            district: None,
            limit: Some(10),
        },
    )
    .unwrap();
    println!(
        "local_service_sqlite_hospital_normalize_hits={}",
        serde_json::to_string_pretty(&result.candidates).unwrap()
    );
    assert!(!result.candidates.is_empty());
}

#[test]
fn test_sqlite_insurer_hospital_upsert_and_search() {
    let dir = tempdir().unwrap();
    let settings = SearchSettings::with_sqlite_domains(dir.path().join("data"), [SearchDomain::InsurerHospital]);
    let doc = SearchDocument {
        id: "zj\tA001".to_string(),
        domain: SearchDomain::InsurerHospital,
        canonical_name: "北京大学第三医院".to_string(),
        aliases: vec![],
        payload: json!({"insurer_id": "zj", "insurer_hospital_code": "A001"}),
    };
    upsert_document(&settings, doc).unwrap();

    let result = search(
        &settings,
        SearchDomain::InsurerHospital,
        SearchQuery {
            raw_query: "北京大学第三医院".to_string(),
            limit: 5,
        },
    )
    .unwrap();
    assert_eq!(result.hits[0].id, "zj\tA001");

    let docs = all_documents(&settings, SearchDomain::InsurerHospital).unwrap();
    assert_eq!(docs.len(), 1);
    assert!(docs[0].aliases.is_empty());
}

#[test]
fn test_sqlite_insurer_hospital_upsert_answer_and_lookup() {
    let dir = tempdir().unwrap();
    let index = InsurerHospitalStore::create_in_dir(dir.path()).unwrap();
    index
        .upsert_insurer_hospital_answer(SqliteInsurerHospitalAnswer {
            insurer_id: "zj".to_string(),
            query_name: " 首都医科大学附属北京康复医院 ".to_string(),
            matched_insurer_hospital_id: "zj\tNO_HOSPITAL\tabc".to_string(),
            matched_insurer_hospital_code: "NO_HOSPITAL".to_string(),
            matched_insurer_hospital_name: "首都医科大学附属北京康复医院".to_string(),
            standard_hospital_id: None,
            standard_hospital_name: None,
            answer_type: "missing_hospital".to_string(),
            source: "manual".to_string(),
            confidence: 100,
        })
        .unwrap();

    let answer = index
        .get_insurer_hospital_answer("zj", "首都医科大学附属北京康复医院")
        .unwrap()
        .unwrap();
    assert_eq!(answer.query_name, "首都医科大学附属北京康复医院");
    assert_eq!(answer.matched_insurer_hospital_code, "NO_HOSPITAL");
    assert_eq!(answer.answer_type, "missing_hospital");
    assert_eq!(answer.confidence, 100);
}

#[test]
fn test_sqlite_insurer_hospital_search_debug_beijing_rehab_hospital() {
    let dir = tempdir().unwrap();
    let settings = SearchSettings::with_sqlite_domains(dir.path().join("data"), [SearchDomain::InsurerHospital]);
    for doc in [
        SearchDocument {
            id: "zj\t0004815".to_string(),
            domain: SearchDomain::InsurerHospital,
            canonical_name: "北京工人疗养院(北京市西山医院、北京康复中心)".to_string(),
            aliases: vec![],
            payload: json!({
                "insurer_id": "zj",
                "insurer_hospital_code": "0004815",
                "pv": "北京市",
                "ct": "北京市",
                "dt": "石景山区",
                "standard_hospital_id": "h1",
                "standard_hospital_name": "首都医科大学附属北京康复医院"
            }),
        },
        SearchDocument {
            id: "zj\t0009999".to_string(),
            domain: SearchDomain::InsurerHospital,
            canonical_name: "首都医科大学附属北京康复医院".to_string(),
            aliases: vec![],
            payload: json!({"insurer_id": "zj", "insurer_hospital_code": "0009999", "pv": "北京市", "ct": "北京市", "dt": "丰台区"}),
        },
        SearchDocument {
            id: "zj\t0007777".to_string(),
            domain: SearchDomain::InsurerHospital,
            canonical_name: "首都医科大学附属北京天坛医院".to_string(),
            aliases: vec![],
            payload: json!({"insurer_id": "zj", "insurer_hospital_code": "0007777", "pv": "北京市", "ct": "北京市", "dt": "丰台区"}),
        },
    ] {
        upsert_document(&settings, doc).unwrap();
    }

    let result = search(
        &settings,
        SearchDomain::InsurerHospital,
        SearchQuery {
            raw_query: "首都医科大学附属北京康复医院".to_string(),
            limit: 10,
        },
    )
    .unwrap();
    println!(
        "insurer_sqlite_rehab_hits={}",
        serde_json::to_string_pretty(&result.hits).unwrap()
    );
    assert!(!result.hits.is_empty());
}
