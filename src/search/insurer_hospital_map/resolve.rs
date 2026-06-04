use anyhow::bail;

use crate::search::{bm25::SearchService, domain::SearchDomain};

macro_rules! resolve_debug {
    ($($arg:tt)*) => {
        #[cfg(debug_assertions)]
        {
            eprintln!($($arg)*);
        }
    };
}

use super::{
    apply_main_branch_preference, candidate_has_strong_group_match, candidate_matches_hospital_identity,
    compare_candidates_for_anchor_query, enrich_resolved_candidates_with_hospital_identity, filtered_candidate,
    hospital_doc, preferred_context_from_hospital_top1, query_candidate_strength,
    resolve_candidate_has_explicit_ordinal_conflict,
    search_api::{resolve_hospital_context_candidates, search_insurer_hospitals_inner},
    should_keep_raw_query_result, should_prefer_raw_candidate_over_resolved_hospital, text_value,
    InsurerHospitalResolveRequest, InsurerHospitalResolveResponse, InsurerHospitalSearchRequest,
    InsurerHospitalSearchResponse, INSURER_CANDIDATE_SOURCE_NO_HOSPITAL, NO_HOSPITAL_CODE,
};

pub fn resolve_insurer_hospital(
    search_service: &SearchService,
    req: InsurerHospitalResolveRequest,
) -> anyhow::Result<InsurerHospitalResolveResponse> {
    let insurer_id = text_value(&req.insurer_id);
    if insurer_id.is_empty() {
        bail!("insurer_id is empty");
    }
    let name = text_value(&req.name);
    if name.is_empty() {
        bail!("name is empty");
    }

    let limit = req
        .limit
        .unwrap_or(SearchDomain::InsurerHospital.config().default_limit)
        .min(SearchDomain::InsurerHospital.config().max_limit)
        .max(1);

    let hospital = super::resolve_hospital_candidates(search_service, &req, limit)?;
    let mut raw_search = search_insurer_hospitals_inner(
        search_service,
        InsurerHospitalSearchRequest {
            insurer_id: insurer_id.clone(),
            name: name.clone(),
            province: req.province.clone(),
            city: req.city.clone(),
            district: req.district.clone(),
            limit: Some(limit),
        },
        None,
    )?;
    raw_search
        .candidates
        .retain(|candidate| !resolve_candidate_has_explicit_ordinal_conflict(&name, candidate));
    let raw_query_is_strong = should_keep_raw_query_result(&name, &raw_search.candidates);
    let raw_query_is_exact = raw_search
        .candidates
        .first()
        .map(|candidate| query_candidate_strength(&name, candidate).exact_rank <= 1)
        .unwrap_or(false);

    resolve_debug!(
        "[resolve][raw] insurer_id={} query={:?} hospital_top={:?} raw_candidates={:?} raw_query_is_exact={} raw_query_is_strong={}",
        insurer_id,
        name,
        hospital
            .candidates
            .first()
            .map(|candidate| format!("{}:{}", candidate.id, candidate.name)),
        raw_search
            .candidates
            .iter()
            .take(5)
            .map(|candidate| {
                format!(
                    "{}:{} score={:.2}",
                    candidate.insurer_hospital_code, candidate.insurer_hospital_name, candidate.score
                )
            })
            .collect::<Vec<_>>(),
        raw_query_is_exact,
        raw_query_is_strong
    );

    let hospital_context = hospital
        .candidates
        .first()
        .map(|candidate| preferred_context_from_hospital_top1(search_service, &req, candidate))
        .transpose()?
        .flatten();
    let resolved_hospital_doc = hospital
        .candidates
        .first()
        .map(|candidate| hospital_doc(search_service, &candidate.id))
        .transpose()?;
    let raw_candidate_conflicts_with_hospital = raw_search
        .candidates
        .first()
        .zip(resolved_hospital_doc.as_ref())
        .map(|(raw_top, hospital_doc)| should_prefer_raw_candidate_over_resolved_hospital(&name, raw_top, hospital_doc))
        .unwrap_or(false);
    let raw_candidate_matches_hospital_identity = raw_search
        .candidates
        .first()
        .zip(resolved_hospital_doc.as_ref())
        .map(|(raw_top, hospital_doc)| candidate_matches_hospital_identity(raw_top, hospital_doc))
        .unwrap_or(false);

    let mut insurer_hospital_candidates = raw_search.candidates.clone();
    let mut selected_requires_hospital_identity = false;
    #[cfg(debug_assertions)]
    let mut selected_path = "raw_search";
    if let Some(preferred_context) = hospital_context.as_ref() {
        resolve_debug!(
            "[resolve][hospital_context] query={:?} primary_queries={:?} secondary_queries={:?}",
            name,
            preferred_context.primary_queries,
            preferred_context.secondary_queries
        );
        let hospital_context_candidates =
            resolve_hospital_context_candidates(search_service, &req, Some(preferred_context), limit)?;
        let hospital_context_has_primary_strong_match = hospital_context_candidates
            .first()
            .map(|candidate| candidate_has_strong_group_match(&name, Some(preferred_context), candidate, 1))
            .unwrap_or(false);

        resolve_debug!(
            "[resolve][hospital_context_candidates] query={:?} candidates={:?} hospital_context_has_primary_strong_match={}",
            name,
            hospital_context_candidates
                .iter()
                .take(5)
                .map(|candidate| {
                    format!(
                        "{}:{} score={:.2}",
                        candidate.insurer_hospital_code, candidate.insurer_hospital_name, candidate.score
                    )
                })
                .collect::<Vec<_>>(),
            hospital_context_has_primary_strong_match
        );

        let raw_anchor_beats_hospital_context = if raw_query_is_strong {
            raw_search
                .candidates
                .first()
                .zip(hospital_context_candidates.first())
                .map(|(raw_top, hospital_context_top)| {
                    compare_candidates_for_anchor_query(&name, raw_top, hospital_context_top)
                        == std::cmp::Ordering::Less
                })
                .unwrap_or(false)
        } else {
            false
        };

        resolve_debug!(
            "[resolve][anchor_compare] query={:?} raw_anchor_beats_hospital_context={} raw_top={:?} hospital_context_top={:?}",
            name,
            raw_anchor_beats_hospital_context,
            raw_search.candidates.first().map(|candidate| format!(
                "{}:{}",
                candidate.insurer_hospital_code, candidate.insurer_hospital_name
            )),
            hospital_context_candidates.first().map(|candidate| format!(
                "{}:{}",
                candidate.insurer_hospital_code, candidate.insurer_hospital_name
            )),
        );
        resolve_debug!(
            "[resolve][raw_vs_hospital] query={:?} raw_candidate_conflicts_with_hospital={} raw_candidate_matches_hospital_identity={}",
            name,
            raw_candidate_conflicts_with_hospital,
            raw_candidate_matches_hospital_identity
        );

        insurer_hospital_candidates = if raw_query_is_exact {
            #[cfg(debug_assertions)]
            {
                selected_path = "raw_exact";
            }
            raw_search.candidates
        } else if raw_candidate_conflicts_with_hospital {
            #[cfg(debug_assertions)]
            {
                selected_path = "raw_alias_conflict_preferred";
            }
            raw_search.candidates
        } else if raw_anchor_beats_hospital_context {
            #[cfg(debug_assertions)]
            {
                selected_path = "raw_anchor_preferred";
            }
            raw_search.candidates
        } else if raw_query_is_strong && raw_candidate_matches_hospital_identity {
            #[cfg(debug_assertions)]
            {
                selected_path = "raw_strong_identity_preferred";
            }
            raw_search.candidates
        } else if hospital_context_has_primary_strong_match {
            selected_requires_hospital_identity = true;
            #[cfg(debug_assertions)]
            {
                selected_path = "hospital_context_strong";
            }
            hospital_context_candidates
        } else if raw_query_is_strong || hospital_context_candidates.is_empty() {
            #[cfg(debug_assertions)]
            {
                selected_path = "raw_strong_or_hospital_context_empty";
            }
            raw_search.candidates
        } else {
            selected_requires_hospital_identity = true;
            #[cfg(debug_assertions)]
            {
                selected_path = "hospital_context_fallback";
            }
            hospital_context_candidates
        };
    }

    let mut fallback_used = false;
    if insurer_hospital_candidates.is_empty() && hospital.candidates.is_empty() {
        if let Some(doc) = search_service.get_document(
            SearchDomain::InsurerHospital,
            &super::map_doc_id(&insurer_id, NO_HOSPITAL_CODE),
        )? {
            fallback_used = true;
            #[cfg(debug_assertions)]
            {
                selected_path = "no_hospital_fallback";
            }
            insurer_hospital_candidates = vec![filtered_candidate(1.0, doc, INSURER_CANDIDATE_SOURCE_NO_HOSPITAL)];
        }
    }
    apply_main_branch_preference(&name, &mut insurer_hospital_candidates);
    if !raw_candidate_conflicts_with_hospital {
        if let Some(hospital_doc) = resolved_hospital_doc.as_ref() {
            if selected_requires_hospital_identity {
                insurer_hospital_candidates
                    .retain(|candidate| candidate_matches_hospital_identity(candidate, hospital_doc));
            }
            enrich_resolved_candidates_with_hospital_identity(&mut insurer_hospital_candidates, hospital_doc);
        }
    } else {
        resolve_debug!(
            "[resolve][skip_enrich] query={:?} reason=raw_candidate_conflicts_with_hospital",
            name
        );
    }

    #[cfg(debug_assertions)]
    resolve_debug!(
        "[resolve][selected] query={:?} path={} fallback_used={} final_candidates={:?}",
        name,
        selected_path,
        fallback_used,
        insurer_hospital_candidates
            .iter()
            .take(5)
            .map(|candidate| {
                format!(
                    "{}:{} source={} score={:.2}",
                    candidate.insurer_hospital_code, candidate.insurer_hospital_name, candidate.source, candidate.score
                )
            })
            .collect::<Vec<_>>()
    );

    Ok(InsurerHospitalResolveResponse {
        insurer_id: insurer_id.clone(),
        query: name.clone(),
        fallback_used,
        hospital,
        insurer_hospital: InsurerHospitalSearchResponse {
            insurer_id: raw_search.insurer_id,
            query: raw_search.query,
            normalized_query: raw_search.normalized_query,
            candidates: insurer_hospital_candidates,
        },
    })
}
