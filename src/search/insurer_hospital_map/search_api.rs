use std::collections::HashMap;

use anyhow::bail;

use crate::search::{
    bm25::{SearchQuery, SearchService},
    document_import::SearchDocument,
    domain::SearchDomain,
    query_normalize::normalize_query,
};

macro_rules! resolve_debug {
    ($($arg:tt)*) => {
        #[cfg(debug_assertions)]
        {
            eprintln!($($arg)*);
        }
    };
}

use super::is_generic_no_hospital_document;
use super::{
    classify_insurer_candidate_name_match, effective_query_variants, has_location_conflict,
    has_location_conflict_candidate, insurer_id_matches, insurer_search_query_variants_with_context,
    insurer_search_query_variants_with_context_tiered, limit_insurer_bm25_queries, preferred_group_overlap,
    preferred_query_rank, query_candidate_strength, query_group_rank, request_location_match_level,
    resolve_candidate_has_explicit_ordinal_conflict, resolve_query_groups, text_value, QueryVariantTier,
    ResolveGroupOutcome, ResolveQueryGroup, INSURER_CANDIDATE_SOURCE_NAME_SEARCH, MAX_INSURER_BM25_QUERIES_PER_REQUEST,
    SIMPLE_SEARCH_LIMIT,
};
use super::distinctive_name_search_tokens;
use super::{
    InsurerHospitalAgentSearchRequest, InsurerHospitalResolveRequest, InsurerHospitalSearchCandidate,
    InsurerHospitalSearchRequest,
};
use super::{
    InsurerHospitalSearchResponse, InsurerHospitalSingleQuerySearchRequest, LocationMatchLevel, PreferredContext,
};

struct RankedInsurerSearchDoc {
    preferred_query_matched: bool,
    preferred_query_tier: u8,
    preferred_query_score: i32,
    preferred_query_overlap: i32,
    location_match_level: LocationMatchLevel,
    group_full_match: bool,
    group_match_count: i32,
    group_total: i32,
    preferred_overlap: i32,
    rule_tier: u8,
    rule_score: i32,
    core_overlap: i32,
    query_exact_rank: u8,
    branch_like: bool,
    parenthesized: bool,
    normalized_length: usize,
    display_name: String,
    hit_score: f32,
    doc: SearchDocument,
}

struct RankedVariantCandidateDoc {
    location_match_level: LocationMatchLevel,
    exact_rank: u8,
    composite_score: i32,
    group_edit_score: i32,
    full_match: bool,
    match_count: i32,
    total_count: i32,
    rule_score: i32,
    core_overlap: i32,
    query_exact_rank: u8,
    branch_like: bool,
    parenthesized: bool,
    normalized_length: usize,
    display_name: String,
    hit_score: f32,
    doc: SearchDocument,
}

struct InsurerResultSortKey {
    exact_rank: u8,
    branch_like: bool,
    parenthesized: bool,
    normalized_length: usize,
    display_name: String,
}

fn has_distinctive_query_variants(query_variants: &[String]) -> bool {
    query_variants
        .iter()
        .any(|query| !distinctive_name_search_tokens(query).is_empty())
}

fn passes_search_gate(
    rule_tier: u8,
    group_full_match: bool,
    group_match_count: i32,
    core_overlap: i32,
    location_match_level: LocationMatchLevel,
) -> bool {
    location_match_level != LocationMatchLevel::Conflict
        && (rule_tier < 3 || group_full_match || group_match_count > 0 || core_overlap > 0)
}

fn should_expand_to_medium_query_variants(ranked: &[RankedInsurerSearchDoc]) -> bool {
    let Some(top) = ranked.first() else {
        return true;
    };
    !top.preferred_query_matched
        && (top.rule_tier > 1
            || top.location_match_level <= LocationMatchLevel::Unknown
            || (!top.group_full_match && top.group_match_count < 2))
}

fn best_location_bucket_for_ranked(ranked: &[RankedInsurerSearchDoc]) -> Option<LocationMatchLevel> {
    ranked.iter().map(|ranked| ranked.location_match_level).max()
}

fn best_location_bucket_for_variants(ranked: &[RankedVariantCandidateDoc]) -> Option<LocationMatchLevel> {
    ranked.iter().map(|ranked| ranked.location_match_level).max()
}

fn insurer_result_sort_key(query: &str, doc: &SearchDocument) -> InsurerResultSortKey {
    let display_name = doc.canonical_name.clone();
    InsurerResultSortKey {
        exact_rank: super::name_match_strength(query, &[display_name.as_str()]).exact_rank,
        branch_like: super::is_branch_like_name(&display_name),
        parenthesized: display_name.contains('(') || display_name.contains('（'),
        normalized_length: super::normalize_text(&display_name).chars().count(),
        display_name,
    }
}

pub(crate) fn recall_insurer_hospital_documents(
    search_service: &SearchService,
    req: &InsurerHospitalSearchRequest,
    query_variants: &[String],
    preferred_context: Option<&PreferredContext>,
) -> anyhow::Result<HashMap<String, (f32, SearchDocument)>> {
    let insurer_id = text_value(&req.insurer_id);
    if insurer_id.is_empty() {
        bail!("insurer_id is empty");
    }

    let limit = req
        .limit
        .unwrap_or(SearchDomain::InsurerHospital.config().default_limit)
        .min(SearchDomain::InsurerHospital.config().max_limit)
        .max(1);
    let recall_limit = (limit * 5)
        .max(50)
        .min(SearchDomain::InsurerHospital.config().max_limit);

    let mut recalled: HashMap<String, (f32, SearchDocument)> = HashMap::new();
    for (variant_index, query) in query_variants.iter().enumerate() {
        #[cfg(debug_assertions)]
        let variant_t0 = std::time::Instant::now();
        let result = search_service.search_for_agent(
            SearchDomain::InsurerHospital,
            SearchQuery {
                raw_query: query.clone(),
                limit: recall_limit,
            },
        )?;
        resolve_debug!(
            "[insurer_recall] insurer_id={} variant_index={} query={:?} elapsed={:.3}s raw_hits={}",
            insurer_id,
            variant_index,
            query,
            variant_t0.elapsed().as_secs_f64(),
            result.hits.len()
        );
        for hit in result.hits {
            if !insurer_id_matches(&insurer_id, &hit.document.payload) {
                continue;
            }
            if is_generic_no_hospital_document(&hit.document) {
                continue;
            }
            if request_location_match_level(
                req.province.as_deref(),
                req.city.as_deref(),
                req.district.as_deref(),
                &hit.document.payload,
            ) == LocationMatchLevel::Conflict
            {
                continue;
            }
            if preferred_context
                .map(|preferred| has_location_conflict(preferred, &hit.document))
                .unwrap_or(false)
            {
                continue;
            }

            match recalled.get_mut(&hit.document.id) {
                Some((best_score, best_doc)) => {
                    if hit.score > *best_score {
                        *best_score = hit.score;
                        *best_doc = hit.document;
                    }
                }
                None => {
                    recalled.insert(hit.document.id.clone(), (hit.score, hit.document));
                }
            }
        }
    }

    Ok(recalled)
}

pub(crate) fn search_insurer_hospitals_inner(
    search_service: &SearchService,
    req: InsurerHospitalSearchRequest,
    preferred_context: Option<&PreferredContext>,
) -> anyhow::Result<InsurerHospitalSearchResponse> {
    search_insurer_hospitals_inner_with_rewrite(search_service, req, preferred_context, true)
}

pub(crate) fn search_insurer_hospitals_inner_with_rewrite(
    search_service: &SearchService,
    req: InsurerHospitalSearchRequest,
    preferred_context: Option<&PreferredContext>,
    allow_query_rewrite: bool,
) -> anyhow::Result<InsurerHospitalSearchResponse> {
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
    #[cfg(debug_assertions)]
    let variant_build_t0 = std::time::Instant::now();
    let (strong_query_variants, query_variants) = if allow_query_rewrite {
        let tiered_query_variants = insurer_search_query_variants_with_context_tiered(&name, preferred_context);
        (
            limit_insurer_bm25_queries(
                effective_query_variants(&tiered_query_variants, QueryVariantTier::Strong),
                MAX_INSURER_BM25_QUERIES_PER_REQUEST,
            ),
            limit_insurer_bm25_queries(
                effective_query_variants(&tiered_query_variants, QueryVariantTier::Medium),
                MAX_INSURER_BM25_QUERIES_PER_REQUEST,
            ),
        )
    } else {
        let raw_only = vec![name.clone()];
        (raw_only.clone(), raw_only)
    };
    resolve_debug!(
        "[insurer_rewrite] insurer_id={} allow_query_rewrite={} query={:?} build_elapsed={:.3}s strong_count={} medium_count={} strong={:?} medium={:?}",
        insurer_id,
        allow_query_rewrite,
        name,
        variant_build_t0.elapsed().as_secs_f64(),
        strong_query_variants.len(),
        query_variants.len(),
        strong_query_variants,
        query_variants
    );
    let has_distinctive_query = has_distinctive_query_variants(&query_variants);
    if !has_distinctive_query {
        return Ok(InsurerHospitalSearchResponse {
            insurer_id,
            query: name.clone(),
            normalized_query: normalize_query(SearchDomain::InsurerHospital, &name),
            candidates: Vec::new(),
        });
    }

    #[cfg(debug_assertions)]
    let strong_recall_t0 = std::time::Instant::now();
    let recalled = recall_insurer_hospital_documents(search_service, &req, &strong_query_variants, preferred_context)?;
    resolve_debug!(
        "[insurer_recall_summary] insurer_id={} phase=strong query={:?} elapsed={:.3}s recalled_docs={}",
        insurer_id,
        name,
        strong_recall_t0.elapsed().as_secs_f64(),
        recalled.len()
    );

    #[cfg(debug_assertions)]
    let strong_rank_t0 = std::time::Instant::now();
    let mut ranked: Vec<RankedInsurerSearchDoc> = recalled
        .into_values()
        .filter_map(|(hit_score, doc)| {
            let rule_rank = classify_insurer_candidate_name_match(&strong_query_variants, &doc)?;
            let result_sort_key = insurer_result_sort_key(&name, &doc);
            let preferred_query_rank = preferred_context.and_then(|preferred| {
                preferred_query_rank(&preferred.primary_queries, &doc)
                    .or_else(|| preferred_query_rank(&preferred.secondary_queries, &doc))
            });
            let (group_full_match, group_match_count, group_total) =
                query_group_rank(&strong_query_variants, &doc).unwrap_or((false, 0, 0));
            let preferred_overlap = preferred_context
                .map(|preferred| preferred_group_overlap(&preferred.preferred_groups, &doc))
                .unwrap_or(0);
            let (preferred_query_matched, preferred_query_tier, preferred_query_score, preferred_query_overlap) =
                match preferred_query_rank {
                    Some((tier, score, overlap)) if tier < 3 => (true, tier, score, overlap),
                    _ => (false, u8::MAX, 0, 0),
                };
            let location_match_level = request_location_match_level(
                req.province.as_deref(),
                req.city.as_deref(),
                req.district.as_deref(),
                &doc.payload,
            );
            if !passes_search_gate(
                rule_rank.tier,
                group_full_match,
                group_match_count,
                rule_rank.core_overlap,
                location_match_level,
            ) {
                return None;
            }
            Some(RankedInsurerSearchDoc {
                preferred_query_matched,
                preferred_query_tier,
                preferred_query_score,
                preferred_query_overlap,
                location_match_level,
                group_full_match,
                group_match_count,
                group_total,
                preferred_overlap,
                rule_tier: rule_rank.tier,
                rule_score: rule_rank.rule_score,
                core_overlap: rule_rank.core_overlap,
                query_exact_rank: result_sort_key.exact_rank,
                branch_like: result_sort_key.branch_like,
                parenthesized: result_sort_key.parenthesized,
                normalized_length: result_sort_key.normalized_length,
                display_name: result_sort_key.display_name,
                hit_score,
                doc,
            })
        })
        .collect();
    resolve_debug!(
        "[insurer_rank] insurer_id={} phase=strong query={:?} elapsed={:.3}s ranked={}",
        insurer_id,
        name,
        strong_rank_t0.elapsed().as_secs_f64(),
        ranked.len()
    );

    if should_expand_to_medium_query_variants(&ranked) && query_variants != strong_query_variants {
        #[cfg(debug_assertions)]
        let medium_recall_t0 = std::time::Instant::now();
        let recalled = recall_insurer_hospital_documents(search_service, &req, &query_variants, preferred_context)?;
        resolve_debug!(
            "[insurer_recall_summary] insurer_id={} phase=medium query={:?} elapsed={:.3}s recalled_docs={}",
            insurer_id,
            name,
            medium_recall_t0.elapsed().as_secs_f64(),
            recalled.len()
        );
        #[cfg(debug_assertions)]
        let medium_rank_t0 = std::time::Instant::now();
        ranked = recalled
            .into_values()
            .filter_map(|(hit_score, doc)| {
                let rule_rank = classify_insurer_candidate_name_match(&query_variants, &doc)?;
                let result_sort_key = insurer_result_sort_key(&name, &doc);
                let preferred_query_rank = preferred_context.and_then(|preferred| {
                    preferred_query_rank(&preferred.primary_queries, &doc)
                        .or_else(|| preferred_query_rank(&preferred.secondary_queries, &doc))
                });
                let (group_full_match, group_match_count, group_total) =
                    query_group_rank(&query_variants, &doc).unwrap_or((false, 0, 0));
                let preferred_overlap = preferred_context
                    .map(|preferred| preferred_group_overlap(&preferred.preferred_groups, &doc))
                    .unwrap_or(0);
                let (preferred_query_matched, preferred_query_tier, preferred_query_score, preferred_query_overlap) =
                    match preferred_query_rank {
                        Some((tier, score, overlap)) if tier < 3 => (true, tier, score, overlap),
                        _ => (false, u8::MAX, 0, 0),
                    };
                let location_match_level = request_location_match_level(
                    req.province.as_deref(),
                    req.city.as_deref(),
                    req.district.as_deref(),
                    &doc.payload,
                );
                if !passes_search_gate(
                    rule_rank.tier,
                    group_full_match,
                    group_match_count,
                    rule_rank.core_overlap,
                    location_match_level,
                ) {
                    return None;
                }
                Some(RankedInsurerSearchDoc {
                    preferred_query_matched,
                    preferred_query_tier,
                    preferred_query_score,
                    preferred_query_overlap,
                    location_match_level,
                    group_full_match,
                    group_match_count,
                    group_total,
                    preferred_overlap,
                    rule_tier: rule_rank.tier,
                    rule_score: rule_rank.rule_score,
                    core_overlap: rule_rank.core_overlap,
                    query_exact_rank: result_sort_key.exact_rank,
                    branch_like: result_sort_key.branch_like,
                    parenthesized: result_sort_key.parenthesized,
                    normalized_length: result_sort_key.normalized_length,
                    display_name: result_sort_key.display_name,
                    hit_score,
                    doc,
                })
            })
            .collect();
        resolve_debug!(
            "[insurer_rank] insurer_id={} phase=medium query={:?} elapsed={:.3}s ranked={}",
            insurer_id,
            name,
            medium_rank_t0.elapsed().as_secs_f64(),
            ranked.len()
        );
    }

    #[cfg(debug_assertions)]
    let sort_t0 = std::time::Instant::now();
    ranked.sort_by(|left, right| {
        right
            .preferred_query_matched
            .cmp(&left.preferred_query_matched)
            .then_with(|| left.preferred_query_tier.cmp(&right.preferred_query_tier))
            .then_with(|| right.preferred_query_score.cmp(&left.preferred_query_score))
            .then_with(|| right.preferred_query_overlap.cmp(&left.preferred_query_overlap))
            .then_with(|| right.location_match_level.cmp(&left.location_match_level))
            .then_with(|| right.group_full_match.cmp(&left.group_full_match))
            .then_with(|| right.group_match_count.cmp(&left.group_match_count))
            .then_with(|| right.group_total.cmp(&left.group_total))
            .then_with(|| right.preferred_overlap.cmp(&left.preferred_overlap))
            .then_with(|| left.rule_tier.cmp(&right.rule_tier))
            .then_with(|| right.rule_score.cmp(&left.rule_score))
            .then_with(|| right.core_overlap.cmp(&left.core_overlap))
            .then_with(|| left.query_exact_rank.cmp(&right.query_exact_rank))
            .then_with(|| left.branch_like.cmp(&right.branch_like))
            .then_with(|| left.parenthesized.cmp(&right.parenthesized))
            .then_with(|| left.normalized_length.cmp(&right.normalized_length))
            .then_with(|| left.display_name.cmp(&right.display_name))
            .then_with(|| right.hit_score.total_cmp(&left.hit_score))
            .then_with(|| left.doc.id.cmp(&right.doc.id))
    });
    resolve_debug!(
        "[insurer_sort] insurer_id={} query={:?} elapsed={:.3}s ranked={}",
        insurer_id,
        name,
        sort_t0.elapsed().as_secs_f64(),
        ranked.len()
    );

    #[cfg(debug_assertions)]
    let gate_t0 = std::time::Instant::now();
    if let Some(best_location_bucket) = best_location_bucket_for_ranked(&ranked) {
        ranked.retain(|ranked| ranked.location_match_level == best_location_bucket);
    }

    let gated_preferred_query = preferred_context.and_then(|preferred| {
        if preferred.primary_queries.is_empty() && preferred.secondary_queries.is_empty() {
            None
        } else {
            ranked
                .iter()
                .find(|ranked| ranked.preferred_query_matched && ranked.preferred_query_tier < 3)
                .map(|ranked| ranked.preferred_query_tier)
        }
    });
    let gated_group_full_match = ranked
        .iter()
        .filter(|ranked| {
            gated_preferred_query
                .map(|best_tier| ranked.preferred_query_matched && ranked.preferred_query_tier == best_tier)
                .unwrap_or(true)
        })
        .any(|ranked| ranked.group_full_match);
    let gated_group_match_count = ranked
        .iter()
        .filter(|ranked| {
            gated_preferred_query
                .map(|best_tier| ranked.preferred_query_matched && ranked.preferred_query_tier == best_tier)
                .unwrap_or(true)
                && (!gated_group_full_match || ranked.group_full_match)
        })
        .map(|ranked| ranked.group_match_count)
        .find(|count| *count > 0);
    let gated_preferred_overlap = preferred_context.and_then(|preferred| {
        if preferred.preferred_groups.is_empty() {
            None
        } else {
            ranked
                .iter()
                .filter(|ranked| {
                    gated_preferred_query
                        .map(|best_tier| ranked.preferred_query_matched && ranked.preferred_query_tier == best_tier)
                        .unwrap_or(true)
                        && (!gated_group_full_match || ranked.group_full_match)
                        && gated_group_match_count
                            .map(|best| ranked.group_match_count == best)
                            .unwrap_or(true)
                })
                .map(|ranked| ranked.preferred_overlap)
                .find(|preferred_overlap| *preferred_overlap > 0)
        }
    });
    let gated_tier = ranked
        .iter()
        .filter(|ranked| {
            gated_preferred_query
                .map(|best_tier| ranked.preferred_query_matched && ranked.preferred_query_tier == best_tier)
                .unwrap_or(true)
                && (!gated_group_full_match || ranked.group_full_match)
                && gated_group_match_count
                    .map(|best| ranked.group_match_count == best)
                    .unwrap_or(true)
                && gated_preferred_overlap
                    .map(|best| ranked.preferred_overlap == best)
                    .unwrap_or(true)
        })
        .map(|ranked| ranked.rule_tier)
        .find(|tier| *tier < 3);

    let candidates = ranked
        .into_iter()
        .filter(|ranked| {
            gated_preferred_query
                .map(|best_tier| ranked.preferred_query_matched && ranked.preferred_query_tier == best_tier)
                .unwrap_or(true)
                && (!gated_group_full_match || ranked.group_full_match)
                && gated_group_match_count
                    .map(|best| ranked.group_match_count == best)
                    .unwrap_or(true)
                && gated_preferred_overlap
                    .map(|best| ranked.preferred_overlap == best)
                    .unwrap_or(true)
                && gated_tier.map(|best| ranked.rule_tier == best).unwrap_or(true)
        })
        .take(limit)
        .map(|ranked| {
            super::filtered_candidate_with_search_service(
                Some(search_service),
                ranked.hit_score,
                ranked.doc,
                INSURER_CANDIDATE_SOURCE_NAME_SEARCH,
            )
        })
        .collect();
    resolve_debug!(
        "[insurer_gate] insurer_id={} query={:?} elapsed={:.3}s",
        insurer_id,
        name,
        gate_t0.elapsed().as_secs_f64()
    );

    Ok(InsurerHospitalSearchResponse {
        insurer_id,
        query: name.clone(),
        normalized_query: normalize_query(SearchDomain::InsurerHospital, &name),
        candidates,
    })
}

pub(crate) fn search_insurer_candidates_for_variants(
    search_service: &SearchService,
    req: &InsurerHospitalSearchRequest,
    query_variants: &[String],
    preferred_context: Option<&PreferredContext>,
) -> anyhow::Result<Vec<InsurerHospitalSearchCandidate>> {
    let name = text_value(&req.name);
    if name.is_empty() {
        bail!("name is empty");
    }

    let limit = req
        .limit
        .unwrap_or(SearchDomain::InsurerHospital.config().default_limit)
        .min(SearchDomain::InsurerHospital.config().max_limit)
        .max(1);

    let has_distinctive_query = has_distinctive_query_variants(query_variants);
    if !has_distinctive_query {
        return Ok(Vec::new());
    }

    let recalled = recall_insurer_hospital_documents(search_service, req, query_variants, preferred_context)?;

    let mut ranked: Vec<RankedVariantCandidateDoc> = recalled
        .into_values()
        .filter_map(|(hit_score, doc)| {
            let rule_rank = classify_insurer_candidate_name_match(query_variants, &doc)?;
            let strength = super::variant_name_match_strength(query_variants, &doc);
            let result_sort_key = insurer_result_sort_key(&name, &doc);
            let location_match_level = request_location_match_level(
                req.province.as_deref(),
                req.city.as_deref(),
                req.district.as_deref(),
                &doc.payload,
            );
            if !passes_search_gate(
                rule_rank.tier,
                strength.full_match,
                strength.match_count,
                rule_rank.core_overlap,
                location_match_level,
            ) {
                return None;
            }
            Some(RankedVariantCandidateDoc {
                location_match_level,
                exact_rank: strength.exact_rank,
                composite_score: strength.composite_score,
                group_edit_score: strength.group_edit_score,
                full_match: strength.full_match,
                match_count: strength.match_count,
                total_count: strength.total_count,
                rule_score: rule_rank.rule_score,
                core_overlap: rule_rank.core_overlap,
                query_exact_rank: result_sort_key.exact_rank,
                branch_like: result_sort_key.branch_like,
                parenthesized: result_sort_key.parenthesized,
                normalized_length: result_sort_key.normalized_length,
                display_name: result_sort_key.display_name,
                hit_score,
                doc,
            })
        })
        .collect();

    ranked.sort_by(|left, right| {
        right
            .location_match_level
            .cmp(&left.location_match_level)
            .then_with(|| left.exact_rank.cmp(&right.exact_rank))
            .then_with(|| right.composite_score.cmp(&left.composite_score))
            .then_with(|| right.group_edit_score.cmp(&left.group_edit_score))
            .then_with(|| right.full_match.cmp(&left.full_match))
            .then_with(|| right.match_count.cmp(&left.match_count))
            .then_with(|| right.total_count.cmp(&left.total_count))
            .then_with(|| right.rule_score.cmp(&left.rule_score))
            .then_with(|| right.core_overlap.cmp(&left.core_overlap))
            .then_with(|| left.query_exact_rank.cmp(&right.query_exact_rank))
            .then_with(|| left.branch_like.cmp(&right.branch_like))
            .then_with(|| left.parenthesized.cmp(&right.parenthesized))
            .then_with(|| left.normalized_length.cmp(&right.normalized_length))
            .then_with(|| left.display_name.cmp(&right.display_name))
            .then_with(|| right.hit_score.total_cmp(&left.hit_score))
            .then_with(|| left.doc.id.cmp(&right.doc.id))
    });

    if let Some(best_location_bucket) = best_location_bucket_for_variants(&ranked) {
        ranked.retain(|ranked| ranked.location_match_level == best_location_bucket);
    }

    let gated_exact_rank = ranked
        .iter()
        .map(|ranked| ranked.exact_rank)
        .find(|exact_rank| *exact_rank <= 2);
    let gated_group_full_match = ranked.iter().any(|ranked| ranked.full_match);
    let gated_group_match_count = ranked
        .iter()
        .filter(|ranked| {
            gated_exact_rank.map(|best| ranked.exact_rank == best).unwrap_or(true)
                && (!gated_group_full_match || ranked.full_match)
        })
        .map(|ranked| ranked.match_count)
        .find(|count| *count > 0);
    let gated_group_edit = ranked
        .iter()
        .filter(|ranked| {
            gated_exact_rank.map(|best| ranked.exact_rank == best).unwrap_or(true)
                && (!gated_group_full_match || ranked.full_match)
                && gated_group_match_count
                    .map(|best| ranked.match_count == best)
                    .unwrap_or(true)
        })
        .map(|ranked| ranked.group_edit_score)
        .find(|group_edit| *group_edit > 0);

    Ok(ranked
        .into_iter()
        .filter(|ranked| {
            gated_exact_rank.map(|best| ranked.exact_rank == best).unwrap_or(true)
                && (!gated_group_full_match || ranked.full_match)
                && gated_group_match_count
                    .map(|best| ranked.match_count == best)
                    .unwrap_or(true)
                && gated_group_edit
                    .map(|best| ranked.group_edit_score == best)
                    .unwrap_or(true)
        })
        .take(limit)
        .map(|ranked| {
            super::filtered_candidate_with_search_service(
                Some(search_service),
                ranked.hit_score,
                ranked.doc,
                INSURER_CANDIDATE_SOURCE_NAME_SEARCH,
            )
        })
        .collect())
}

pub(crate) fn resolve_group_outcome(
    search_service: &SearchService,
    req: &InsurerHospitalResolveRequest,
    preferred_context: Option<&PreferredContext>,
    group: &ResolveQueryGroup,
    limit: usize,
) -> anyhow::Result<Option<ResolveGroupOutcome>> {
    let group_request = InsurerHospitalSearchRequest {
        insurer_id: req.insurer_id.clone(),
        name: group.name.clone(),
        province: req.province.clone(),
        city: req.city.clone(),
        district: req.district.clone(),
        limit: Some(limit),
    };
    let group_query_variants = limit_insurer_bm25_queries(
        insurer_search_query_variants_with_context(&group.name, preferred_context),
        MAX_INSURER_BM25_QUERIES_PER_REQUEST,
    );
    let mut candidates = search_insurer_candidates_for_variants(
        search_service,
        &group_request,
        &group_query_variants,
        preferred_context,
    )?;
    candidates.retain(|candidate| !resolve_candidate_has_explicit_ordinal_conflict(&group.name, candidate));

    if let Some(preferred) = preferred_context {
        candidates.retain(|candidate| !has_location_conflict_candidate(preferred, candidate));
    }
    if candidates.is_empty() {
        return Ok(None);
    }

    let top = &candidates[0];
    let strength = query_candidate_strength(&group.name, top);
    let anchor_strength = query_candidate_strength(&req.name, top);
    let (anchor_precision_score, anchor_extra_distinctive_count) = super::anchor_distinctive_metrics(&req.name, top);
    Ok(Some(ResolveGroupOutcome {
        priority: group.priority,
        group_name: group.name.clone(),
        ranking_score: strength.composite_score - i32::from(group.priority) * 40,
        strength,
        anchor_strength,
        anchor_precision_score,
        anchor_extra_distinctive_count,
        top_hit_score: top.score,
        candidates,
    }))
}

pub(crate) fn resolve_hospital_context_candidates(
    search_service: &SearchService,
    req: &InsurerHospitalResolveRequest,
    preferred_context: Option<&PreferredContext>,
    limit: usize,
) -> anyhow::Result<Vec<InsurerHospitalSearchCandidate>> {
    let mut outcomes = resolve_query_groups(&req.name, preferred_context)
        .into_iter()
        .filter_map(|group| resolve_group_outcome(search_service, req, preferred_context, &group, limit).transpose())
        .collect::<anyhow::Result<Vec<_>>>()?;
    if outcomes.is_empty() {
        return Ok(Vec::new());
    }

    outcomes.sort_by(|left, right| {
        let left_strong = left.strength.exact_rank <= 1;
        let right_strong = right.strength.exact_rank <= 1;
        right_strong
            .cmp(&left_strong)
            .then_with(|| {
                if left_strong && right_strong {
                    left.priority.cmp(&right.priority)
                } else {
                    std::cmp::Ordering::Equal
                }
            })
            .then_with(|| right.anchor_strength.full_match.cmp(&left.anchor_strength.full_match))
            .then_with(|| right.anchor_strength.match_count.cmp(&left.anchor_strength.match_count))
            .then_with(|| {
                right
                    .anchor_strength
                    .distinctive_match_count
                    .cmp(&left.anchor_strength.distinctive_match_count)
            })
            .then_with(|| right.anchor_precision_score.cmp(&left.anchor_precision_score))
            .then_with(|| {
                left.anchor_extra_distinctive_count
                    .cmp(&right.anchor_extra_distinctive_count)
            })
            .then_with(|| {
                right
                    .anchor_strength
                    .composite_score
                    .cmp(&left.anchor_strength.composite_score)
            })
            .then_with(|| {
                right
                    .anchor_strength
                    .group_edit_score
                    .cmp(&left.anchor_strength.group_edit_score)
            })
            .then_with(|| left.anchor_strength.exact_rank.cmp(&right.anchor_strength.exact_rank))
            .then_with(|| right.ranking_score.cmp(&left.ranking_score))
            .then_with(|| right.strength.composite_score.cmp(&left.strength.composite_score))
            .then_with(|| right.strength.group_edit_score.cmp(&left.strength.group_edit_score))
            .then_with(|| left.strength.exact_rank.cmp(&right.strength.exact_rank))
            .then_with(|| right.strength.full_match.cmp(&left.strength.full_match))
            .then_with(|| right.strength.match_count.cmp(&left.strength.match_count))
            .then_with(|| right.strength.total_count.cmp(&left.strength.total_count))
            .then_with(|| {
                right
                    .strength
                    .distinctive_match_count
                    .cmp(&left.strength.distinctive_match_count)
            })
            .then_with(|| right.strength.edit_similarity.cmp(&left.strength.edit_similarity))
            .then_with(|| right.strength.rule_score.cmp(&left.strength.rule_score))
            .then_with(|| right.top_hit_score.total_cmp(&left.top_hit_score))
            .then_with(|| left.group_name.cmp(&right.group_name))
    });

    resolve_debug!(
        "[resolve][alias_outcomes] query={:?} outcomes={:?}",
        req.name,
        outcomes
            .iter()
            .map(|outcome| {
                let top = outcome
                    .candidates
                    .first()
                    .map(|candidate| {
                        format!(
                            "{}:{}",
                            candidate.insurer_hospital_code, candidate.insurer_hospital_name
                        )
                    })
                    .unwrap_or_else(|| "<none>".to_string());
                format!(
                    "group={:?} priority={} top={} group_exact={} group_comp={} anchor_exact={} anchor_comp={} anchor_precision={} anchor_extra={}",
                    outcome.group_name,
                    outcome.priority,
                    top,
                    outcome.strength.exact_rank,
                    outcome.strength.composite_score,
                    outcome.anchor_strength.exact_rank,
                    outcome.anchor_strength.composite_score,
                    outcome.anchor_precision_score,
                    outcome.anchor_extra_distinctive_count,
                )
            })
            .collect::<Vec<_>>()
    );

    if outcomes.len() > 1 {
        let best = &outcomes[0];
        let second = &outcomes[1];
        let same_rank = best.ranking_score == second.ranking_score
            && best.strength.composite_score == second.strength.composite_score
            && best.strength.group_edit_score == second.strength.group_edit_score
            && best.strength.exact_rank == second.strength.exact_rank
            && best.priority == second.priority
            && best.anchor_strength.full_match == second.anchor_strength.full_match
            && best.anchor_strength.match_count == second.anchor_strength.match_count
            && best.anchor_strength.distinctive_match_count == second.anchor_strength.distinctive_match_count
            && best.anchor_precision_score == second.anchor_precision_score
            && best.anchor_extra_distinctive_count == second.anchor_extra_distinctive_count
            && best.anchor_strength.composite_score == second.anchor_strength.composite_score
            && best.anchor_strength.group_edit_score == second.anchor_strength.group_edit_score
            && best.anchor_strength.exact_rank == second.anchor_strength.exact_rank
            && best.strength.full_match == second.strength.full_match
            && best.strength.match_count == second.strength.match_count
            && best.strength.total_count == second.strength.total_count
            && best.strength.distinctive_match_count == second.strength.distinctive_match_count
            && best.strength.edit_similarity == second.strength.edit_similarity
            && best.strength.rule_score == second.strength.rule_score;
        let different_top = best.candidates.first().map(|candidate| candidate.id.as_str())
            != second.candidates.first().map(|candidate| candidate.id.as_str());
        if same_rank && different_top {
            return Ok(Vec::new());
        }
    }

    Ok(outcomes.remove(0).candidates)
}

pub fn search_insurer_hospitals(
    search_service: &SearchService,
    req: InsurerHospitalSearchRequest,
) -> anyhow::Result<InsurerHospitalSearchResponse> {
    search_insurer_hospitals_inner(search_service, req, None)
}

pub fn search_insurer_hospitals_single_query(
    search_service: &SearchService,
    req: InsurerHospitalSingleQuerySearchRequest,
) -> anyhow::Result<InsurerHospitalSearchResponse> {
    search_insurer_hospitals_inner(
        search_service,
        InsurerHospitalSearchRequest {
            insurer_id: req.insurer_id,
            name: req.name,
            province: req.province,
            city: req.city,
            district: req.district,
            limit: Some(SIMPLE_SEARCH_LIMIT),
        },
        None,
    )
}

pub(crate) fn search_insurer_hospitals_single_query_without_rewrite(
    search_service: &SearchService,
    req: InsurerHospitalSingleQuerySearchRequest,
) -> anyhow::Result<InsurerHospitalSearchResponse> {
    search_insurer_hospitals_inner_with_rewrite(
        search_service,
        InsurerHospitalSearchRequest {
            insurer_id: req.insurer_id,
            name: req.name,
            province: req.province,
            city: req.city,
            district: req.district,
            limit: Some(SIMPLE_SEARCH_LIMIT),
        },
        None,
        false,
    )
}

pub fn search_insurer_hospitals_for_agent(
    search_service: &SearchService,
    req: InsurerHospitalAgentSearchRequest,
) -> anyhow::Result<InsurerHospitalSearchResponse> {
    let insurer_id = req.insurer_id;
    let queries: Vec<String> = req
        .queries
        .into_iter()
        .map(|query| query.trim().to_string())
        .filter(|query| !query.is_empty())
        .take(5)
        .collect();
    if queries.is_empty() {
        bail!("queries is empty");
    }

    let mut by_id: HashMap<String, InsurerHospitalSearchCandidate> = HashMap::new();
    for query in &queries {
        let response = search_insurer_hospitals_inner(
            search_service,
            InsurerHospitalSearchRequest {
                insurer_id: insurer_id.clone(),
                name: query.clone(),
                province: req.province.clone(),
                city: req.city.clone(),
                district: req.district.clone(),
                limit: Some(SIMPLE_SEARCH_LIMIT),
            },
            None,
        )?;
        for candidate in response.candidates {
            match by_id.get(&candidate.id) {
                Some(existing)
                    if existing.score > candidate.score
                        || (existing.score == candidate.score
                            && existing.insurer_hospital_name <= candidate.insurer_hospital_name) => {}
                _ => {
                    by_id.insert(candidate.id.clone(), candidate);
                }
            }
        }
    }

    let mut candidates: Vec<InsurerHospitalSearchCandidate> = by_id.into_values().collect();
    candidates.sort_by(|left, right| {
        right
            .score
            .total_cmp(&left.score)
            .then_with(|| left.insurer_hospital_name.cmp(&right.insurer_hospital_name))
            .then_with(|| left.id.cmp(&right.id))
    });
    candidates.truncate(SIMPLE_SEARCH_LIMIT);

    Ok(InsurerHospitalSearchResponse {
        insurer_id,
        query: queries.join(" | "),
        normalized_query: queries
            .iter()
            .map(|query| normalize_query(SearchDomain::InsurerHospital, query))
            .collect::<Vec<_>>()
            .join(" | "),
        candidates,
    })
}
