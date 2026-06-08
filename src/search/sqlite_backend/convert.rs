use medical_search_sqlite::SqliteDocument;

use crate::search::{document_import::SearchDocument, domain::SearchDomain};

pub(crate) fn sqlite_document_from_search(doc: SearchDocument) -> SqliteDocument {
    let aliases = match doc.domain {
        SearchDomain::Hospital => doc.aliases,
        SearchDomain::InsurerHospital => Vec::new(),
        _ => unreachable!("unsupported sqlite backend domain"),
    };

    SqliteDocument {
        id: doc.id,
        canonical_name: doc.canonical_name,
        aliases,
        payload: doc.payload,
    }
}

pub(crate) fn search_document_from_sqlite(domain: SearchDomain, doc: SqliteDocument) -> SearchDocument {
    let aliases = match domain {
        SearchDomain::Hospital => doc.aliases,
        SearchDomain::InsurerHospital => Vec::new(),
        _ => unreachable!("unsupported sqlite backend domain"),
    };

    SearchDocument {
        id: doc.id,
        domain,
        canonical_name: doc.canonical_name,
        aliases,
        payload: doc.payload,
    }
}
