mod convert;
mod search_api;
mod storage;

#[cfg(test)]
mod tests;

pub(crate) use search_api::{search, search_for_agent};
pub(crate) use storage::{
    all_documents, get_document, index_info, present_on_disk, rebuild_from_documents, rebuild_from_file,
    update_document, update_documents, upsert_document,
};
