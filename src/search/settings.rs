use std::{
    fs,
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

use anyhow::Context;

use crate::search::domain::SearchDomain;

#[derive(Debug, Clone)]
pub struct SearchSettings {
    pub data_dir: PathBuf,
}

impl SearchSettings {
    pub fn new(data_dir: PathBuf) -> Self {
        Self { data_dir }
    }

    pub fn with_sqlite_domains(data_dir: PathBuf, _sqlite_domains: impl IntoIterator<Item = SearchDomain>) -> Self {
        Self::new(data_dir)
    }

    pub fn default_dev() -> Self {
        Self::new(PathBuf::from("local/data"))
    }

    pub fn domain_root(&self) -> PathBuf {
        self.data_dir.join("domains")
    }

    pub fn staging_root(&self) -> PathBuf {
        self.data_dir.join("staging")
    }

    pub fn current_domain_dir(&self, domain: SearchDomain) -> PathBuf {
        self.domain_root().join(domain.config().path_name)
    }

    pub fn current_index_dir(&self, domain: SearchDomain) -> PathBuf {
        self.current_domain_dir(domain).join("index")
    }

    pub fn sqlite_index_dir(&self, domain: SearchDomain) -> PathBuf {
        match domain {
            SearchDomain::Hospital | SearchDomain::InsurerHospital => self.data_dir.join("sqlite-hospital"),
        }
    }

    pub fn next_staging_dir(&self, domain: SearchDomain) -> PathBuf {
        let millis = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis();
        self.staging_root()
            .join(format!("{}-{millis}", domain.config().path_name))
    }

    pub fn insurer_map_dir(&self) -> PathBuf {
        self.data_dir.join("insurer_hospital_map")
    }

    pub fn use_sqlite_backend(&self, domain: SearchDomain) -> bool {
        matches!(domain, SearchDomain::Hospital | SearchDomain::InsurerHospital)
    }

    pub fn ensure_dirs(&self) -> anyhow::Result<()> {
        fs::create_dir_all(self.domain_root()).context("failed to create domain root")?;
        fs::create_dir_all(self.staging_root()).context("failed to create staging root")?;
        fs::create_dir_all(self.insurer_map_dir()).context("failed to create insurer map directory")?;
        fs::create_dir_all(self.sqlite_index_dir(SearchDomain::Hospital))
            .context("failed to create hospital sqlite directory")?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_new_settings_default_to_sqlite_for_hospital_and_insurer() {
        let settings = SearchSettings::new(PathBuf::from("local/data"));
        assert!(settings.use_sqlite_backend(SearchDomain::Hospital));
        assert!(settings.use_sqlite_backend(SearchDomain::InsurerHospital));
    }
}

pub fn replace_dir_atomically(from: &Path, to: &Path) -> anyhow::Result<()> {
    let parent = to.parent().context("target directory has no parent for replacement")?;
    fs::create_dir_all(parent).context("failed to create parent directory")?;

    let backup = to.with_extension("old");
    if backup.exists() {
        fs::remove_dir_all(&backup).context("failed to remove stale backup directory")?;
    }

    if to.exists() {
        fs::rename(to, &backup).context("failed to move current index to backup")?;
    }

    if let Err(err) = fs::rename(from, to) {
        if backup.exists() && !to.exists() {
            let _ = fs::rename(&backup, to);
        }
        return Err(err).context("failed to activate new index directory");
    }

    if backup.exists() {
        fs::remove_dir_all(&backup).context("failed to remove old backup directory")?;
    }

    Ok(())
}
