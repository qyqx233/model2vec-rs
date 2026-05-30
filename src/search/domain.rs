use std::{fmt, str::FromStr};

use anyhow::{anyhow, Result};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SearchDomain {
    Hospital,
    #[serde(rename = "insurer-hospital")]
    InsurerHospital,
    Drug,
    Consumable,
}

#[derive(Debug, Clone, Copy)]
pub struct QueryBoosts {
    pub exact_name: f32,
    pub canonical_name: f32,
    pub aliases: f32,
    pub search_text: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct DomainConfig {
    pub path_name: &'static str,
    pub default_limit: usize,
    pub max_limit: usize,
    pub enable_fuzzy: bool,
    pub use_ngram: bool,
    pub boosts: QueryBoosts,
}

impl SearchDomain {
    pub const fn all() -> [Self; 4] {
        [Self::Hospital, Self::InsurerHospital, Self::Drug, Self::Consumable]
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Hospital => "hospital",
            Self::InsurerHospital => "insurer-hospital",
            Self::Drug => "drug",
            Self::Consumable => "consumable",
        }
    }

    pub const fn config(self) -> DomainConfig {
        match self {
            Self::Hospital => DomainConfig {
                path_name: "hospital",
                default_limit: 10,
                max_limit: 50,
                enable_fuzzy: true,
                use_ngram: true,
                boosts: QueryBoosts {
                    exact_name: 10.0,
                    canonical_name: 4.0,
                    aliases: 3.0,
                    search_text: 1.0,
                },
            },
            Self::InsurerHospital => DomainConfig {
                path_name: "insurer_hospital",
                default_limit: 10,
                max_limit: 100,
                enable_fuzzy: true,
                use_ngram: true,
                boosts: QueryBoosts {
                    exact_name: 10.0,
                    canonical_name: 4.0,
                    aliases: 3.0,
                    search_text: 1.0,
                },
            },
            Self::Drug => DomainConfig {
                path_name: "drug",
                default_limit: 10,
                max_limit: 50,
                enable_fuzzy: false,
                use_ngram: true,
                boosts: QueryBoosts {
                    exact_name: 10.0,
                    canonical_name: 4.0,
                    aliases: 3.0,
                    search_text: 1.0,
                },
            },
            Self::Consumable => DomainConfig {
                path_name: "consumable",
                default_limit: 10,
                max_limit: 50,
                enable_fuzzy: false,
                use_ngram: true,
                boosts: QueryBoosts {
                    exact_name: 10.0,
                    canonical_name: 4.0,
                    aliases: 3.0,
                    search_text: 1.0,
                },
            },
        }
    }
}

impl fmt::Display for SearchDomain {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for SearchDomain {
    type Err = anyhow::Error;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.trim().to_ascii_lowercase().as_str() {
            "hospital" => Ok(Self::Hospital),
            "insurer-hospital" | "insurer_hospital" => Ok(Self::InsurerHospital),
            "drug" => Ok(Self::Drug),
            "consumable" => Ok(Self::Consumable),
            other => Err(anyhow!("unsupported search domain: {other}")),
        }
    }
}
