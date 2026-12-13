#![allow(dead_code)] // Stubs — remove as modules get implemented
#![allow(
    clippy::missing_errors_doc,
    clippy::missing_panics_doc,
    clippy::must_use_candidate,
    clippy::module_name_repetitions,
    clippy::doc_markdown,
    clippy::cast_possible_truncation
)]

pub mod api;
pub mod cli;
pub mod config;
pub mod download;
pub mod error;
pub mod model;
pub mod process;

/// Test-only helpers shared across unit-test modules.
#[cfg(test)]
pub(crate) mod test_support {
    use std::sync::{Mutex, MutexGuard};

    /// Tests read and mutate process environment variables, which is global
    /// state. Serializing those tests keeps `Config::from_env()` deterministic
    /// regardless of how many tests the harness runs in parallel.
    static ENV_LOCK: Mutex<()> = Mutex::new(());

    pub fn lock_env() -> MutexGuard<'static, ()> {
        ENV_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}
