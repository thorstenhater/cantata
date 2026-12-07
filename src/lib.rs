pub use std::collections::BTreeMap as Map;
pub use std::collections::BTreeSet as Set;

pub mod err;
pub mod fit;
pub mod r#gen;
pub mod nml;
pub mod raw;
pub mod sim;
pub mod sup;

/// The link-hint rules `build.rs` runs, included there by path and unit-tested here.
///
/// Test-only in this tree: `build.rs` compiles the same file for real, so a non-test build
/// type-checks it without carrying an unused module into the library's public surface.
/// Named `hdf5_link`, not `hdf5`, because `sim.rs` aliases the dependency as `hdf5`.
#[cfg(test)]
mod hdf5_link;
