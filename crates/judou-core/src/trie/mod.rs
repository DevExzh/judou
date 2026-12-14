pub mod build;
mod format;
pub mod lookup;

// Re-export primary types for ergonomic imports:
//   use crate::trie::{DATrie, TrieError, CommonPrefixIter};
pub use lookup::{CommonPrefixIter, DATrie, TrieError};
