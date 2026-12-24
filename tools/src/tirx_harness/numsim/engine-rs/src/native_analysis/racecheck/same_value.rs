//! Unordered plain writes that store the same bytes.
//!
//! PTX calls two unordered writes of one address a race whatever they store.
//! Kernels rely on such writes when every writer stores the same value: any
//! order leaves the same bytes. Racecheck notes them and refuses the pair only
//! when the bytes differ or are not known.
//!
//! The argument needs every read of those bytes to be ordered with every write
//! of them, so read/write pairs stay errors. The shadows drop a read once a
//! later write covers it, which was safe while an unordered second write was
//! itself an error. A launch that noted a same-value write where a read may
//! have been dropped is therefore run again with
//! [`SameValueLog::keep_superseded_reads`], and that run decides.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

use crate::race_shadow::PhysicalRaceFinding;
use crate::{PhysicalAccessSpace, StaticOpId};

/// Unordered same-value writes of one pair of source instructions.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SameValueWrites {
    example: PhysicalRaceFinding,
    comparisons: u64,
    dropped_read: bool,
}

impl SameValueWrites {
    /// The first pair in report order.
    pub const fn example(&self) -> &PhysicalRaceFinding {
        &self.example
    }

    /// How many comparisons found equal bytes. One pair of accesses may be
    /// compared more than once.
    pub const fn comparisons(&self) -> u64 {
        self.comparisons
    }

    /// Whether a read of the bytes may have been dropped before a comparison.
    pub(crate) const fn dropped_read(&self) -> bool {
        self.dropped_read
    }
}

/// Space, the two source instructions, and whether one warp ran both.
type SameValueSite = (PhysicalAccessSpace, StaticOpId, StaticOpId, bool);

/// The same-value writes of one launch, one entry per source pair.
#[derive(Debug, Default)]
pub(crate) struct SameValueLog {
    keep_superseded_reads: AtomicBool,
    sites: Mutex<BTreeMap<SameValueSite, SameValueWrites>>,
}

impl SameValueLog {
    pub(crate) fn set_keep_superseded_reads(&self, keep: bool) {
        self.keep_superseded_reads.store(keep, Ordering::Relaxed);
    }

    pub(crate) fn keep_superseded_reads(&self) -> bool {
        self.keep_superseded_reads.load(Ordering::Relaxed)
    }

    pub(crate) fn note(&self, pair: PhysicalRaceFinding, dropped_read: bool) {
        let (prior, current) = (pair.prior().operation(), pair.current().operation());
        let (first, second) = (prior.source_op_id(), current.source_op_id());
        let site = (
            pair.current().space(),
            first.min(second),
            first.max(second),
            prior.global_warp_id() == current.global_warp_id(),
        );
        let mut sites = self
            .sites
            .lock()
            .expect("racecheck same-value log was poisoned");
        match sites.entry(site) {
            std::collections::btree_map::Entry::Vacant(entry) => {
                entry.insert(SameValueWrites {
                    example: pair,
                    comparisons: 1,
                    dropped_read,
                });
            }
            std::collections::btree_map::Entry::Occupied(mut entry) => {
                let known = entry.get_mut();
                known.comparisons = known.comparisons.saturating_add(1);
                known.dropped_read |= dropped_read;
                if pair < known.example {
                    known.example = pair;
                }
            }
        }
    }

    pub(crate) fn writes(&self) -> Vec<SameValueWrites> {
        self.sites
            .lock()
            .expect("racecheck same-value log was poisoned")
            .values()
            .cloned()
            .collect()
    }
}
