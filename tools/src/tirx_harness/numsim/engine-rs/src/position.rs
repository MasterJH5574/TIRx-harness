//! What a launch is doing, for a caller that may stop the process.
//!
//! A check that is killed cannot say where it was. If `NUMSIM_POSITION_FILE` names a
//! file, the engine keeps in it, up to a quarter of a second old, the last operation
//! or loop iteration that each worker began: one line of JSON at offset 0, `{"on":
//! [[source_op_id, [[loop_site_id, iteration], ..]], ..]}`, the loops from the outside
//! in. A launch that has ended leaves `{"ended":true}`. `numsim/position.py` has the
//! rest of the file and the source lines of the ids.
//!
//! These are places, not causes: the last thing a worker began, which it may have
//! finished since.

use std::cell::Cell;
use std::fmt::Write;
use std::fs::{File, OpenOptions};
use std::os::unix::fs::FileExt;
use std::sync::atomic::{fence, AtomicU64, Ordering};
use std::sync::OnceLock;
use std::time::Instant;

use crate::operation::LoopFrame;

const FILE_ENV: &str = "NUMSIM_POSITION_FILE";
/// The engine's part of the file; `position.py` keeps its own parts behind it.
const FILE_BYTES: usize = 8192;
const WORKERS: usize = 32;
/// The innermost loops of a place that are kept.
const LOOPS: usize = 4;
const WRITE_MILLISECONDS: u64 = 250;
/// A worker looks at the clock once in so many records.
const RECORDS_PER_LOOK: u64 = 256;

/// One worker's last place. `version` is odd while the worker writes it and 0 if there
/// is none.
#[repr(align(128))]
struct Place {
    version: AtomicU64,
    operation: AtomicU64,
    depth: AtomicU64,
    loops: [[AtomicU64; 2]; LOOPS],
}

impl Place {
    const NONE: Self = Self {
        version: AtomicU64::new(0),
        operation: AtomicU64::new(0),
        depth: AtomicU64::new(0),
        loops: [const { [const { AtomicU64::new(0) }; 2] }; LOOPS],
    };

    /// Only the worker that owns the place calls this.
    fn set(&self, operation: u64, frames: &[LoopFrame]) -> u64 {
        let version = self.version.load(Ordering::Relaxed);
        self.version.store(version + 1, Ordering::Relaxed);
        fence(Ordering::Release);
        self.operation.store(operation, Ordering::Relaxed);
        let kept = &frames[frames.len().saturating_sub(LOOPS)..];
        self.depth.store(kept.len() as u64, Ordering::Relaxed);
        for (slot, frame) in self.loops.iter().zip(kept) {
            slot[0].store(frame.loop_site_id().get(), Ordering::Relaxed);
            slot[1].store(frame.iteration_ordinal(), Ordering::Relaxed);
        }
        self.version.store(version + 2, Ordering::Release);
        version + 2
    }

    /// The place as JSON, or `None` if there is none or its worker keeps changing it.
    fn json(&self) -> Option<String> {
        for _ in 0..8 {
            let version = self.version.load(Ordering::Acquire);
            if version == 0 {
                return None;
            }
            if version % 2 == 1 {
                std::hint::spin_loop();
                continue;
            }
            let mut text = format!("[{},[", self.operation.load(Ordering::Relaxed));
            let depth = (self.depth.load(Ordering::Relaxed) as usize).min(LOOPS);
            for (index, slot) in self.loops[..depth].iter().enumerate() {
                let [site, iteration] = [0, 1].map(|part| slot[part].load(Ordering::Relaxed));
                let comma = if index == 0 { "" } else { "," };
                let _ = write!(text, "{comma}[{site},{iteration}]");
            }
            text.push_str("]]");
            fence(Ordering::Acquire);
            if self.version.load(Ordering::Relaxed) == version {
                return Some(text);
            }
        }
        None
    }
}

static PLACES: [Place; WORKERS] = [const { Place::NONE }; WORKERS];
/// When the file was last written, in milliseconds since [`start`].
static WRITTEN: AtomicU64 = AtomicU64::new(0);

thread_local! {
    /// The place of this worker thread; `WORKERS` for a thread that keeps none.
    static WORKER: Cell<usize> = const { Cell::new(WORKERS) };
}

fn file() -> Option<&'static File> {
    static FILE: OnceLock<Option<File>> = OnceLock::new();
    FILE.get_or_init(|| {
        let name = std::env::var_os(FILE_ENV)?;
        OpenOptions::new().write(true).open(name).ok()
    })
    .as_ref()
}

fn milliseconds() -> u64 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_millis() as u64
}

fn write_places(file: &File) {
    let mut text = String::from("{\"on\":[");
    for place in PLACES.iter().filter_map(Place::json) {
        if text.len() + place.len() + 4 > FILE_BYTES {
            break;
        }
        if !text.ends_with('[') {
            text.push(',');
        }
        text.push_str(&place);
    }
    text.push_str("]}\n");
    // Nobody waits for the file, and a check never fails for it.
    let _ = file.write_all_at(text.as_bytes(), 0);
}

/// Record that the calling worker begins `operation` inside `frames`.
#[inline]
pub(crate) fn record(operation: u64, frames: &[LoopFrame]) {
    if let Some(place) = PLACES.get(WORKER.get()) {
        let version = place.set(operation, frames);
        if version % (2 * RECORDS_PER_LOOK) == 0 {
            write_if_due();
        }
    }
}

#[cold]
fn write_if_due() {
    let (now, last) = (milliseconds(), WRITTEN.load(Ordering::Relaxed));
    if now < last + WRITE_MILLISECONDS {
        return;
    }
    let claimed = WRITTEN.compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed);
    if let (Ok(_), Some(file)) = (claimed, file()) {
        write_places(file);
    }
}

/// The calling thread is this worker of the launch from here on.
pub(crate) fn enter_worker(worker_id: usize) {
    if worker_id < WORKERS && file().is_some() {
        WORKER.set(worker_id);
    }
}

/// The calling worker has no warp left to run, so it is nowhere.
pub(crate) fn leave() {
    if let Some(place) = PLACES.get(WORKER.get()) {
        place.version.store(0, Ordering::Release);
    }
}

/// A launch that runs, from its first worker to its last.
pub(crate) struct Launch(Option<&'static File>);

impl Launch {
    pub(crate) fn begin() -> Self {
        let file = file();
        if let Some(file) = file {
            for place in &PLACES {
                place.version.store(0, Ordering::Relaxed);
            }
            WRITTEN.store(milliseconds(), Ordering::Relaxed);
            write_places(file);
        }
        Self(file)
    }
}

impl Drop for Launch {
    fn drop(&mut self) {
        if let Some(file) = self.0 {
            let _ = file.write_all_at(b"{\"ended\":true}\n", 0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::StaticOpId;

    fn frames(count: u64) -> Vec<LoopFrame> {
        (0..count)
            .map(|index| LoopFrame::new(StaticOpId::new(10 + index), index))
            .collect()
    }

    #[test]
    fn a_place_names_its_operation_and_innermost_loops() {
        let place = Place::NONE;
        assert_eq!(place.json(), None);
        place.set(7, &[]);
        assert_eq!(place.json().unwrap(), "[7,[]]");
        place.set(8, &frames(2));
        assert_eq!(place.json().unwrap(), "[8,[[10,0],[11,1]]]");
        place.set(9, &frames(6));
        assert_eq!(place.json().unwrap(), "[9,[[12,2],[13,3],[14,4],[15,5]]]");
    }

    #[test]
    fn a_reader_never_sees_two_places_mixed() {
        let place = Place::NONE;
        place.set(0, &[LoopFrame::new(StaticOpId::new(0), 0)]);
        std::thread::scope(|scope| {
            let writer = scope.spawn(|| {
                for value in 0..200_000 {
                    place.set(value, &[LoopFrame::new(StaticOpId::new(value), value)]);
                }
            });
            while !writer.is_finished() {
                if let Some(text) = place.json() {
                    let numbers = text
                        .split(|c: char| !c.is_ascii_digit())
                        .filter(|part| !part.is_empty())
                        .collect::<Vec<_>>();
                    assert!(numbers.iter().all(|number| *number == numbers[0]), "{text}");
                }
            }
        });
    }

    #[test]
    fn a_thread_that_is_no_worker_records_nothing() {
        record(1, &[]);
        assert!(PLACES.iter().all(|place| place.json().is_none()));
    }
}
