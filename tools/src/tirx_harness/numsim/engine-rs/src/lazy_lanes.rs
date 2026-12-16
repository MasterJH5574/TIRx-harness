//! Per-lane state of a warp that most warps never use.
//!
//! The launch keeps some protocol state per lane for every warp from its
//! start: async-group FIFOs and tcgen05 pending work. A 1,048,576-CTA launch
//! of 8,388,608 warps held about 9 KB of empty state per warp, 75 GB in all,
//! though its kernel issued no async copy and no tcgen05 work. `LazyLanes`
//! holds no lanes until one is written; until then every lane reads as the
//! empty state, which is what the eager array held.

use std::ops::{Index, IndexMut};

use crate::WARP_SIZE;

/// A lane state with a shared, immutable empty value.
pub(crate) trait EmptyLane: Default + 'static {
    fn empty() -> &'static Self;
}

#[derive(Clone, Debug)]
pub(crate) struct LazyLanes<T>(Option<Box<[T; WARP_SIZE]>>);

impl<T> Default for LazyLanes<T> {
    fn default() -> Self {
        Self(None)
    }
}

impl<T: EmptyLane> LazyLanes<T> {
    pub(crate) fn iter(&self) -> impl Iterator<Item = &T> {
        (0..WARP_SIZE).map(move |lane| &self[lane])
    }
}

impl<T: EmptyLane> Index<usize> for LazyLanes<T> {
    type Output = T;

    fn index(&self, lane: usize) -> &T {
        match &self.0 {
            Some(lanes) => &lanes[lane],
            None => {
                assert!(lane < WARP_SIZE, "lane {lane} is outside the warp");
                T::empty()
            }
        }
    }
}

impl<T: EmptyLane> IndexMut<usize> for LazyLanes<T> {
    fn index_mut(&mut self, lane: usize) -> &mut T {
        &mut self
            .0
            .get_or_insert_with(|| Box::new(std::array::from_fn(|_| T::default())))[lane]
    }
}

impl<'a, T: EmptyLane> IntoIterator for &'a LazyLanes<T> {
    type Item = &'a T;
    type IntoIter = Box<dyn Iterator<Item = &'a T> + 'a>;

    fn into_iter(self) -> Self::IntoIter {
        Box::new(self.iter())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug, Default, PartialEq)]
    struct Count(u32);

    static EMPTY: Count = Count(0);

    impl EmptyLane for Count {
        fn empty() -> &'static Self {
            &EMPTY
        }
    }

    #[test]
    fn lanes_read_empty_until_written_and_then_hold_their_own_state() {
        let mut lanes = LazyLanes::<Count>::default();
        assert!(lanes.0.is_none());
        assert_eq!(lanes[31], Count(0));
        assert!(lanes.iter().all(|lane| *lane == Count(0)));
        lanes[3].0 = 7;
        assert_eq!((lanes[3].0, lanes[4].0), (7, 0));
        assert_eq!((&lanes).into_iter().map(|lane| lane.0).sum::<u32>(), 7);
    }

    #[test]
    #[should_panic(expected = "outside the warp")]
    fn reading_past_the_warp_fails_as_the_array_did() {
        let lanes = LazyLanes::<Count>::default();
        let _ = &lanes[WARP_SIZE];
    }
}
