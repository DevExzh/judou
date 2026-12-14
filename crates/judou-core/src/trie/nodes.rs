//! Zero-copy version 2 lookups. The builder guarantees the row layout,
//! but all offsets are bounds checked even for caller-provided blobs.

use super::super::format::*;
use super::CommonPrefixIter;

pub(super) type Cell = [u8; CELL_SIZE];

pub(super) struct Nodes<'a>(pub(super) &'a [Cell]);

#[inline(always)]
fn meta(cell: &Cell) -> u32 {
    u32::from_le_bytes(cell[..4].try_into().unwrap())
}

impl<'a> Nodes<'a> {
    #[inline(always)]
    fn value(&self, cell: &'a Cell) -> Option<&'a [u8]> {
        if meta(cell) & TERMINAL == 0 {
            return None;
        }
        if meta(cell) & LEAF != 0 {
            return Some(&cell[4..]);
        }
        let base = u32::from_le_bytes(cell[4..].try_into().unwrap()) as usize;
        Some(&self.0.get(base.checked_sub(1)?)?[4..])
    }

    #[inline(always)]
    fn label(input: &[u8], pos: &mut usize, m: u32) -> Option<u32> {
        let first = input[*pos];
        let label = if (0xe4..=0xe9).contains(&first) && m & BYTE == 0 {
            let [_, b, c, ..] = input[*pos..] else {
                return None;
            };
            if (b & 0xc0) != 0x80 || (c & 0xc0) != 0x80 {
                return None;
            }
            *pos += 3;
            cjk_label(first, b, c)
        } else {
            *pos += 1;
            first as u32
        };
        Some(label)
    }

    #[inline(always)]
    fn step(&self, node: &Cell, input: &[u8], pos: &mut usize) -> Option<usize> {
        let m = meta(node);
        let base = u32::from_le_bytes(node[4..].try_into().unwrap()) as usize;
        if base == 0 || m & LEAF != 0 {
            return None;
        }
        let first = input[*pos];
        // Preserve the v1 virtual NUL edge for exact and prefix iteration.
        if first == 0 && m & TERMINAL != 0 {
            *pos += 1;
            return (base - 1 < self.0.len()).then_some(base - 1);
        }
        let label = Self::label(input, pos, m)?;
        self.probe(base, m, label)
    }

    #[inline(always)]
    fn probe(&self, base: usize, m: u32, label: u32) -> Option<usize> {
        let offset = bucket(label, m);
        // A row owns all its slots. A mismatched label only requires
        // another probe if insertion displaced a sibling past this slot.
        let mut idx = base.checked_add(offset)?;
        loop {
            let next = meta(self.0.get(idx)?);
            if next & 0xffff == label {
                return Some(idx);
            }
            if next & MORE == 0 {
                return None;
            }
            idx += 1;
        }
    }

    #[inline(always)]
    pub(super) fn exact(&self, input: &[u8]) -> Option<&'a [u8]> {
        let mut pos = 0;
        let mut state = 0;
        while pos < input.len() {
            state = self.step(&self.0[state], input, &mut pos)?;
        }
        self.value(&self.0[state])
    }

    #[inline(always)]
    pub(super) fn longest(&self, input: &[u8]) -> Option<(usize, &'a [u8])> {
        let mut pos = 0;
        let mut state = 0;
        let mut last = None;
        loop {
            let node = &self.0[state];
            if meta(node) & TERMINAL != 0 {
                last = Some((pos, node));
            }
            if pos == input.len() || input[pos] == 0 {
                break;
            }
            let Some(next) = self.step(node, input, &mut pos) else {
                break;
            };
            state = next;
        }
        let (end, node) = last?;
        Some((end, self.value(node)?))
    }

    #[inline(always)]
    pub(super) fn longest_cjk(&self, cps: impl Iterator<Item = u32>) -> Option<(usize, &'a [u8])> {
        let mut node = &self.0[0];
        let mut last = None;
        for (i, cp) in cps.enumerate() {
            if !(0x4000..0xa000).contains(&cp) {
                break;
            }
            let label = cp - 0x4000 + 256;
            let base = u32::from_le_bytes(node[4..].try_into().unwrap()) as usize;
            let Some(next) = self.probe(base, meta(node), label) else {
                break;
            };
            node = &self.0[next];
            if meta(node) & TERMINAL != 0 {
                last = Some((i + 1, node));
                if meta(node) & LEAF != 0 {
                    break;
                }
            }
        }
        let (end, node) = last?;
        Some((end, self.value(node)?))
    }

    #[inline(always)]
    pub(super) fn next(&self, it: &mut CommonPrefixIter<'a, '_>) -> Option<(usize, &'a [u8])> {
        if it.done || it.pos == it.input.len() {
            return None;
        }
        // The segmentation root has base 1, no flags, and a direct
        // row. Its first probe needs neither masking nor a collision
        // loop. Compare both words, leaving other roots to step().
        const DIRECT_SHIFT: u32 = 16 - LABEL_COUNT.next_power_of_two().trailing_zeros();
        const DIRECT_ROOT: u64 = (1 << 32) | ((DIRECT_SHIFT as u64) << SHIFT);
        if it.pos == 0 && u64::from_le_bytes(self.0[0]) == DIRECT_ROOT {
            // A missing or incomplete first label exhausts the iterator.
            it.done = true;
            let label = Self::label(it.input, &mut it.pos, 0)?;
            let next = 1 + label as usize;
            let cell = self.0.get(next)?;
            if meta(cell) & 0xffff != label {
                return None;
            }
            it.done = false;
            it.state = next;
            if let Some(v) = self.value(cell) {
                return Some((it.pos, v));
            }
        }
        while it.pos < it.input.len() {
            let Some(next) = self.step(&self.0[it.state], it.input, &mut it.pos) else {
                it.done = true;
                return None;
            };
            it.state = next;
            if let Some(v) = self.value(&self.0[next]) {
                return Some((it.pos, v));
            }
        }
        None
    }
}
