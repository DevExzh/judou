//! Tone-sandhi lookup map keyed by syllable index.
//!
//! Exposes [`sandhi_map`], a lazily-initialised `HashMap<u16, u16>` that
//! maps a source tone-marked syllable index to its canonical sandhi
//! target. Currently seeds the two "before 4th tone" pairs from the
//! static syllable list:
//!
//! * `bù` → `bú`
//! * `yī` → `yí`
//!
//! # Caveats
//!
//! * `yī` has a second target, `yì`, used before 1st/2nd/3rd tones. A
//!   `HashMap<u16, u16>` cannot express multiple outputs per key, so
//!   that alternate is resolved directly by `apply_tone_sandhi`
//!   consulting `DictData::syllable_tones()` on the following syllable
//!   — not via this map.
//!
//! * The A不A / A一A neutral-tone patterns produce plain `"bu"` /
//!   `"yi"` strings which are not present in the tone-marked syllable
//!   table; they therefore cannot be represented as a `u16 -> u16`
//!   entry and remain outside this map (handled as owned-`String`
//!   output by the sandhi pass).
//!
//! Introduced in Task 13 of the v0.3.0 pinyin rework. Task 14 wires
//! this into a replacement `apply_tone_sandhi`.

use std::collections::HashMap;
use std::sync::OnceLock;

use crate::dict::DictData;

/// Return the sandhi map, building it on first call.
///
/// Keys are syllable indices into `DictData::global().syllables()`;
/// values are the corresponding sandhi-target syllable indices.
#[allow(dead_code)] // Task 14 wires the first caller.
pub(super) fn sandhi_map() -> &'static HashMap<u16, u16> {
    static SANDHI_MAP: OnceLock<HashMap<u16, u16>> = OnceLock::new();
    SANDHI_MAP.get_or_init(build_sandhi_map)
}

fn build_sandhi_map() -> HashMap<u16, u16> {
    let syllables = DictData::global().syllables();

    let index_of = |target: &str| -> u16 {
        syllables
            .iter()
            .position(|s| s == target)
            .unwrap_or_else(|| {
                panic!("sandhi seed syllable {target:?} missing from syllable table")
            }) as u16
    };

    let mut map = HashMap::with_capacity(2);
    map.insert(index_of("bù"), index_of("bú"));
    map.insert(index_of("yī"), index_of("yí"));
    map
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bu_flips_to_bu2_before_4th_tone() {
        let map = sandhi_map();
        let d = DictData::global();
        let bu4 = d.syllables().iter().position(|s| *s == "bù").unwrap() as u16;
        let bu2 = d.syllables().iter().position(|s| *s == "bú").unwrap() as u16;
        assert_eq!(map.get(&bu4), Some(&bu2));
    }

    #[test]
    fn yi_flips_to_yi2_before_4th_tone() {
        let map = sandhi_map();
        let d = DictData::global();
        let yi1 = d.syllables().iter().position(|s| *s == "yī").unwrap() as u16;
        let yi2 = d.syllables().iter().position(|s| *s == "yí").unwrap() as u16;
        assert_eq!(map.get(&yi1), Some(&yi2));
    }
}
