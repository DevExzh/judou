// crates/judou-core/src/pinyin/syllable.rs

use core::borrow::Borrow;
use core::fmt;
use core::ops::Deref;
use std::borrow::Cow;

/// A pinyin syllable that may borrow from `&'static DictData::syllables`
/// or own a transformed `String`.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(transparent))]
pub struct PinyinSyllable<'a>(Cow<'a, str>);

impl<'a> PinyinSyllable<'a> {
    pub fn as_str(&self) -> &str {
        &self.0
    }
    pub fn into_owned(self) -> String {
        self.0.into_owned()
    }
    pub fn into_cow(self) -> Cow<'a, str> {
        self.0
    }
    pub(crate) fn borrowed(s: &'a str) -> Self {
        Self(Cow::Borrowed(s))
    }
    pub(crate) fn owned(s: String) -> Self {
        Self(Cow::Owned(s))
    }
    #[cfg(test)]
    pub(crate) fn is_borrowed(&self) -> bool {
        matches!(self.0, Cow::Borrowed(_))
    }
}

impl<'a> Deref for PinyinSyllable<'a> {
    type Target = str;
    fn deref(&self) -> &str {
        &self.0
    }
}
impl<'a> AsRef<str> for PinyinSyllable<'a> {
    fn as_ref(&self) -> &str {
        &self.0
    }
}
impl<'a> Borrow<str> for PinyinSyllable<'a> {
    fn borrow(&self) -> &str {
        &self.0
    }
}
impl<'a> fmt::Display for PinyinSyllable<'a> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}
impl<'a> PartialEq for PinyinSyllable<'a> {
    fn eq(&self, o: &Self) -> bool {
        self.0 == o.0
    }
}
impl<'a> Eq for PinyinSyllable<'a> {}
impl<'a> core::hash::Hash for PinyinSyllable<'a> {
    fn hash<H: core::hash::Hasher>(&self, s: &mut H) {
        self.0.hash(s)
    }
}
impl<'a> PartialEq<str> for PinyinSyllable<'a> {
    fn eq(&self, o: &str) -> bool {
        self.as_str() == o
    }
}
impl<'a> PartialEq<&str> for PinyinSyllable<'a> {
    fn eq(&self, o: &&str) -> bool {
        self.as_str() == *o
    }
}
impl From<String> for PinyinSyllable<'static> {
    fn from(s: String) -> Self {
        Self(Cow::Owned(s))
    }
}
impl From<&'static str> for PinyinSyllable<'static> {
    fn from(s: &'static str) -> Self {
        Self(Cow::Borrowed(s))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn borrowed_vs_owned() {
        let b = PinyinSyllable::borrowed("zhōng");
        let o = PinyinSyllable::owned(String::from("zhōng"));
        assert!(b.is_borrowed());
        assert!(!o.is_borrowed());
        assert_eq!(b, o);
        assert_eq!(b.as_str(), "zhōng");
        assert_eq!(format!("{b}"), "zhōng");
    }
    #[test]
    fn deref_and_partial_eq_str() {
        let s = PinyinSyllable::borrowed("nǐ");
        assert_eq!(&*s, "nǐ");
        assert_eq!(s, "nǐ");
        assert_eq!(s.len(), "nǐ".len());
    }
    #[test]
    fn into_owned_and_into_cow() {
        let s = PinyinSyllable::borrowed("hǎo");
        assert_eq!(s.clone().into_owned(), "hǎo");
        match PinyinSyllable::borrowed("hǎo").into_cow() {
            Cow::Borrowed(x) => assert_eq!(x, "hǎo"),
            _ => panic!(),
        }
    }
}
