use ahash::AHashSet;
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::lookup_key::PathItemString;

/// How many keys are kept (and searched linearly) on the stack before switching to a hash set.
const INLINE_KEYS: usize = 16;

/// The set of input keys consumed by field / parameter lookups during one validation -- the (first) keys of the
/// lookup paths the fields were found under, i.e. strings of the schema -- used to tell the extra keys apart
/// afterwards. The usual handful of keys lives on the stack; only larger schemas use a hash set.
pub(crate) enum UsedKeys<'a> {
    Inline {
        /// (the first `len` are `Some`)
        keys: [Option<&'a PathItemString>; INLINE_KEYS],
        len: usize,
    },
    Set(AHashSet<&'a str>),
}

/// The keys of an `Inline` set.
#[inline]
fn inline_keys<'k, 'a>(
    keys: &'k [Option<&'a PathItemString>; INLINE_KEYS],
    len: usize,
) -> impl Iterator<Item = &'a PathItemString> + use<'k, 'a> {
    keys[..len].iter().flatten().copied()
}

impl<'a> UsedKeys<'a> {
    /// A set for up to `capacity` keys (more still work, they just move to the hash set).
    #[inline]
    pub fn with_capacity(capacity: usize) -> Self {
        if capacity <= INLINE_KEYS {
            Self::Inline {
                keys: [None; INLINE_KEYS],
                len: 0,
            }
        } else {
            Self::Set(AHashSet::with_capacity(capacity))
        }
    }

    /// Records the (first) key of the lookup path a field / parameter was found under.
    #[inline]
    pub fn insert(&mut self, item: &'a PathItemString) {
        let key: &'a str = &item.0;
        match self {
            Self::Inline { keys, len } => {
                if inline_keys(keys, *len).any(|k| *k.0 == *key) {
                    return;
                }
                if *len < INLINE_KEYS {
                    keys[*len] = Some(item);
                    *len += 1;
                } else {
                    let mut set: AHashSet<&'a str> = AHashSet::with_capacity(INLINE_KEYS * 2);
                    set.extend(inline_keys(keys, *len).map(|k| -> &'a str { &k.0 }));
                    set.insert(key);
                    *self = Self::Set(set);
                }
            }
            Self::Set(keys) => {
                keys.insert(key);
            }
        }
    }

    #[inline]
    pub fn contains(&self, key: &str) -> bool {
        match self {
            Self::Inline { keys, len } => inline_keys(keys, *len).any(|k| *k.0 == *key),
            Self::Set(keys) => keys.contains(key),
        }
    }

    /// Whether every key of `dict` -- as it is *now* -- is an exact `str` equal to one of these keys, i.e. whether
    /// the pass over the input telling the extra items apart (an iteration of that dict skipping the exact-`str` keys
    /// that this `contains()`) would find none, established the way that pass does it minus everything else it does:
    /// a scan of the entries comparing each key with the consumed ones, by identity first (interned names on both
    /// sides, the norm), by UTF-8 contents otherwise. `false` as soon as that isn't certain: some other key, a key
    /// that isn't exactly a `str` (whose comparison could involve code of its own), or one without a UTF-8 form (an
    /// error for that pass to run into). No user code runs here.
    pub fn cover(&self, dict: &Bound<'_, PyDict>) -> bool {
        if dict.len() > self.len() {
            // (more keys than were consumed, all different strings if they are exact ones: some wasn't)
            return false;
        }
        // SAFETY: `PyDict_Next` over a dict that isn't mutated meanwhile (nothing else runs; locked under
        // free-threading), looking at the type and contents of the borrowed keys
        pyo3::sync::critical_section::with_critical_section(dict.as_any(), || unsafe {
            let mut pos: ffi::Py_ssize_t = 0;
            let mut key: *mut ffi::PyObject = std::ptr::null_mut();
            let mut value: *mut ffi::PyObject = std::ptr::null_mut();
            while ffi::PyDict_Next(dict.as_ptr(), &raw mut pos, &raw mut key, &raw mut value) != 0 {
                if ffi::PyUnicode_CheckExact(key) == 0 {
                    return false;
                }
                if let Self::Inline { keys, len } = self
                    && inline_keys(keys, *len).any(|k| k.0.as_py_str().as_ptr() == key)
                {
                    continue;
                }
                let mut size: ffi::Py_ssize_t = 0;
                let data = ffi::PyUnicode_AsUTF8AndSize(key, &raw mut size);
                if data.is_null() {
                    ffi::PyErr_Clear();
                    return false;
                }
                let utf8 = std::slice::from_raw_parts(data.cast::<u8>(), size as usize);
                // SAFETY: `PyUnicode_AsUTF8AndSize` gives valid UTF-8
                if !self.contains(std::str::from_utf8_unchecked(utf8)) {
                    return false;
                }
            }
            true
        })
    }

    #[inline]
    pub fn len(&self) -> usize {
        match self {
            Self::Inline { len, .. } => *len,
            Self::Set(keys) => keys.len(),
        }
    }
}
