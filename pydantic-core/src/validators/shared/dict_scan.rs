//! Matching the items of an exact `dict` input to the fields of a model / typed dict in one pass over the dict.
//!
//! The field loops of `ModelFieldsValidator` / `TypedDictValidator` look every field up in the input along its
//! lookup paths (`LookupPathCollection::lookup_in()`): for an exact `dict` whose keys are exact strings and fields
//! whose paths are all plain keys, that's one `dict` lookup per path tried -- hashing aside, a probe of the input's
//! table and, for a hit, a comparison of the two (distinct but equal) key strings -- most of which miss for the
//! usual model with many optional fields and an input giving a few of them.
//!
//! `DictScan` turns that around: an open-addressing table of all the plain keys the fields can be looked up by,
//! keyed by the strings' own (cached) hashes, against which the input dict is run once with `PyDict_Next()`. Each
//! input key selects the fields it is a path of, subject to the lookup type and to the same precedence between the
//! paths of a field as the sequential lookups (aliases in order, then the name); keys matching nothing are left to
//! the extras handling, which is unchanged. The outcome for every field -- found under which path with which value,
//! or not found -- is by construction that of `lookup_in()` on the same dict, as long as nothing can modify the dict
//! between the scan and the use of a field's outcome: the callers only scan for *inert* validators (no user code
//! runs while the fields get validated), and take strong references to the values found.
//!
//! Anything else -- a key that isn't an exact `str`, a string without a cached hash -- makes the scan give up before
//! it has had any effect, for the caller to fall back to the sequential lookups.
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyString};
use smallvec::SmallVec;

use crate::lookup_key::{LookupPath, LookupPathCollection, LookupType};

/// Which lookup path of a field a key is.
#[derive(Debug, Clone, Copy)]
pub enum PathRef {
    /// `by_alias[index]`
    Alias(u16),
    /// `by_name`, of a field having aliases or not, and whether its one alias is the name itself (see
    /// `LookupPathCollection::alias_is_name`)
    Name { has_alias: bool, alias_is_name: bool },
}

impl PathRef {
    /// Whether a lookup of the given type tries this path, and if so with which precedence (lower first) among the
    /// paths of the field -- exactly as `LookupPathCollection::lookup_in()` goes about a plain dict.
    #[inline]
    fn precedence(self, lookup_type: LookupType) -> Option<u32> {
        match self {
            Self::Alias(index) => lookup_type.matches(LookupType::Alias).then_some(u32::from(index)),
            Self::Name {
                has_alias,
                alias_is_name,
            } => (!has_alias
                || (lookup_type.matches(LookupType::Name)
                    && !(lookup_type.matches(LookupType::Alias) && alias_is_name)))
                .then_some(u32::MAX),
        }
    }

    /// The path itself, back from the collection it refers to.
    #[inline]
    pub fn resolve(self, paths: &LookupPathCollection) -> &LookupPath {
        match self {
            Self::Alias(index) => &paths.by_alias[usize::from(index)],
            Self::Name { .. } => &paths.by_name,
        }
    }
}

/// A (field, path) pair some key is the plain key of.
#[derive(Debug, Clone, Copy)]
struct Entry {
    field_index: u32,
    path: PathRef,
}

/// A key of the table: one of the strings the fields are looked up by (borrowed from the `LookupPathCollection`s
/// the table was built from, which the owner keeps alive at least as long as the table), with what's needed to
/// compare input keys to it without calling anything, and the (field, path) pairs it stands for. One cache line,
/// only touched for a key of the same hash (the hashes are apart, see `DictScan::hashes`).
#[repr(align(64))]
struct Slot {
    key: *mut ffi::PyObject,
    /// the code points of the key if they are all ASCII and at most `INLINE_KEY` of them (else `None`: comparisons
    /// go through the objects)
    ascii: Option<(u8, [u8; INLINE_KEY])>,
    entries: SmallVec<[Entry; 2]>,
}

const INLINE_KEY: usize = 22;

/// See the module documentation.
pub struct DictScan {
    /// open addressing, linear probing: the hash of the key of each slot, `EMPTY` for a free one (always at least
    /// one); a small array of its own, so that probing touches little else than one line of it
    hashes: Box<[ffi::Py_hash_t]>,
    /// the slots, meaningful where `hashes` isn't `EMPTY`
    slots: Box<[Slot]>,
    mask: usize,
    field_count: usize,
}

/// The one value never the hash of an object (what hashing returns for an error).
const EMPTY: ffi::Py_hash_t = -1;

/// The number of *optional* fields (the ones a valid input may lack, i.e. the sequential lookups expected to miss)
/// from which a scan is worth its fixed cost -- one `PyDict_Next()` per key and a last one, the result -- over the
/// sequential lookups (whose misses are what it does away with).
pub const MIN_OPTIONAL_FIELDS: usize = 3;

// SAFETY: the raw pointers are borrowed references to immutable `str` objects owned by the structure owning this
// one; they are only dereferenced with the GIL held.
unsafe impl Send for DictScan {}
unsafe impl Sync for DictScan {}

impl std::fmt::Debug for DictScan {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DictScan")
            .field("keys", &self.hashes.iter().filter(|&&h| h != EMPTY).count())
            .field("slots", &self.slots.len())
            .field("mask", &self.mask)
            .field("field_count", &self.field_count)
            .finish()
    }
}

/// A field a scan found: under which path (with its precedence among the paths of the field), with which value (an
/// owned reference).
struct Cell {
    field_index: u32,
    precedence: u32,
    path: PathRef,
    value: *mut ffi::PyObject,
}

/// The outcome of a scan: the fields found, in field order, each with the path it was found under and the value.
/// Filled by `DictScan::scan()` in place (no moves of the inline buffer), consumed by `take()` in field order.
pub struct ScanResult<'py> {
    py: Python<'py>,
    /// sorted by `field_index`, one cell per field found
    found: SmallVec<[Cell; 16]>,
    /// the fields of index < 64 having a cell (sparing `store()` the search for one in the usual case)
    seen: u64,
    /// the next cell `take()` may hand out (all the ones before went)
    cursor: usize,
}

impl<'py> ScanResult<'py> {
    #[inline]
    pub fn new(py: Python<'py>) -> Self {
        Self {
            py,
            found: SmallVec::new(),
            seen: 0,
            cursor: 0,
        }
    }

    /// The outcome for the field at `field_index` -- the path it was found under and the value, if found -- for
    /// fields asked about once each, in increasing index order.
    #[inline]
    pub fn take(&mut self, field_index: usize) -> Option<(PathRef, Bound<'py, PyAny>)> {
        let cell = self.found.get(self.cursor)?;
        if cell.field_index as usize != field_index {
            debug_assert!(cell.field_index as usize > field_index);
            return None;
        }
        self.cursor += 1;
        // SAFETY: an owned reference to a valid object (see `store()`), handed out once (`cursor`)
        Some((cell.path, unsafe { Bound::from_owned_ptr(self.py, cell.value) }))
    }

    /// Records that `field_index` is found under `path` (of that precedence) with `value` (borrowed), unless it is
    /// already known under a path of higher precedence.
    ///
    /// # Safety
    ///
    /// `value` must be a valid object, and the GIL held.
    #[inline]
    unsafe fn store(&mut self, field_index: u32, precedence: u32, path: PathRef, value: *mut ffi::PyObject) {
        let new = field_index >= 64 || self.seen & (1 << field_index) == 0;
        if !new || self.found.last().is_some_and(|last| last.field_index >= field_index) {
            // (either another path of a field already found, or a field coming before some already found: rare)
            self.store_slow(field_index, precedence, path, value);
            return;
        }
        self.seen |= 1 << (field_index & 63);
        // SAFETY: see above
        unsafe { ffi::Py_INCREF(value) };
        self.found.push(Cell {
            field_index,
            precedence,
            path,
            value,
        });
    }

    #[cold]
    #[inline(never)]
    fn store_slow(&mut self, field_index: u32, precedence: u32, path: PathRef, value: *mut ffi::PyObject) {
        match self.found.binary_search_by_key(&field_index, |cell| cell.field_index) {
            Ok(position) => {
                let cell = &mut self.found[position];
                if precedence < cell.precedence {
                    // SAFETY: valid objects (an owned reference replaced by a new one), GIL held
                    unsafe {
                        ffi::Py_INCREF(value);
                        ffi::Py_DECREF(cell.value);
                    }
                    cell.precedence = precedence;
                    cell.path = path;
                    cell.value = value;
                }
            }
            Err(position) => {
                if field_index < 64 {
                    self.seen |= 1 << field_index;
                }
                // SAFETY: as above
                unsafe { ffi::Py_INCREF(value) };
                self.found.insert(
                    position,
                    Cell {
                        field_index,
                        precedence,
                        path,
                        value,
                    },
                );
            }
        }
    }

    /// Drops every reference held and empties the result.
    fn clear(&mut self) {
        for cell in self.found.drain(self.cursor..) {
            // SAFETY: an owned reference (with the GIL held: `self.py`)
            unsafe { ffi::Py_DECREF(cell.value) };
        }
        self.found.clear();
        self.cursor = 0;
        self.seen = 0;
    }
}

impl Drop for ScanResult<'_> {
    fn drop(&mut self) {
        if self.cursor < self.found.len() {
            self.clear();
        }
    }
}

impl DictScan {
    /// The table for fields looked up by the given path collections (in field order), if they qualify: every path a
    /// plain key that is an exact `str`.
    pub fn new<'a>(py: Python<'_>, fields: impl ExactSizeIterator<Item = &'a LookupPathCollection>) -> Option<Self> {
        let field_count = fields.len();
        let mut keyed: Vec<(&'a LookupPath, Entry)> = Vec::with_capacity(2 * field_count);
        for (field_index, paths) in fields.enumerate() {
            let field_index = u32::try_from(field_index).ok()?;
            for (alias_index, path) in paths.by_alias.iter().enumerate() {
                keyed.push((
                    path,
                    Entry {
                        field_index,
                        path: PathRef::Alias(u16::try_from(alias_index).ok()?),
                    },
                ));
            }
            keyed.push((
                &paths.by_name,
                Entry {
                    field_index,
                    path: PathRef::Name {
                        has_alias: !paths.by_alias.is_empty(),
                        alias_is_name: paths.alias_is_name(),
                    },
                },
            ));
        }
        if keyed.iter().any(|(path, _)| !path.rest().is_empty()) {
            return None;
        }
        let size = (2 * keyed.len()).next_power_of_two().max(8);
        let mask = size - 1;
        let mut hashes: Box<[ffi::Py_hash_t]> = vec![EMPTY; size].into();
        let mut slots: Vec<Slot> = (0..size)
            .map(|_| Slot {
                key: std::ptr::null_mut(),
                ascii: None,
                entries: SmallVec::new(),
            })
            .collect();
        for (path, entry) in keyed {
            let key: &Bound<'_, PyString> = path.first_item().0.as_py_str().bind(py);
            if !key.is_exact_instance_of::<PyString>() {
                return None;
            }
            let hash = key.hash().ok()?;
            if hash == EMPTY {
                return None;
            }
            let text: &str = path.first_key();
            #[allow(clippy::cast_sign_loss)]
            let mut index = hash as usize & mask;
            loop {
                if hashes[index] == EMPTY {
                    hashes[index] = hash;
                    let ascii = (text.is_ascii() && text.len() <= INLINE_KEY).then(|| {
                        let mut bytes = [0u8; INLINE_KEY];
                        bytes[..text.len()].copy_from_slice(text.as_bytes());
                        #[allow(clippy::cast_possible_truncation)]
                        (text.len() as u8, bytes)
                    });
                    slots[index] = Slot {
                        key: key.as_ptr(),
                        ascii,
                        entries: SmallVec::from_buf_and_len([entry, entry], 1),
                    };
                    break;
                }
                // SAFETY: a valid `str` (see `Slot::key`)
                if hashes[index] == hash && unsafe { Bound::from_borrowed_ptr(py, slots[index].key) }.eq(key).ok()? {
                    slots[index].entries.push(entry);
                    break;
                }
                index = (index + 1) & mask;
            }
        }
        Some(Self {
            hashes,
            slots: slots.into(),
            mask,
            field_count,
        })
    }

    /// Runs the (exact) `dict` against the table, filling `result` (a fresh one): for each field, the first of its
    /// paths tried by a lookup of the given type that is a key of the dict, with the value. Returns `false` (with
    /// `result` empty, before anything happened) if some key isn't something the sequential lookups can be reproduced
    /// for without calling anything: the caller falls back to them then.
    ///
    /// Nothing but the interpreter's own `str` / `dict` machinery runs (no user code), and the dict isn't modified.
    #[inline]
    pub fn scan<'py>(&self, dict: &Bound<'py, PyDict>, lookup_type: LookupType, result: &mut ScanResult<'py>) -> bool {
        debug_assert!(dict.is_exact_instance_of::<PyDict>() && result.found.is_empty());
        // (nothing to be found in an empty dict: the empty result says it all)
        if dict.is_empty() {
            return true;
        }
        // SAFETY: `PyDict_Next` over an exact dict that nothing modifies meanwhile (only borrowed pointers are looked
        // at, of objects the dict keeps alive; the values retained get their own references), with the GIL held.
        unsafe {
            let mut pos: ffi::Py_ssize_t = 0;
            let mut key: *mut ffi::PyObject = std::ptr::null_mut();
            let mut value: *mut ffi::PyObject = std::ptr::null_mut();
            while ffi::PyDict_Next(dict.as_ptr(), &raw mut pos, &raw mut key, &raw mut value) != 0 {
                if ffi::PyUnicode_CheckExact(key) == 0 {
                    result.clear();
                    return false;
                }
                // (the hash `dict` lookups go by; always computed for a key in a dict, but not relied upon)
                let hash = (*key.cast::<ffi::PyASCIIObject>()).hash;
                if hash == -1 {
                    result.clear();
                    return false;
                }
                #[allow(clippy::cast_sign_loss)]
                let mut index = hash as usize & self.mask;
                // (the probe sequence ends at a free slot: a key matching no field)
                loop {
                    let slot_hash = *self.hashes.get_unchecked(index);
                    if slot_hash == hash {
                        let slot = self.slots.get_unchecked(index);
                        if slot.equals(key) {
                            for entry in &slot.entries {
                                if let Some(precedence) = entry.path.precedence(lookup_type) {
                                    result.store(entry.field_index, precedence, entry.path, value);
                                }
                            }
                            // (equal strings being one and the same key of a dict, no other slot can match)
                            break;
                        }
                    } else if slot_hash == EMPTY {
                        break;
                    }
                    index = (index + 1) & self.mask;
                }
            }
        }
        true
    }
}

impl Slot {
    /// Whether `key` -- an exact `str` with the same hash -- equals the key of this slot: what `dict` lookups
    /// establish for two exact `str` keys past the hash (`unicode_eq()`: same length, kind and code units), minus
    /// the call.
    ///
    /// # Safety
    ///
    /// `key` must be a valid exact `str` object, and the GIL held.
    #[inline]
    unsafe fn equals(&self, key: *mut ffi::PyObject) -> bool {
        if key == self.key {
            return true;
        }
        unsafe {
            match &self.ascii {
                // An ASCII key equals exactly the 1-byte-kind strings of the same code units (a 1-byte string with
                // some Latin-1 code unit differs in that unit; wider kinds hold some code point no ASCII string has).
                Some((length, ascii)) => {
                    let length = usize::from(*length);
                    #[allow(clippy::cast_sign_loss)]
                    let key_length = ffi::PyUnicode_GET_LENGTH(key) as usize;
                    key_length == length
                        && ffi::PyUnicode_KIND(key) == ffi::PyUnicode_1BYTE_KIND
                        && std::slice::from_raw_parts(ffi::PyUnicode_DATA(key).cast::<u8>(), length) == &ascii[..length]
                }
                // (two exact `str`: `str.__eq__()`, nothing else)
                None => ffi::PyObject_RichCompareBool(self.key, key, ffi::Py_EQ) == 1,
            }
        }
    }
}
