//! The cache of Python `str` objects behind `cache_strings` for the strings a validator creates itself (parsed
//! JSON, string inputs): the same fully associative, hash-keyed, bounded LRU-ish table as `jiter`'s (which keeps
//! serving `from_json` / `Json` parsing), but reached without a lock round trip per string while the GIL rules out
//! any concurrent access anyway.
use std::mem::MaybeUninit;

use ahash::RandomState;
use jiter::pystring_ascii_new;
use pyo3::prelude::*;
use pyo3::types::PyString;

/// A Python `str` for `s`, from the cache if it holds one (strings of 2 to 63 bytes are cached).
#[inline]
pub fn cached_py_string<'py>(py: Python<'py>, s: &str) -> Bound<'py, PyString> {
    // (as measured for jiter's cache: the shortest ones are quicker made than looked up, long ones rarely repeat)
    if (2..64).contains(&s.len()) {
        with_cache(py, |cache| cache.get_or_insert(py, s))
    } else {
        new_py_string_uncached(py, s)
    }
}

/// A new Python `str` for `s` - what `PyString::new()` gives (the interpreter-wide singletons for the empty and
/// the 1-character latin-1 strings included), taking the direct route for longer ASCII-only data.
#[inline]
pub fn new_py_string_uncached<'py>(py: Python<'py>, s: &str) -> Bound<'py, PyString> {
    if s.len() > 1 && s.is_ascii() {
        // SAFETY: `s` is ASCII only
        unsafe { pystring_ascii_new(py, s) }
    } else {
        PyString::new(py, s)
    }
}

// a power of 2, so that `%` becomes a mask
const CAPACITY: usize = 16_384;
type Entry = Option<(u64, Py<PyString>)>;

struct PyStringCache {
    entries: Box<[Entry; CAPACITY]>,
    hash_builder: RandomState,
}

impl Default for PyStringCache {
    fn default() -> Self {
        Self {
            // (built on the heap, not moved there off the stack)
            entries: std::iter::repeat_with(|| None)
                .take(CAPACITY)
                .collect::<Vec<_>>()
                .into_boxed_slice()
                .try_into()
                .unwrap(),
            hash_builder: RandomState::default(),
        }
    }
}

impl PyStringCache {
    fn get_or_insert<'py>(&mut self, py: Python<'py>, s: &str) -> Bound<'py, PyString> {
        let hash = self.hash_builder.hash_one(s);
        let hash_index = hash as usize % CAPACITY;

        let set_entry = |entry: &mut Entry| {
            let py_str = new_py_string_uncached(py, s);
            if let Some((_, old_py_str)) = entry.replace((hash, py_str.clone().unbind())) {
                // (a `Bound` drops quicker than a `Py`)
                drop(old_py_str.into_bound(py));
            }
            py_str
        };

        // up to 5 contiguous slots are tried for a match or an empty slot ...
        for index in hash_index..hash_index.wrapping_add(5) {
            let Some(entry) = self.entries.get_mut(index) else {
                break;
            };
            match entry {
                Some((entry_hash, py_str_ob)) => {
                    // (hashes compared first to mostly spare the string comparison)
                    if *entry_hash == hash && py_str_ob.bind(py) == s {
                        return py_str_ob.bind(py).to_owned();
                    }
                }
                None => return set_entry(entry),
            }
        }
        // ... failing which the first one is replaced
        set_entry(&mut self.entries[hash_index])
    }
}

/// Runs `f` on the cache (created on first use). Nothing `f` does may run Python code or come back here.
#[cfg(not(Py_GIL_DISABLED))]
#[inline]
fn with_cache<R>(_py: Python<'_>, f: impl FnOnce(&mut PyStringCache) -> R) -> R {
    use std::cell::UnsafeCell;

    struct CacheCell(UnsafeCell<MaybeUninit<PyStringCache>>, UnsafeCell<bool>);
    // SAFETY: only ever accessed under the GIL (a `Python` token is required), which serializes all access
    unsafe impl Sync for CacheCell {}
    static STRING_CACHE: CacheCell = CacheCell(UnsafeCell::new(MaybeUninit::uninit()), UnsafeCell::new(false));

    // SAFETY: the GIL is held for the whole of this non-reentrant function (creating / comparing / dropping exact
    // `str` objects runs no Python code), so this is the only live reference into the cell
    unsafe {
        let initialized = &mut *STRING_CACHE.1.get();
        let slot = &mut *STRING_CACHE.0.get();
        if !*initialized {
            slot.write(PyStringCache::default());
            *initialized = true;
        }
        f(slot.assume_init_mut())
    }
}

#[cfg(Py_GIL_DISABLED)]
#[inline]
fn with_cache<R>(_py: Python<'_>, f: impl FnOnce(&mut PyStringCache) -> R) -> R {
    use std::sync::{Mutex, OnceLock};

    static STRING_CACHE: OnceLock<Mutex<PyStringCache>> = OnceLock::new();
    let mutex = STRING_CACHE.get_or_init(|| Mutex::new(PyStringCache::default()));
    let mut cache = mutex.lock().unwrap_or_else(|poisoned| {
        let mut cache = poisoned.into_inner();
        cache.entries.fill_with(|| None);
        cache
    });
    f(&mut cache)
}
