//! Building the fields dict of a model (`__dict__` to be) from a *template*.
//!
//! Model validation sets every field of the model in the dict, in schema order (a value from the input, or a
//! default) -- key by key into a new dict, that is one insertion per field plus the growth of the keys table along
//! the way (allocated at the first key, reallocated and re-indexed at the 6th, the 11th, ...). Every dict a given
//! validator builds thus ends up with one and the same keys table layout, only the values differ.
//!
//! `DictTemplate` is such a dict built once (key by key, every field mapped to a *placeholder*); `dict.copy()` of it
//! clones that keys table with a `memcpy()` (CPython's fast path for dense combined tables), after which the values
//! are put in place: through `PyDict_SetItem()` in general (an update: no insertion, no resize), or -- for the
//! CPython versions whose keys table layout is known here, after checking that assumption on the template itself --
//! by storing into the entry directly, which is what that update comes down to (the entry index of a field is its
//! rank, its key the very same `str` object). The result is the dict the key-by-key construction gives: same keys,
//! order, table size (`sys.getsizeof()`) and kind (attribute access specialization), and GC tracking state.
//!
//! The placeholder of a field is its *plain default* (`WithDefaultValidator::plain_default()`: the very object a
//! missing field gets) when it has one that can never get a dict tracked by the GC (`None`, strings, numbers,
//! `True`/`False`, ...: what optional fields default to) -- storing that object over itself would leave the dict
//! exactly as it is, tracking included, so a missing field whose default is in place needs nothing at all --, else
//! `None`.
//!
//! Until every value is in place a templated dict differs from the key-by-key one (it maps the fields not reached
//! yet to their placeholder): it must not be looked at meanwhile (see `ModelFieldsValidator::new_model_dict()`).
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyString};

/// The number of fields from which templating is used (measured to pay, if marginally, from the first field on:
/// the key-by-key construction takes CPython's smallest keys table from a free list, but pays a lookup per key).
pub const MIN_FIELDS: usize = 1;

/// A template for the fields dicts of one validator: every field name in schema order, mapped to its placeholder.
pub struct DictTemplate {
    template: Py<PyDict>,
    /// whether the values of a clone can be stored into its entries directly (see `direct`)
    direct: bool,
    /// per field, whether its placeholder is its plain default (nothing to store for the field if missing)
    default_in_place: Box<[bool]>,
}

/// Whether `value` can be the placeholder of a field in a template: an object that no dict ever gets tracked by the
/// GC for holding (what `PyDict_SetItem()` goes by: `_PyObject_GC_MAY_BE_TRACKED()`) -- the template and its clones
/// then stay untracked to begin with, as an empty dict is, whatever the interpreter version.
fn can_hold_place(value: &Bound<'_, PyAny>) -> bool {
    // SAFETY: type flags and tracking state of valid objects, GIL held
    unsafe {
        let ptr = value.as_ptr();
        ffi::PyType_HasFeature(ffi::Py_TYPE(ptr), ffi::Py_TPFLAGS_HAVE_GC) == 0
            || (ffi::PyTuple_CheckExact(ptr) != 0 && ffi::PyObject_GC_IsTracked(ptr) == 0)
    }
}

impl DictTemplate {
    /// Builds the template for these fields -- their names, in schema order, each with the plain default of the
    /// field if it has one -- or `None` if it wouldn't be worth using.
    pub fn new<'py>(py: Python<'py>, fields: &[(&Bound<'py, PyString>, Option<&Bound<'py, PyAny>>)]) -> Option<Self> {
        if fields.len() < MIN_FIELDS {
            return None;
        }
        let template = PyDict::new(py);
        let mut default_in_place = Vec::with_capacity(fields.len());
        for (name, default) in fields {
            match default {
                Some(default) if can_hold_place(default) => {
                    template.set_item(name, default).ok()?;
                    default_in_place.push(true);
                }
                _ => {
                    template.set_item(name, py.None()).ok()?;
                    default_in_place.push(false);
                }
            }
        }
        if template.len() != fields.len() {
            // (duplicate names: not for models, but nothing here relies on the caller for that)
            return None;
        }
        // Out of the GC's tracking -- and `gc.get_objects()` -- as it only holds strings and placeholders no dict
        // gets tracked for (which is already the case before 3.14, tracking going by the contents there; the clones
        // are new dicts either way)
        // SAFETY: a valid object
        unsafe { ffi::PyObject_GC_UnTrack(template.as_ptr().cast()) };
        let names: Vec<&Bound<'py, PyString>> = fields.iter().map(|(name, _)| *name).collect();
        let direct = direct::check(&template, &names);
        Some(Self {
            template: template.unbind(),
            direct,
            default_in_place: default_in_place.into(),
        })
    }

    /// A new fields dict: a clone of the template, whose values are all to be `set()`.
    #[inline]
    pub fn instantiate<'py>(&self, py: Python<'py>) -> PyResult<TemplatedDict<'_, 'py>> {
        let dict = self.template.bind(py).copy()?;
        let entries = if self.direct {
            direct::entries(&dict, self.template.bind(py))
        } else {
            std::ptr::null_mut()
        };
        Ok(TemplatedDict {
            dict,
            entries,
            default_in_place: &self.default_in_place,
            #[cfg(not(Py_3_14))]
            tracked: false,
        })
    }
}

/// A clone of a `DictTemplate` being filled in.
pub struct TemplatedDict<'a, 'py> {
    dict: Bound<'py, PyDict>,
    /// the entries of `dict` if values can be stored directly (null otherwise), see `direct`
    entries: *mut direct::Entry,
    /// per field, whether its placeholder is its plain default (see `DictTemplate`)
    default_in_place: &'a [bool],
    /// whether `dict` is known to be tracked by the GC (before 3.14, where that goes by the contents)
    #[cfg(not(Py_3_14))]
    tracked: bool,
}

impl<'py> TemplatedDict<'_, 'py> {
    /// The dict itself (all of whose values may not be set yet).
    #[inline]
    pub fn dict(&self) -> &Bound<'py, PyDict> {
        &self.dict
    }

    #[inline]
    pub fn into_dict(self) -> Bound<'py, PyDict> {
        self.dict
    }

    /// `dict[name] = value` for the field at `index` in schema order.
    #[inline]
    pub fn set(&mut self, index: usize, name: &Bound<'py, PyString>, value: Bound<'py, PyAny>) -> PyResult<()> {
        if !self.entries.is_null() {
            // SAFETY: `entries` are those of `dict` (a private, dense, combined unicode-keys table of as many
            // entries as the template has fields, see `direct::entries()`), `index` is checked against that count
            // by the caller's construction and the key identity is checked here; the GIL is held throughout.
            unsafe {
                let entry = self.entries.add(index);
                if (*entry).me_key == name.as_ptr() {
                    #[cfg(not(Py_3_14))]
                    if !self.tracked && direct::may_be_tracked(value.as_ptr()) {
                        // (what `PyDict_SetItem()` does first: `MAINTAIN_TRACKING()`; the dict may have been
                        // tracked already by a `set_item()` below)
                        if ffi::PyObject_GC_IsTracked(self.dict.as_ptr()) == 0 {
                            ffi::PyObject_GC_Track(self.dict.as_ptr().cast());
                        }
                        self.tracked = true;
                    }
                    let old = std::mem::replace(&mut (*entry).me_value, value.into_ptr());
                    // (the template's placeholder normally)
                    ffi::Py_DECREF(old);
                    return Ok(());
                }
            }
        }
        self.dict.set_item(name, value)
    }
}

/// The fields dict of a model being built: key by key into a new dict, or from a template.
pub enum ModelDict<'a, 'py> {
    Plain(Bound<'py, PyDict>),
    Templated(TemplatedDict<'a, 'py>),
}

impl<'a, 'py> ModelDict<'a, 'py> {
    /// From `template` if there is one, a new empty dict otherwise.
    #[inline]
    pub fn new(py: Python<'py>, template: Option<&'a DictTemplate>) -> PyResult<Self> {
        match template {
            Some(template) => Ok(Self::Templated(template.instantiate(py)?)),
            None => Ok(Self::Plain(PyDict::new(py))),
        }
    }

    #[inline]
    pub fn is_templated(&self) -> bool {
        matches!(self, Self::Templated(_))
    }

    /// Whether the field at `index` (schema order), missing with a plain default, needs nothing done: its default
    /// is what the dict maps it to already (its placeholder in the template; never for a plain dict).
    #[inline]
    pub fn default_in_place(&self, index: usize) -> bool {
        match self {
            Self::Plain(_) => false,
            Self::Templated(templated) => templated.default_in_place[index],
        }
    }

    /// The dict itself (see `TemplatedDict::dict()`).
    #[inline]
    pub fn dict(&self) -> &Bound<'py, PyDict> {
        match self {
            Self::Plain(dict) => dict,
            Self::Templated(templated) => templated.dict(),
        }
    }

    #[inline]
    pub fn into_dict(self) -> Bound<'py, PyDict> {
        match self {
            Self::Plain(dict) => dict,
            Self::Templated(templated) => templated.into_dict(),
        }
    }

    /// `dict[name] = value` for the field at `index` in schema order (fields are to be set in that order).
    #[inline]
    pub fn set(&mut self, index: usize, name: &Bound<'py, PyString>, value: Bound<'py, PyAny>) -> PyResult<()> {
        match self {
            Self::Plain(dict) => dict.set_item(name, value),
            Self::Templated(templated) => templated.set(index, name, value),
        }
    }
}

#[cfg(all(Py_3_12, not(any(PyPy, GraalPy, Py_LIMITED_API, Py_GIL_DISABLED))))]
mod direct {
    //! Direct stores into the entries of a combined unicode-keys table, for CPython 3.12+ (`Objects/dictobject.c`,
    //! `Include/internal/pycore_dict.h`): what `insertdict()` does for a key already there, minus the lookup.
    use pyo3::ffi;
    use pyo3::prelude::*;
    use pyo3::types::{PyDict, PyString};

    /// `PyDictKeysObject` (3.11+ layout, GIL-enabled builds).
    #[repr(C)]
    #[allow(clippy::struct_field_names)]
    struct Keys {
        dk_refcnt: ffi::Py_ssize_t,
        dk_log2_size: u8,
        dk_log2_index_bytes: u8,
        dk_kind: u8,
        dk_version: u32,
        dk_usable: ffi::Py_ssize_t,
        dk_nentries: ffi::Py_ssize_t,
        // then `char dk_indices[1 << dk_log2_index_bytes]`, then the entries
    }

    /// `PyDictUnicodeEntry`
    #[repr(C)]
    #[allow(clippy::struct_field_names)]
    pub struct Entry {
        pub me_key: *mut ffi::PyObject,
        pub me_value: *mut ffi::PyObject,
    }

    /// `DICT_KEYS_UNICODE`
    const KEYS_UNICODE: u8 = 1;

    #[inline]
    unsafe fn keys(dict: &Bound<'_, PyDict>) -> *mut Keys {
        unsafe { (*dict.as_ptr().cast::<ffi::PyDictObject>()).ma_keys.cast() }
    }

    /// `DK_UNICODE_ENTRIES()`
    #[inline]
    unsafe fn entries_of(keys: *mut Keys) -> *mut Entry {
        unsafe {
            let indices = keys.cast::<u8>().add(std::mem::size_of::<Keys>());
            indices.add(1usize << (*keys).dk_log2_index_bytes).cast()
        }
    }

    /// Whether `keys` is a combined unicode-keys table holding exactly `names`, in that order.
    unsafe fn holds(dict: &Bound<'_, PyDict>, names: &[&Bound<'_, PyString>]) -> bool {
        unsafe {
            let raw = dict.as_ptr().cast::<ffi::PyDictObject>();
            if !(*raw).ma_values.is_null() || (*raw).ma_used as usize != names.len() {
                return false;
            }
            let keys = keys(dict);
            if (*keys).dk_kind != KEYS_UNICODE || (*keys).dk_nentries as usize != names.len() {
                return false;
            }
            let entries = entries_of(keys);
            names.iter().enumerate().all(|(index, name)| {
                let entry = entries.add(index);
                (*entry).me_key == name.as_ptr() && !(*entry).me_value.is_null()
            })
        }
    }

    /// Whether the layout assumed here holds for this template and a clone of it (checked once per template: any
    /// mismatch -- an interpreter laying keys tables out differently -- and direct stores aren't used).
    pub fn check(template: &Bound<'_, PyDict>, names: &[&Bound<'_, PyString>]) -> bool {
        if names.is_empty() {
            // (an empty dict has the static empty keys table, no entries to look at)
            return false;
        }
        let Ok(clone) = template.copy() else {
            return false;
        };
        // SAFETY: reading the keys tables of valid dicts with the GIL held, within the bounds their own header
        // gives -- after checking that header against what is known of the dicts.
        unsafe {
            holds(template, names)
                && holds(&clone, names)
                && keys(&clone) != keys(template)
                && (*entries_of(keys(&clone))).me_value == (*entries_of(keys(template))).me_value
                // (a template holds strings and placeholders only: untracked, and so are its clones to begin with)
                && (cfg!(Py_3_14) || ffi::PyObject_GC_IsTracked(clone.as_ptr()) == 0)
        }
    }

    /// The entries of `dict`, a fresh clone of `template` (whose layout `check()`ed): the clone of a dense combined
    /// table is one (`clone_combined_dict_keys()`); should that ever not be the case, null (no direct stores).
    #[inline]
    pub fn entries(dict: &Bound<'_, PyDict>, template: &Bound<'_, PyDict>) -> *mut Entry {
        // SAFETY: as for `check()`.
        unsafe {
            let (keys, template_keys) = (keys(dict), keys(template));
            if keys != template_keys
                && (*keys).dk_kind == KEYS_UNICODE
                && (*keys).dk_nentries == (*template_keys).dk_nentries
            {
                entries_of(keys)
            } else {
                std::ptr::null_mut()
            }
        }
    }

    /// `_PyObject_GC_MAY_BE_TRACKED()`: whether storing `value` in an untracked dict gets the dict tracked.
    #[cfg(not(Py_3_14))]
    #[inline]
    pub unsafe fn may_be_tracked(value: *mut ffi::PyObject) -> bool {
        unsafe {
            let tp = ffi::Py_TYPE(value);
            if ffi::PyType_HasFeature(tp, ffi::Py_TPFLAGS_HAVE_GC) == 0 {
                return false;
            }
            if let Some(is_gc) = (*tp).tp_is_gc
                && is_gc(value) == 0
            {
                return false;
            }
            if ffi::PyTuple_CheckExact(value) != 0 {
                return ffi::PyObject_GC_IsTracked(value) != 0;
            }
            true
        }
    }
}

#[cfg(not(all(Py_3_12, not(any(PyPy, GraalPy, Py_LIMITED_API, Py_GIL_DISABLED)))))]
mod direct {
    //! (no direct stores on this interpreter: `PyDict_SetItem()` throughout)
    use pyo3::prelude::*;
    use pyo3::types::{PyDict, PyString};

    pub struct Entry;

    pub fn check(_template: &Bound<'_, PyDict>, _names: &[&Bound<'_, PyString>]) -> bool {
        false
    }

    pub fn entries(_dict: &Bound<'_, PyDict>, _template: &Bound<'_, PyDict>) -> *mut Entry {
        std::ptr::null_mut()
    }

    #[cfg(not(Py_3_14))]
    pub unsafe fn may_be_tracked(_value: *mut pyo3::ffi::PyObject) -> bool {
        true
    }
}
