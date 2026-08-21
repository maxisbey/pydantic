//! Building the `__pydantic_fields_set__` set of new model instances.
//!
//! Model validation adds the name of every field it gets from the input to a new set, in schema order (then the
//! extra keys, if any and allowed). The resulting set -- its table size (`sys.getsizeof()`) and iteration order --
//! is a function of that sequence of additions alone: same names added in the same order to a new set, same table
//! (CPython's set insertion being deterministic, resizes included). And a given validator sees few distinct such
//! sequences (typically one: the same fields are given every time).
//!
//! `FieldsSetBuilder` records which fields are set as a bit mask while the fields get validated, and
//! `FieldsSetTemplates` (one per validator) keeps the sets built name by name for the last few masks seen: a set for
//! a known mask is then a raw copy of that template's table (CPython, GIL builds, set object layout from the public
//! `setobject.h` -- checked once against a set built here) instead of one insertion per field plus a 4x resize from
//! the 5th on. Anything else (other interpreters, more than 64 fields, extras added before fields) adds name by name.
use pyo3::prelude::*;
use pyo3::types::{PySet, PyString};

pub use templates::FieldsSetTemplates;

#[cfg(not(any(PyPy, GraalPy, Py_LIMITED_API, Py_GIL_DISABLED)))]
mod templates {
    use std::cell::UnsafeCell;

    use pyo3::prelude::*;
    use pyo3::types::{PySet, PyString};

    use super::{build, raw};

    /// How many templates (distinct masks) a validator keeps.
    const TEMPLATES: usize = 4;

    /// The sets built name by name for the last few masks seen by one validator.
    ///
    /// State touched only with the GIL held (this isn't compiled in free-threaded builds), in sections that neither
    /// run Python code nor allocate Python objects -- nothing that could release the GIL or come back here: a plain
    /// cell (an uncontended lock showed at 2% of a model validation).
    pub struct FieldsSetTemplates {
        templates: UnsafeCell<Templates>,
    }

    // SAFETY: see above -- accesses are serialized by the GIL and don't overlap
    unsafe impl Sync for FieldsSetTemplates {}

    struct Templates {
        entries: [Option<(u64, Py<PySet>)>; TEMPLATES],
        /// where the next new template goes (round robin)
        next: usize,
        /// whether raw copies check out on this interpreter (see `raw::check()`), once known
        raw_ok: Option<bool>,
    }

    impl Default for FieldsSetTemplates {
        fn default() -> Self {
            Self::new()
        }
    }

    impl FieldsSetTemplates {
        pub const fn new() -> Self {
            Self {
                templates: UnsafeCell::new(Templates {
                    entries: [const { None }; TEMPLATES],
                    next: 0,
                    raw_ok: None,
                }),
            }
        }

        /// The state, for a section as described above.
        ///
        /// # Safety
        ///
        /// The GIL must be held (`py`), and the reference not kept across anything that could run Python code or
        /// allocate Python objects.
        #[inline]
        #[allow(clippy::mut_from_ref)]
        unsafe fn templates(&self, _py: Python<'_>) -> &mut Templates {
            unsafe { &mut *self.templates.get() }
        }

        /// A new set holding `names(i)` for every bit `i` of `mask`, as built by adding them in increasing `i`
        /// order.
        pub fn new_set<'a, 'py: 'a>(
            &self,
            py: Python<'py>,
            mask: u64,
            names: impl Fn(usize) -> &'a Bound<'py, PyString>,
        ) -> PyResult<Bound<'py, PySet>> {
            if mask == 0 {
                // (an empty set is just a new one)
                return build(py, mask, names);
            }
            // SAFETY (this section): a lookup and a `Py_INCREF()`
            let template = unsafe {
                let templates = self.templates(py);
                if templates.raw_ok == Some(false) {
                    None
                } else {
                    templates
                        .entries
                        .iter()
                        .flatten()
                        .find(|(m, _)| *m == mask)
                        .map(|(_, template)| template.bind(py).clone())
                }
            };
            if let Some(template) = template {
                // SAFETY: a template is a set built by `build()` on an interpreter where `raw::check()` passed
                return unsafe { raw::clone(py, &template) };
            }
            let set = build(py, mask, &names)?;
            // SAFETY (this section): memory reads (`raw::check()`) and a store
            let raw_ok = unsafe {
                let templates = self.templates(py);
                match templates.raw_ok {
                    Some(raw_ok) => raw_ok,
                    None => {
                        let raw_ok = raw::check(py, &set, mask, &names);
                        templates.raw_ok = Some(raw_ok);
                        raw_ok
                    }
                }
            };
            if raw_ok {
                // keep a copy as the template for this mask (the set returned gets mutated by its instance); out of
                // the GC's tracking -- and `gc.get_objects()` -- as it only holds strings
                // SAFETY: as above; a valid object for the untracking
                let template = unsafe {
                    let template = raw::clone(py, &set)?;
                    pyo3::ffi::PyObject_GC_UnTrack(template.as_ptr().cast());
                    template
                };
                // SAFETY (this section): stores (the evicted template, if any, is released after it)
                let evicted = unsafe {
                    let templates = self.templates(py);
                    let next = templates.next;
                    templates.next = (next + 1) % TEMPLATES;
                    templates.entries[next].replace((mask, template.unbind()))
                };
                drop(evicted);
            }
            Ok(set)
        }
    }
}

#[cfg(any(PyPy, GraalPy, Py_LIMITED_API, Py_GIL_DISABLED))]
mod templates {
    use pyo3::prelude::*;
    use pyo3::types::{PySet, PyString};

    use super::build;

    /// (no templates on this interpreter: sets are built name by name)
    #[derive(Default)]
    pub struct FieldsSetTemplates;

    impl FieldsSetTemplates {
        pub const fn new() -> Self {
            Self
        }

        pub fn new_set<'a, 'py: 'a>(
            &self,
            py: Python<'py>,
            mask: u64,
            names: impl Fn(usize) -> &'a Bound<'py, PyString>,
        ) -> PyResult<Bound<'py, PySet>> {
            build(py, mask, names)
        }
    }
}

/// A new set with `names(i)` added for every bit `i` of `mask`, in increasing `i` order.
fn build<'a, 'py: 'a>(
    py: Python<'py>,
    mask: u64,
    names: impl Fn(usize) -> &'a Bound<'py, PyString>,
) -> PyResult<Bound<'py, PySet>> {
    let set = PySet::empty(py)?;
    let mut bits = mask;
    while bits != 0 {
        let index = bits.trailing_zeros() as usize;
        bits &= bits - 1;
        set.add(names(index))?;
    }
    Ok(set)
}

/// Collects the fields set of one validation: as a bit mask of field indexes as long as that can stand for the
/// sequence of additions (fields added in increasing index order, all below 64, nothing else added yet), as the set
/// itself otherwise.
pub struct FieldsSetBuilder<'py> {
    mask: u64,
    count: usize,
    set: Option<Bound<'py, PySet>>,
}

impl Default for FieldsSetBuilder<'_> {
    fn default() -> Self {
        Self::new()
    }
}

impl<'py> FieldsSetBuilder<'py> {
    pub const fn new() -> Self {
        Self {
            mask: 0,
            count: 0,
            set: None,
        }
    }

    /// The number of names added so far (fields and extras).
    pub fn count(&self) -> usize {
        self.count
    }

    /// Adds the field at `index` (fields must come in increasing index order); `names(i)` is the name of field `i`.
    #[inline]
    pub fn add_field<'a>(
        &mut self,
        py: Python<'py>,
        index: usize,
        names: impl Fn(usize) -> &'a Bound<'py, PyString>,
    ) -> PyResult<()>
    where
        'py: 'a,
    {
        self.count += 1;
        if self.set.is_none() && index < 64 {
            debug_assert!(self.mask >> index == 0, "fields out of order");
            self.mask |= 1 << index;
            return Ok(());
        }
        self.materialize(py, &names)?.add(names(index))
    }

    /// Adds an extra key (after which everything is added to the set itself).
    pub fn add_extra<'a>(
        &mut self,
        py: Python<'py>,
        key: &Bound<'py, PyString>,
        names: impl Fn(usize) -> &'a Bound<'py, PyString>,
    ) -> PyResult<()>
    where
        'py: 'a,
    {
        self.count += 1;
        self.materialize(py, names)?.add(key)
    }

    /// The set itself, the fields collected in the mask so far added to it name by name.
    #[cold]
    fn materialize<'a>(
        &mut self,
        py: Python<'py>,
        names: impl Fn(usize) -> &'a Bound<'py, PyString>,
    ) -> PyResult<&Bound<'py, PySet>>
    where
        'py: 'a,
    {
        if self.set.is_none() {
            self.set = Some(build(py, std::mem::take(&mut self.mask), names)?);
        }
        Ok(self.set.as_ref().unwrap())
    }

    /// The set: from `templates` if still a mask, the set itself otherwise.
    #[inline]
    pub fn finish<'a>(
        self,
        py: Python<'py>,
        templates: &FieldsSetTemplates,
        names: impl Fn(usize) -> &'a Bound<'py, PyString>,
    ) -> PyResult<Bound<'py, PySet>>
    where
        'py: 'a,
    {
        match self.set {
            Some(set) => Ok(set),
            None => templates.new_set(py, self.mask, names),
        }
    }
}

#[cfg(not(any(PyPy, GraalPy, Py_LIMITED_API, Py_GIL_DISABLED)))]
mod raw {
    //! Raw copies of set tables (`Include/cpython/setobject.h`, `Objects/setobject.c`).
    use pyo3::ffi;
    use pyo3::prelude::*;
    use pyo3::types::{PySet, PyString};

    /// Whether `set` -- built by `super::build()` for `mask` / `names` -- reads through `PySetObject` as such a set
    /// must (checked once per validator: if not, no raw copies).
    pub unsafe fn check<'a, 'py: 'a>(
        _py: Python<'py>,
        set: &Bound<'py, PySet>,
        mask: u64,
        names: impl Fn(usize) -> &'a Bound<'py, PyString>,
    ) -> bool {
        unsafe {
            let so = set.as_ptr().cast::<ffi::PySetObject>();
            let used = mask.count_ones() as isize;
            if (*so).used != used || (*so).fill != used || (*so).hash != -1 || (*so).finger != 0 {
                return false;
            }
            let small = std::ptr::addr_of_mut!((*so).smalltable).cast::<ffi::setentry>();
            let table = (*so).table;
            let mask_ = (*so).mask;
            if mask_ < 7 || (mask_ + 1) & mask_ != 0 || ((table == small) != (mask_ == 7)) {
                return false;
            }
            // every non-null key is one of the names in the mask, each found once
            let mut found: u64 = 0;
            for slot in 0..=(mask_ as usize) {
                let key = (*table.add(slot)).key;
                if key.is_null() {
                    continue;
                }
                let mut bits = mask;
                let mut hit = false;
                while bits != 0 {
                    let index = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    if names(index).as_ptr() == key {
                        if found & (1 << index) != 0 {
                            return false;
                        }
                        found |= 1 << index;
                        hit = true;
                        break;
                    }
                }
                if !hit {
                    return false;
                }
            }
            found == mask
        }
    }

    /// A new set that is a raw copy of `template` (a set only ever added to: no dummy entries): same table, hence
    /// same size and iteration order -- what adding the same keys in the same order to a new set gives.
    pub unsafe fn clone<'py>(py: Python<'py>, template: &Bound<'py, PySet>) -> PyResult<Bound<'py, PySet>> {
        unsafe {
            let new = ffi::PySet_New(std::ptr::null_mut());
            if new.is_null() {
                return Err(PyErr::fetch(py));
            }
            // (an empty set: fill = used = 0, mask = 7, table = smalltable, hash = -1, finger = 0)
            let set = Bound::from_owned_ptr(py, new).cast_into_unchecked::<PySet>();
            let so = new.cast::<ffi::PySetObject>();
            let to = template.as_ptr().cast::<ffi::PySetObject>();
            let slots = ((*to).mask + 1) as usize;
            let source = (*to).table;
            let template_small = std::ptr::addr_of_mut!((*to).smalltable).cast::<ffi::setentry>();
            let target = if source == template_small {
                std::ptr::addr_of_mut!((*so).smalltable).cast::<ffi::setentry>()
            } else {
                // (`set_table_resize()`: `PyMem_NEW(setentry, newsize)`, freed by `set_dealloc()`)
                let table = ffi::PyMem_Malloc(slots * std::mem::size_of::<ffi::setentry>()).cast::<ffi::setentry>();
                if table.is_null() {
                    return Err(pyo3::exceptions::PyMemoryError::new_err(()));
                }
                (*so).table = table;
                (*so).mask = (*to).mask;
                table
            };
            std::ptr::copy_nonoverlapping(source, target, slots);
            for slot in 0..slots {
                let key = (*target.add(slot)).key;
                if !key.is_null() {
                    ffi::Py_INCREF(key);
                }
            }
            (*so).fill = (*to).fill;
            (*so).used = (*to).used;
            Ok(set)
        }
    }
}
