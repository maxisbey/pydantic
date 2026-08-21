//! Keyword-argument binding by pointer identity for the hot `SchemaValidator` / `SchemaSerializer`
//! entry points (`validate_python`, `to_python`, ...).
//!
//! pyo3 binds the keyword arguments of a `METH_FASTCALL | METH_KEYWORDS` call by converting every
//! passed keyword name to `&str` and string-comparing it against each parameter name in turn, and then
//! runs the generic `FromPyObject` conversions on the values. CPython's own argument parser
//! (`_PyArg_UnpackKeywords`) compares the *pointers* of the passed names against interned parameter
//! names first, which practically always hits because keyword names at call sites are interned
//! identifiers. `BaseModel.model_dump()` forwards 14 keyword arguments to `to_python` on every call and
//! `model_validate()` 6 to `validate_python`, so the difference is a sizeable share of a small
//! model's dump / validation.
//!
//! A [`FastMethod`] gives such a method a second C entry point, installed over the pyo3 generated
//! method descriptor when the module is initialised ([`FastMethod::install`]): it binds keyword
//! arguments by pointer identity against the interned parameter names (through a small perfect hash of
//! their addresses, so the order keywords are passed in does not matter) and lets the method convert the
//! argument values inline for the types that are actually passed in practice (`None`, `True`,
//! `False`, interned mode strings, plain objects). Every call it does not fully recognise — keyword
//! names that are not the interned objects, unknown or repeated keywords, positional parameters passed
//! by keyword or missing, argument values of any other type — is handed over unchanged to the original
//! pyo3 generated function, so signatures, conversions, error messages and docstrings are exactly
//! pyo3's in every case; the fast path only ever short-cuts to the same result.
use std::ffi::{CStr, c_int};
use std::sync::OnceLock;

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::{PyString, PyType};
use pyo3::{Borrowed, ffi};

/// Marker error: this call is not one the fast path handles, use the pyo3 generated function.
pub(crate) struct Fallback;

pub(crate) type Fast<T> = Result<T, Fallback>;

const FASTCALL_FLAGS: c_int = ffi::METH_FASTCALL | ffi::METH_KEYWORDS;

/// The fast entry point of one method with `N` parameters (not counting `self`), of which the first `P`
/// are required positional(-or-keyword) parameters and the rest are optional keyword-only parameters, in
/// signature order.
pub(crate) struct FastMethod<const N: usize, const P: usize> {
    name: &'static CStr,
    params: [&'static str; N],
    installed: OnceLock<Installed>,
}

/// log2 of the size of the keyword name hash table (at most 256 entries: `u8` slots).
const TABLE_BITS: u32 = 7;
const TABLE_SIZE: usize = 1 << TABLE_BITS;
/// An empty slot of the keyword name hash table (parameter counts are far below this).
const EMPTY: u8 = u8::MAX;

struct Installed {
    /// The keyword arguments binder over the parameter names.
    binder: KeywordBinder,
    /// pyo3's generated function for the method: the general path.
    original: ffi::PyCFunctionFastWithKeywords,
    /// The method definition of the fast entry point (name, doc and flags are pyo3's).
    def: ffi::PyMethodDef,
}

// SAFETY: `def` only points to static data (pyo3's static method definition strings and a function).
unsafe impl Send for Installed {}
unsafe impl Sync for Installed {}

impl Installed {
    /// See [`FastMethod::install`] (the part of it that need not be instantiated per method shape).
    #[inline(never)]
    fn install(
        cell: &'static OnceLock<Self>,
        name: &CStr,
        params: &[&'static str],
        positional: usize,
        cls: &Bound<'_, PyType>,
        function: ffi::PyCFunctionFastWithKeywords,
    ) -> PyResult<()> {
        let py = cls.py();
        let name = name.to_str().expect("method names are ASCII");
        let installed = match cell.get() {
            Some(installed) => installed,
            None => {
                let current = cls.getattr(name)?;
                // SAFETY: type checked right before; a method descriptor's `d_method` points to the
                // (static) method definition it was created from.
                let original_def = unsafe {
                    if ffi::Py_TYPE(current.as_ptr()) != std::ptr::addr_of_mut!(ffi::PyMethodDescr_Type) {
                        return Err(not_installable(name, "not a method descriptor"));
                    }
                    &*(*current.as_ptr().cast::<ffi::PyMethodDescrObject>()).d_method
                };
                if original_def.ml_flags != FASTCALL_FLAGS {
                    return Err(not_installable(name, "not a METH_FASTCALL | METH_KEYWORDS method"));
                }
                let installed = Installed {
                    binder: KeywordBinder::new(py, params, positional),
                    // SAFETY: this is the active union member for these flags
                    original: unsafe { original_def.ml_meth.PyCFunctionFastWithKeywords },
                    def: ffi::PyMethodDef {
                        ml_name: original_def.ml_name,
                        ml_meth: ffi::PyMethodDefPointer {
                            PyCFunctionFastWithKeywords: function,
                        },
                        ml_flags: FASTCALL_FLAGS,
                        ml_doc: original_def.ml_doc,
                    },
                };
                let _ = cell.set(installed);
                cell.get().expect("just set")
            }
        };
        // SAFETY: `installed.def` lives (unchanged) for the rest of the program; `PyDescr_NewMethod`
        // returns a new reference or null with an exception set.
        let descriptor = unsafe {
            Bound::from_owned_ptr_or_err(
                py,
                ffi::PyDescr_NewMethod(cls.as_type_ptr(), std::ptr::addr_of!(installed.def).cast_mut()),
            )?
        };
        cls.setattr(name, descriptor)
    }
}

/// Binding of the keyword arguments of a vectorcall-style call to the parameters of a signature whose first
/// `positional` are positional and the rest keyword-only, by *identity* of the passed names with the interned
/// parameter names (see the module documentation).
pub(crate) struct KeywordBinder {
    /// The parameter names as interned Python strings.
    interned: Box<[Py<PyString>]>,
    /// How many of them are positional.
    positional: usize,
    /// Perfect hash of the addresses of the interned keyword-only parameter names: parameter index by
    /// `slot()`, `EMPTY` elsewhere. `None` if no collision free multiplier was found (never in
    /// practice), in which case the names are searched linearly.
    table: Option<([u8; TABLE_SIZE], u64)>,
}

impl KeywordBinder {
    pub fn new(py: Python<'_>, params: &[&'static str], positional: usize) -> Self {
        assert!(0 < positional && positional <= params.len() && params.len() < EMPTY as usize);
        let interned: Box<[Py<PyString>]> = params
            .iter()
            .map(|param| PyString::intern(py, param).unbind())
            .collect();
        let table = perfect_hash(interned[positional..].iter().map(Py::as_ptr), positional);
        Self {
            interned,
            positional,
            table,
        }
    }

    /// Bind the keyword arguments (`kwargs[i]` named `kwnames[i]`) to parameters, by identity of the names
    /// with the interned keyword-only parameter names only: `bound_args[index]` (which must be null before)
    /// is set to the argument of the parameter. `false` if that is not conclusive (a name is not one of the
    /// interned objects) or the call is invalid (repeated keyword, positional parameter passed by keyword).
    ///
    /// # Safety
    ///
    /// `kwnames` must be the (non-null) tuple of `str` keyword names of a vectorcall-style call and `kwargs`
    /// point to as many argument pointers. `N` must be the number of parameters this was created with.
    #[inline]
    pub unsafe fn bind<const N: usize>(
        &self,
        bound_args: &mut [*mut ffi::PyObject; N],
        kwargs: *const *mut ffi::PyObject,
        kwnames: *mut ffi::PyObject,
    ) -> bool {
        debug_assert_eq!(self.interned.len(), N);
        // SAFETY: caller contract
        unsafe {
            for i in 0..ffi::PyTuple_GET_SIZE(kwnames) {
                let name = ffi::PyTuple_GET_ITEM(kwnames, i);
                let index = match &self.table {
                    Some((table, multiplier)) => {
                        let index = table[slot(name, *multiplier)] as usize;
                        // (empty slots and positional parameters are not to be matched: index >= N there)
                        match self.interned.get(index) {
                            Some(interned) if interned.as_ptr() == name => index,
                            _ => return false,
                        }
                    }
                    None => match (self.positional..self.interned.len())
                        .find(|&index| self.interned[index].as_ptr() == name)
                    {
                        Some(index) => index,
                        None => return false,
                    },
                };
                match bound_args.get_mut(index) {
                    Some(bound) if bound.is_null() => *bound = *kwargs.add(i as usize),
                    _ => return false,
                }
            }
        }
        true
    }
}

impl<const N: usize, const P: usize> FastMethod<N, P> {
    pub const fn new(name: &'static CStr, params: [&'static str; N]) -> Self {
        const { assert!(0 < P && P <= N && N < EMPTY as usize) };
        Self {
            name,
            params,
            installed: OnceLock::new(),
        }
    }

    /// Replace the (pyo3 generated) method descriptor `cls.<name>` by one calling `function`, keeping
    /// the original as the general path.
    ///
    /// `function` must be the `METH_FASTCALL | METH_KEYWORDS` trampoline of a function that calls
    /// [`FastMethod::call`] on `self`.
    pub fn install(&'static self, cls: &Bound<'_, PyType>, function: ffi::PyCFunctionFastWithKeywords) -> PyResult<()> {
        Installed::install(&self.installed, self.name, &self.params, P, cls, function)
    }

    /// Run `body` on the arguments bound by the fast path if the call qualifies (and `body` does not
    /// ask for the general path itself by returning [`Fallback`]), otherwise pyo3's function.
    ///
    /// `body` gets the `N` argument pointers in parameter order, null for parameters that were not
    /// passed; they are borrowed from the caller for the duration of the call.
    ///
    /// The result is always `Ok`: a Python error is restored here and returned as `Ok(null)` (which the
    /// pyo3 trampoline hands through), so that only two words ever cross back into the trampoline —
    /// copying a whole `PyResult` into its return slot stalls its reload of the value (store forwarding).
    ///
    /// # Safety
    ///
    /// `slf`, `args`, `nargs` and `kwnames` must be the arguments of a `METH_FASTCALL | METH_KEYWORDS`
    /// call of this method, and the thread must be attached to the interpreter.
    #[inline]
    pub unsafe fn call(
        &'static self,
        py: Python<'_>,
        slf: *mut ffi::PyObject,
        args: *const *mut ffi::PyObject,
        nargs: ffi::Py_ssize_t,
        kwnames: *mut ffi::PyObject,
        body: impl Fn(&[*mut ffi::PyObject; N]) -> Fast<PyResult<*mut ffi::PyObject>>,
    ) -> PyResult<*mut ffi::PyObject> {
        let result = 'fast: {
            if nargs as usize == P {
                let mut bound_args = [std::ptr::null_mut(); N];
                // SAFETY: `args` points to `nargs` positional argument pointers (followed by the keyword ones)
                bound_args[..P].copy_from_slice(unsafe { std::slice::from_raw_parts(args, P) });
                if kwnames.is_null() {
                    // (a separate copy of `body`, for which the keyword arguments are known to be missing)
                    if let Ok(result) = body(&bound_args) {
                        break 'fast result;
                    }
                } else if unsafe { self.installed().binder.bind(&mut bound_args, args.add(P), kwnames) }
                    && let Ok(result) = body(&bound_args)
                {
                    break 'fast result;
                }
            }
            // SAFETY: forwarded caller contract
            return Ok(unsafe { self.fallback(slf, args, nargs, kwnames) });
        };
        match result {
            Ok(object) => Ok(object),
            Err(err) => {
                err.restore(py);
                Ok(std::ptr::null_mut())
            }
        }
    }

    /// pyo3's function; returns its new reference, or null with the Python error set.
    ///
    /// # Safety
    ///
    /// As for [`FastMethod::call`].
    #[cold]
    unsafe fn fallback(
        &self,
        slf: *mut ffi::PyObject,
        args: *const *mut ffi::PyObject,
        nargs: ffi::Py_ssize_t,
        kwnames: *mut ffi::PyObject,
    ) -> *mut ffi::PyObject {
        // SAFETY: caller contract
        unsafe { (self.installed().original)(slf, args, nargs, kwnames) }
    }

    fn installed(&self) -> &Installed {
        // (the entry points are only reachable through the descriptor `install()` created)
        self.installed.get().expect("fast method called before being installed")
    }
}

/// The hash table slot of a keyword name (multiplicative hashing of its address).
#[inline]
fn slot(name: *mut ffi::PyObject, multiplier: u64) -> usize {
    ((name as u64).wrapping_mul(multiplier) >> (u64::BITS - TABLE_BITS)) as usize
}

/// Build a collision free `slot()` table for the given keyword names (numbered from `first_index`):
/// try multipliers from a fixed sequence until one separates them all.
fn perfect_hash(
    names: impl Iterator<Item = *mut ffi::PyObject> + Clone,
    first_index: usize,
) -> Option<([u8; TABLE_SIZE], u64)> {
    let mut multiplier: u64 = 0x9E37_79B9_7F4A_7C15;
    'attempts: for _ in 0..1000 {
        let mut table = [EMPTY; TABLE_SIZE];
        for (index, name) in names.clone().enumerate() {
            let entry = &mut table[slot(name, multiplier)];
            if *entry != EMPTY {
                // xorshift step to the next candidate (kept odd for a bijective multiplication)
                multiplier ^= multiplier << 13;
                multiplier ^= multiplier >> 7;
                multiplier ^= multiplier << 17;
                multiplier |= 1;
                continue 'attempts;
            }
            *entry = u8::try_from(first_index + index).expect("parameter count below EMPTY");
        }
        return Some((table, multiplier));
    }
    None
}

#[cold]
fn not_installable(name: &str, reason: &str) -> PyErr {
    PyRuntimeError::new_err(format!("cannot install the fast path of method '{name}': {reason}"))
}

// Inline conversions of argument values for the common types; anything else is for the general path
// (which also produces the error for invalid values). All of these are free of side effects.

/// An optional object argument (`None` counts as not passed, like pyo3 does for `Option<T>`).
///
/// # Safety
///
/// `arg` must be null or a borrowed argument pointer valid for `'a`.
#[inline]
pub(crate) unsafe fn opt_object<'a>(py: Python<'_>, arg: *mut ffi::PyObject) -> Option<Borrowed<'a, '_, PyAny>> {
    // SAFETY: caller contract
    (!arg.is_null() && arg != unsafe { ffi::Py_None() }).then(|| unsafe { Borrowed::from_ptr(py, arg) })
}

/// A required object argument.
///
/// # Safety
///
/// `arg` must be a (non-null) borrowed argument pointer valid for `'a`.
#[inline]
pub(crate) unsafe fn object<'a>(py: Python<'_>, arg: *mut ffi::PyObject) -> Borrowed<'a, '_, PyAny> {
    debug_assert!(!arg.is_null());
    // SAFETY: caller contract
    unsafe { Borrowed::from_ptr(py, arg) }
}

/// An `Option<bool>` argument: not passed / `None` / `True` / `False`.
///
/// # Safety
///
/// `arg` must be null or a valid borrowed argument pointer.
#[inline]
pub(crate) unsafe fn opt_bool(arg: *mut ffi::PyObject) -> Fast<Option<bool>> {
    // SAFETY: only pointer comparisons against the singletons
    unsafe {
        if arg.is_null() || arg == ffi::Py_None() {
            Ok(None)
        } else if arg == ffi::Py_True() {
            Ok(Some(true))
        } else if arg == ffi::Py_False() {
            Ok(Some(false))
        } else {
            Err(Fallback)
        }
    }
}

/// A `bool` argument with a default: not passed / `True` / `False`.
///
/// # Safety
///
/// `arg` must be null or a valid borrowed argument pointer.
#[inline]
pub(crate) unsafe fn bool_or(arg: *mut ffi::PyObject, default: bool) -> Fast<bool> {
    // SAFETY: only pointer comparisons against the singletons
    unsafe {
        if arg.is_null() {
            Ok(default)
        } else if arg == ffi::Py_True() {
            Ok(true)
        } else if arg == ffi::Py_False() {
            Ok(false)
        } else {
            Err(Fallback)
        }
    }
}

/// An optional `str` argument (any `str` instance, like pyo3's `PyString` downcast).
///
/// # Safety
///
/// `arg` must be null or a borrowed argument pointer valid for `'a`.
#[inline]
pub(crate) unsafe fn opt_str<'a>(py: Python<'_>, arg: *mut ffi::PyObject) -> Fast<Option<Borrowed<'a, '_, PyString>>> {
    // SAFETY: caller contract; type checked before the cast
    unsafe {
        if arg.is_null() || arg == ffi::Py_None() {
            Ok(None)
        } else if ffi::PyUnicode_Check(arg) != 0 {
            Ok(Some(Borrowed::from_ptr(py, arg).cast_unchecked()))
        } else {
            Err(Fallback)
        }
    }
}

/// The `allow_partial: PartialMode` argument (default `'off'`), converted like jiter's `FromPyObject`.
///
/// # Safety
///
/// `arg` must be null or a valid borrowed argument pointer.
#[inline]
pub(crate) unsafe fn partial_mode(py: Python<'_>, arg: *mut ffi::PyObject) -> Fast<jiter::PartialMode> {
    use jiter::PartialMode;
    // SAFETY: pointer comparisons against the singletons; type checked before the cast
    unsafe {
        if arg.is_null() || arg == ffi::Py_False() {
            Ok(PartialMode::Off)
        } else if arg == ffi::Py_True() {
            Ok(PartialMode::On)
        } else if ffi::PyUnicode_Check(arg) != 0 {
            match Borrowed::from_ptr(py, arg).cast_unchecked::<PyString>().to_str() {
                Ok("off") => Ok(PartialMode::Off),
                Ok("on") => Ok(PartialMode::On),
                Ok("trailing-strings") => Ok(PartialMode::TrailingStrings),
                _ => Err(Fallback),
            }
        } else {
            Err(Fallback)
        }
    }
}

/// The `METH_FASTCALL | METH_KEYWORDS` C function (pyo3 trampoline: attached marker, panics turned into
/// `PanicException`) of a `unsafe fn(Python, slf, args, nargs, kwnames) -> PyResult<*mut PyObject>`.
macro_rules! fast_kwargs_function {
    ($function:path) => {
        pyo3::impl_::trampoline::get_trampoline_function!(fastcall_cfunction_with_keywords, $function)
    };
}
pub(crate) use fast_kwargs_function;
