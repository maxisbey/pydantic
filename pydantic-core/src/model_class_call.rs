//! Instantiation of Pydantic model classes through the vectorcall protocol (CPython 3.12+, non-free-threaded builds:
//! this module isn't built otherwise).
//!
//! CPython instantiates a class whose metaclass doesn't override `__call__()` with `type.__call__` (`type_call()`),
//! which it reaches through the `tp_call` protocol: the arguments -- given by the interpreter as a C array plus a
//! tuple of keyword names (the vectorcall convention) -- are first packed into a tuple and a dict
//! (`_PyObject_MakeTpCall()`), `tp_new` and `tp_init` get these, and for a class whose `__init__()` is a Python
//! function the generic `tp_init` slot (`slot_tp_init()`) unpacks the dict into a C array plus keyword names again
//! (`_PyObject_Call_Prepend()`) to call the function... whose `**data` parameter is then built as yet another dict.
//! For `Model(a=1, b=2)` that is two throwaway dicts, a keyword names tuple and an arguments array per instance.
//!
//! Since Python 3.12, `type` has the `Py_TPFLAGS_HAVE_VECTORCALL` flag *inherited by heap metaclasses* which don't
//! override `__call__()` (CPython clears it if `__call__` is assigned later), which makes the interpreter call a
//! class through the `tp_vectorcall` function pointer *of the class object itself* when it is set -- it is for many
//! built-in types, and so far never for heap types (it isn't inherited either).
//!
//! `model_class_vectorcall()` is such a function for the classes of Pydantic models: it does exactly what
//! `type_call()` does for them -- `object.__new__()`, then the `__init__()` Python function found in the MRO --
//! but calls that function directly with the arguments array it received (the instance prepended in place, as the
//! vectorcall protocol permits), i.e. what `slot_tp_init()` ends up doing minus the packing and unpacking. In any
//! other situation than the one it knows (see the function), it does what the interpreter does for a class without
//! the pointer: pack the arguments and go through the `tp_call` slot of the metaclass.
//!
//! `install()` sets that pointer on a model class; `ModelValidator` does it for its class when built.
use std::ffi::c_void;
use std::sync::atomic::{AtomicPtr, AtomicU32, Ordering};

use pyo3::ffi;
use pyo3::prelude::*;

use crate::model_class_lookup::{consistent_lookups, type_lookup};

/// The interned `'__init__'` string (set by `init_statics()`, lives forever).
static INIT_STR: AtomicPtr<ffi::PyObject> = AtomicPtr::new(std::ptr::null_mut());

/// An empty tuple (set by `init_statics()`, lives forever).
static EMPTY_TUPLE: AtomicPtr<ffi::PyObject> = AtomicPtr::new(std::ptr::null_mut());

/// `type_call()`, the `tp_call` slot of `type` (set by `init_statics()`).
static TYPE_CALL: AtomicPtr<c_void> = AtomicPtr::new(std::ptr::null_mut());

/// `object_new()`, the `tp_new` slot of `object` (set by `init_statics()`).
static OBJECT_NEW: AtomicPtr<c_void> = AtomicPtr::new(std::ptr::null_mut());

/// `slot_tp_init()`, CPython's generic `tp_init` slot of classes whose `__init__` (as found in the MRO) is
/// implemented in Python -- not exposed by the C API: recorded by `install()` from the first class it is given
/// whose `__init__` is a plain function (null until then, which just keeps the fast lane closed).
static SLOT_TP_INIT: AtomicPtr<c_void> = AtomicPtr::new(std::ptr::null_mut());

/// What `model_class_vectorcall()` needs to know about a class, remembered per class for as long as its type version
/// tag is unchanged (see `ClassCache`).
struct Resolved {
    /// `__init__` as found in the MRO (borrowed), a plain Python function; null if it isn't one (or is missing).
    init: *mut ffi::PyObject,
}

/// One entry of `ClassCache`.
struct ClassEntry {
    tp: AtomicPtr<ffi::PyTypeObject>,
    /// The type version tag the entry was filled at; 0: empty.
    version: AtomicU32,
    init: AtomicPtr<ffi::PyObject>,
}

/// A small direct-mapped cache of `Resolved` per class, keyed by the class and its type version tag: what names
/// resolve to in the MRO of a class only changes when the class or a base is modified, which resets the tag of the
/// class and of all its subclasses (`PyType_Modified()`; tags are never reused) -- what CPython's own type attribute
/// cache relies on. This one saves the probe of that cache (and the reference count traffic on what it finds)
/// per instantiation. Non-free-threaded builds only (the GIL serializes everything here).
struct ClassCache {
    entries: [ClassEntry; CLASS_CACHE_SIZE],
}

const CLASS_CACHE_BITS: u32 = 10;
const CLASS_CACHE_SIZE: usize = 1 << CLASS_CACHE_BITS;

#[allow(clippy::declare_interior_mutable_const)]
const EMPTY_CLASS_ENTRY: ClassEntry = ClassEntry {
    tp: AtomicPtr::new(std::ptr::null_mut()),
    version: AtomicU32::new(0),
    init: AtomicPtr::new(std::ptr::null_mut()),
};

static CLASS_CACHE: ClassCache = ClassCache {
    entries: [EMPTY_CLASS_ENTRY; CLASS_CACHE_SIZE],
};

impl ClassCache {
    #[inline]
    fn entry(&self, tp: *mut ffi::PyTypeObject) -> &ClassEntry {
        // (type objects are large and allocated all over the heap: a multiplicative hash of the address)
        let hash = ((tp as usize) >> 4).wrapping_mul(0x9E37_79B9_7F4A_7C15_u64 as usize);
        &self.entries[hash >> (usize::BITS - CLASS_CACHE_BITS)]
    }

    /// What is remembered for `tp` as it is now, if anything.
    #[inline]
    unsafe fn get(&self, tp: *mut ffi::PyTypeObject) -> Option<Resolved> {
        let entry = self.entry(tp);
        let version = entry.version.load(Ordering::Acquire);
        // SAFETY (caller): `tp` is a valid type object.
        if version != 0 && entry.tp.load(Ordering::Relaxed) == tp && unsafe { (*tp).tp_version_tag } == version {
            Some(Resolved {
                init: entry.init.load(Ordering::Relaxed),
            })
        } else {
            None
        }
    }

    /// Resolve things for `tp` (through the type attribute cache, which assigns a version tag if there is none) and
    /// remember them; `None` if that can't be done consistently (see `consistent_lookups()`: nothing is remembered
    /// then, nor to be used).
    #[cold]
    unsafe fn resolve(&self, tp: *mut ffi::PyTypeObject) -> Option<Resolved> {
        unsafe {
            // (borrowed; the pointer stays valid for as long as the version tag it was found under is that of the
            // class, only a modification of a namespace along the MRO -- which resets it -- releasing it)
            let ([mut init], version) = consistent_lookups(tp, [INIT_STR.load(Ordering::Relaxed)])?;
            if !init.is_null() && ffi::Py_TYPE(init) != std::ptr::addr_of_mut!(ffi::PyFunction_Type) {
                init = std::ptr::null_mut();
            }
            let entry = self.entry(tp);
            entry.version.store(0, Ordering::Release);
            entry.tp.store(tp, Ordering::Relaxed);
            entry.init.store(init, Ordering::Relaxed);
            entry.version.store(version, Ordering::Release);
            Some(Resolved { init })
        }
    }
}

/// A slot function pointer as an untyped pointer (null if unset).
macro_rules! pointer_of {
    ($slot:expr) => {
        match $slot {
            Some(f) => f as *mut c_void,
            None => std::ptr::null_mut(),
        }
    };
}

/// Create the objects / record the pointers the functions of this module rely on (idempotent). To be called at
/// module initialization, before `install()` can be.
pub fn init_statics(py: Python<'_>) -> PyResult<()> {
    // SAFETY: creating (and leaking) an interned string and a tuple; reading slots of valid static type objects.
    unsafe {
        if INIT_STR.load(Ordering::Relaxed).is_null() {
            let s = ffi::PyUnicode_InternFromString(c"__init__".as_ptr());
            if s.is_null() {
                return Err(PyErr::fetch(py));
            }
            INIT_STR.store(s, Ordering::Relaxed);
        }
        if EMPTY_TUPLE.load(Ordering::Relaxed).is_null() {
            let t = ffi::PyTuple_New(0);
            if t.is_null() {
                return Err(PyErr::fetch(py));
            }
            EMPTY_TUPLE.store(t, Ordering::Relaxed);
        }
        TYPE_CALL.store(
            pointer_of!((*std::ptr::addr_of!(ffi::PyType_Type)).tp_call),
            Ordering::Relaxed,
        );
        OBJECT_NEW.store(
            pointer_of!((*std::ptr::addr_of!(ffi::PyBaseObject_Type)).tp_new),
            Ordering::Relaxed,
        );
    }
    Ok(())
}

/// Make `model_class_vectorcall()` the vectorcall function of the class `cls` -- a heap type whose `__init__` (as
/// found in the MRO) is a Python function: the classes the fast lane is for, see there -- unless it (or anything
/// else) already is. Idempotent; a no-op where this doesn't apply.
///
/// This changes nothing to what calling the class does (see `model_class_vectorcall()`), only how much it costs --
/// but for one detail of invalid calls: with a vectorcall function, the interpreter checks keyword argument names to
/// be strings (`cls(**{1: 2})` is a `TypeError`) before calling anything, instead of `type.__call__()` running into
/// it when calling `__init__`, i.e. after `__new__`.
pub fn install(cls: &Bound<'_, pyo3::types::PyType>) {
    // SAFETY: `cls` is a valid type object; the GIL is held (no concurrent readers of the slot being written: this
    // module is only built for the non-free-threaded flavor); the statics were initialized at module initialization.
    unsafe {
        let tp = cls.as_type_ptr();
        if (*tp).tp_flags & ffi::Py_TPFLAGS_HEAPTYPE == 0 || (*tp).tp_vectorcall.is_some() {
            return;
        }
        if INIT_STR.load(Ordering::Relaxed).is_null() {
            // (module initialization didn't complete; never the case in practice)
            return;
        }
        let init = type_lookup(tp, INIT_STR.load(Ordering::Relaxed));
        if init.is_null() || ffi::Py_TYPE(init) != std::ptr::addr_of_mut!(ffi::PyFunction_Type) {
            return;
        }
        if SLOT_TP_INIT.load(Ordering::Relaxed).is_null() {
            // What CPython computes as the `tp_init` slot of a class is a pure function of what `__init__` resolves
            // to in its MRO (`update_one_slot()`): for a plain Python function, its generic `slot_tp_init`.
            SLOT_TP_INIT.store(pointer_of!((*tp).tp_init), Ordering::Relaxed);
        }
        (*tp).tp_vectorcall = Some(model_class_vectorcall);
    }
}

/// The vectorcall function of model classes: `cls(*args, **kwargs)` as `type.__call__` does it.
///
/// The fast lane is taken when all of these hold (checked on every call, as any of them can change at any time):
///
/// - the metaclass calls classes like `type` does (its `tp_call` is `type`'s -- if it defines `__call__()` in
///   Python, CPython doesn't route calls here in the first place);
/// - `cls.__new__` is `object.__new__` (`tp_new` slot), whose result then doesn't depend on the arguments (they are
///   only checked to be absent when `__init__` isn't overridden, which it is here) -- it raises for abstract classes;
/// - `cls.__init__`, as found in the MRO (what both the `tp_init` slot computation and `slot_tp_init()` look at), is
///   a plain Python function and the `tp_init` slot is indeed CPython's generic one calling it.
///
/// in which case this is `type_call()` unrolled: `tp_new` (with no arguments, equivalent as per the above), the type
/// check of the result (an exact instance), then `slot_tp_init()`: the function called by vectorcall with the
/// instance followed by the original arguments (`_PyObject_Call_Prepend()` semantics), whose result must be `None`.
/// The C recursion accounting of `_PyObject_MakeTpCall()` is kept.
///
/// (One difference, unreachable from Python code: duplicate names in `kwnames` -- which only a C caller could
/// produce -- reach the function instead of being collapsed by the intermediate dict.)
unsafe extern "C" fn model_class_vectorcall(
    cls: *mut ffi::PyObject,
    args: *const *mut ffi::PyObject,
    nargsf: usize,
    kwnames: *mut ffi::PyObject,
) -> *mut ffi::PyObject {
    unsafe {
        let tp = cls.cast::<ffi::PyTypeObject>();
        let nargs = ffi::PyVectorcall_NARGS(nargsf);
        let metatype = ffi::Py_TYPE(cls);

        let fast = pointer_of!((*metatype).tp_call) == TYPE_CALL.load(Ordering::Relaxed)
            && pointer_of!((*tp).tp_new) == OBJECT_NEW.load(Ordering::Relaxed)
            && {
                let slot_tp_init = SLOT_TP_INIT.load(Ordering::Relaxed);
                !slot_tp_init.is_null() && pointer_of!((*tp).tp_init) == slot_tp_init
            };
        if fast
            && let Some(resolved) = CLASS_CACHE.get(tp).or_else(|| CLASS_CACHE.resolve(tp))
            && !resolved.init.is_null()
        {
            return new_and_init(tp, &resolved, args, nargs, nargsf, kwnames);
        }
        generic_call(cls, metatype, args, nargs, kwnames)
    }
}

/// The fast lane of `model_class_vectorcall()`, see there.
#[inline]
unsafe fn new_and_init(
    tp: *mut ffi::PyTypeObject,
    resolved: &Resolved,
    args: *const *mut ffi::PyObject,
    nargs: ffi::Py_ssize_t,
    nargsf: usize,
    kwnames: *mut ffi::PyObject,
) -> *mut ffi::PyObject {
    unsafe {
        let init = resolved.init;
        // A strong reference for the duration of the call, as `slot_tp_init()` holds:
        ffi::Py_INCREF(init);
        if ffi::Py_EnterRecursiveCall(c" while calling a Python object".as_ptr()) != 0 {
            ffi::Py_DECREF(init);
            return std::ptr::null_mut();
        }
        // `type_call()`: `obj = type->tp_new(type, args, kwds)` -- `object_new()`, for which no arguments is the same
        // as any when `__init__` is overridden:
        let object_new: ffi::newfunc = std::mem::transmute(OBJECT_NEW.load(Ordering::Relaxed));
        let obj = object_new(tp, EMPTY_TUPLE.load(Ordering::Relaxed), std::ptr::null_mut());
        if obj.is_null() {
            ffi::Py_LeaveRecursiveCall();
            ffi::Py_DECREF(init);
            return std::ptr::null_mut();
        }
        // `type_call()` then only initializes instances of the type (always the case for `object_new()`, whose
        // instances are of that exact type), through the `tp_init` of their type -- `slot_tp_init()` here, i.e.
        // the `__init__` found in the MRO of that same type (`init`, a function: called unbound with the instance
        // prepended to the arguments):
        debug_assert!(ffi::Py_TYPE(obj) == tp);
        let kwnames = if !kwnames.is_null() && ffi::PyTuple_GET_SIZE(kwnames) == 0 {
            // (what the packing into a dict and back makes of it)
            std::ptr::null_mut()
        } else {
            kwnames
        };
        let nkwargs = if kwnames.is_null() {
            0
        } else {
            ffi::PyTuple_GET_SIZE(kwnames)
        };
        let total = (nargs + nkwargs) as usize;
        let res = if nargsf & ffi::PY_VECTORCALL_ARGUMENTS_OFFSET != 0 {
            // The caller lets us use `args[-1]` temporarily:
            let slot = args.cast_mut().sub(1);
            let saved = *slot;
            *slot = obj;
            let res = ffi::PyObject_Vectorcall(init, slot, (nargs + 1) as usize, kwnames);
            *slot = saved;
            res
        } else {
            let mut prepended: Vec<*mut ffi::PyObject> = Vec::with_capacity(total + 1);
            prepended.push(obj);
            for i in 0..total {
                prepended.push(*args.add(i));
            }
            ffi::PyObject_Vectorcall(init, prepended.as_ptr(), (nargs + 1) as usize, kwnames)
        };
        ffi::Py_LeaveRecursiveCall();
        ffi::Py_DECREF(init);
        if res.is_null() {
            ffi::Py_DECREF(obj);
            return std::ptr::null_mut();
        }
        if res != ffi::Py_None() {
            ffi::PyErr_Format(
                ffi::PyExc_TypeError,
                c"__init__() should return None, not '%.200s'".as_ptr(),
                (*ffi::Py_TYPE(res)).tp_name,
            );
            ffi::Py_DECREF(res);
            ffi::Py_DECREF(obj);
            return std::ptr::null_mut();
        }
        ffi::Py_DECREF(res);
        obj
    }
}

/// What the interpreter does to call `cls` when it has no vectorcall function (`_PyObject_MakeTpCall()`): the
/// `tp_call` slot of the metaclass, with the arguments packed as a tuple and a dict.
#[cold]
unsafe fn generic_call(
    cls: *mut ffi::PyObject,
    metatype: *mut ffi::PyTypeObject,
    args: *const *mut ffi::PyObject,
    nargs: ffi::Py_ssize_t,
    kwnames: *mut ffi::PyObject,
) -> *mut ffi::PyObject {
    unsafe {
        let Some(tp_call) = (*metatype).tp_call else {
            ffi::PyErr_Format(
                ffi::PyExc_TypeError,
                c"'%.200s' object is not callable".as_ptr(),
                (*metatype).tp_name,
            );
            return std::ptr::null_mut();
        };
        let argstuple = ffi::PyTuple_New(nargs);
        if argstuple.is_null() {
            return std::ptr::null_mut();
        }
        for i in 0..nargs {
            let arg = *args.add(i as usize);
            ffi::Py_INCREF(arg);
            ffi::PyTuple_SET_ITEM(argstuple, i, arg);
        }
        let nkwargs = if kwnames.is_null() {
            0
        } else {
            ffi::PyTuple_GET_SIZE(kwnames)
        };
        let kwdict = if nkwargs == 0 {
            std::ptr::null_mut()
        } else {
            let kwdict = ffi::PyDict_New();
            if kwdict.is_null() {
                ffi::Py_DECREF(argstuple);
                return std::ptr::null_mut();
            }
            for i in 0..nkwargs {
                let key = ffi::PyTuple_GET_ITEM(kwnames, i);
                let value = *args.add((nargs + i) as usize);
                if ffi::PyDict_SetItem(kwdict, key, value) != 0 {
                    ffi::Py_DECREF(kwdict);
                    ffi::Py_DECREF(argstuple);
                    return std::ptr::null_mut();
                }
            }
            kwdict
        };
        let mut result = std::ptr::null_mut();
        if ffi::Py_EnterRecursiveCall(c" while calling a Python object".as_ptr()) == 0 {
            result = tp_call(cls, argstuple, kwdict);
            ffi::Py_LeaveRecursiveCall();
        }
        ffi::Py_DECREF(argstuple);
        if !kwdict.is_null() {
            ffi::Py_DECREF(kwdict);
        }
        result
    }
}
