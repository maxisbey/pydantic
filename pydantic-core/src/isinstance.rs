//! `isinstance(inst, cls)` (`PyObject_IsInstance()`), cheaper for classes whose metaclass isn't exactly `type` but
//! doesn't customize `__instancecheck__()` either -- first of all Pydantic models: `ModelMetaclass` (an `ABCMeta`)
//! sets `__instancecheck__ = type.__instancecheck__`.
//!
//! For such a class, the interpreter looks `__instancecheck__` up on the metaclass, finds the built-in method of
//! `type`, binds it to the class (allocating a method object), calls it inside a recursion check, and converts its
//! result back to an int; the method itself does what `isinstance()` does inline for a class whose metaclass is
//! exactly `type`: a subtype check, then a look at `inst.__class__` (for proxies). Model validators do one such
//! check per validation (is the input already an instance?), union and `list[Model]` validations many.
//! `isinstance()` here recognizes that case (one MRO lookup on the metaclass, through the type attribute cache) and
//! does the same subtype and `__class__` checks directly, inside the same recursion check: same result, same
//! exceptions. Anything else (metaclass `__instancecheck__()` overrides such as `ABCMeta`'s, tuples, unions,
//! non-types) is left to `PyObject_IsInstance()`.
use pyo3::ffi;
use pyo3::prelude::*;

/// `isinstance(inst, cls)`.
#[inline]
pub fn isinstance(inst: &Bound<'_, PyAny>, cls: &Bound<'_, PyAny>) -> PyResult<bool> {
    // SAFETY: valid object pointers, GIL held.
    unsafe {
        let (inst_ptr, cls_ptr) = (inst.as_ptr(), cls.as_ptr());
        // (the quick exact match test `PyObject_IsInstance()` starts with)
        if ffi::Py_TYPE(inst_ptr).cast() == cls_ptr {
            return Ok(true);
        }
        #[cfg(not(any(PyPy, GraalPy, Py_LIMITED_API)))]
        if let Some(result) = implementation::isinstance_type_semantics(inst.py(), inst_ptr, cls_ptr) {
            return result;
        }
        match ffi::PyObject_IsInstance(inst_ptr, cls_ptr) {
            -1 => Err(PyErr::fetch(inst.py())),
            result => Ok(result == 1),
        }
    }
}

/// Whether `isinstance()` checks against the class `cls` are plain `type.__instancecheck__()` ones: the metaclass is
/// `type`, or (as `ModelMetaclass` does) resolves `__instancecheck__` to `type`'s -- i.e. subtype checks of the type
/// of the instance and of its `__class__` attribute, which for an instance of a type such as `dict` run no other code
/// and give false unless that type is a subclass of `cls`. Always false where this can't be established.
#[inline]
pub fn has_plain_instancecheck(cls: &Bound<'_, pyo3::types::PyType>) -> bool {
    #[cfg(not(any(PyPy, GraalPy, Py_LIMITED_API)))]
    // SAFETY: a valid type object pointer, GIL held.
    unsafe {
        let metatype = ffi::Py_TYPE(cls.as_ptr());
        metatype == std::ptr::addr_of_mut!(ffi::PyType_Type)
            || implementation::has_type_instancecheck(cls.py(), metatype)
    }
    #[cfg(any(PyPy, GraalPy, Py_LIMITED_API))]
    {
        let _ = cls;
        false
    }
}

#[cfg(not(any(PyPy, GraalPy, Py_LIMITED_API)))]
mod implementation {
    use std::sync::atomic::{AtomicPtr, Ordering};

    use pyo3::prelude::*;
    use pyo3::{ffi, intern};

    use crate::model_class_lookup::type_lookup;

    /// `type.__dict__['__instancecheck__']` (the descriptor of the built-in method; a borrowed reference to an
    /// object living forever), null until first needed.
    static TYPE_INSTANCECHECK: AtomicPtr<ffi::PyObject> = AtomicPtr::new(std::ptr::null_mut());

    /// The version tag under which a metaclass (in practice Pydantic's `ModelMetaclass`) was last seen resolving
    /// `__instancecheck__` to `type.__instancecheck__`; 0 (never a valid tag) if none. CPython resets the tag of a
    /// class whenever a lookup in its MRO could give a different result and (from Python 3.11 on, which this is
    /// limited to) never assigns the same tag twice, to any class, so a metaclass currently having this tag does
    /// resolve `__instancecheck__` that way.
    #[cfg(all(Py_3_11, not(Py_GIL_DISABLED)))]
    static VERIFIED_METATYPE_TAG: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

    /// The current version tag of a type, 0 if none is assigned.
    #[cfg(all(Py_3_11, not(Py_GIL_DISABLED)))]
    #[inline]
    unsafe fn version_tag(tp: *mut ffi::PyTypeObject) -> u32 {
        unsafe {
            #[cfg(not(Py_3_12))]
            if (*tp).tp_flags & ffi::Py_TPFLAGS_VALID_VERSION_TAG == 0 {
                return 0;
            }
            (*tp).tp_version_tag
        }
    }

    /// Whether `metatype` resolves `__instancecheck__` (as the interpreter looks it up for `isinstance()`) to
    /// `type.__instancecheck__`.
    #[inline]
    pub(super) unsafe fn has_type_instancecheck(py: Python<'_>, metatype: *mut ffi::PyTypeObject) -> bool {
        unsafe {
            #[cfg(all(Py_3_11, not(Py_GIL_DISABLED)))]
            let tag_before = {
                let tag = version_tag(metatype);
                if tag != 0 && tag == VERIFIED_METATYPE_TAG.load(Ordering::Relaxed) {
                    return true;
                }
                tag
            };
            let mut expected = TYPE_INSTANCECHECK.load(Ordering::Relaxed);
            if expected.is_null() {
                expected = type_instancecheck(py);
                if expected.is_null() {
                    return false;
                }
            }
            if type_lookup(metatype, intern!(py, "__instancecheck__").as_ptr()) != expected {
                return false;
            }
            // (only remember a state known to be the one looked up: same, valid, tag before and after)
            #[cfg(all(Py_3_11, not(Py_GIL_DISABLED)))]
            if tag_before != 0 && version_tag(metatype) == tag_before {
                VERIFIED_METATYPE_TAG.store(tag_before, Ordering::Relaxed);
            }
            true
        }
    }

    #[cold]
    unsafe fn type_instancecheck(py: Python<'_>) -> *mut ffi::PyObject {
        unsafe {
            let descriptor = type_lookup(
                std::ptr::addr_of_mut!(ffi::PyType_Type),
                intern!(py, "__instancecheck__").as_ptr(),
            );
            TYPE_INSTANCECHECK.store(descriptor, Ordering::Relaxed);
            descriptor
        }
    }

    /// `Some(isinstance(inst, cls))` if `cls` is a class (`inst` not being an exact instance of it) whose metaclass
    /// isn't `type` but resolves `__instancecheck__` to `type.__instancecheck__()`; `None` otherwise.
    #[inline]
    pub(super) unsafe fn isinstance_type_semantics(
        py: Python<'_>,
        inst: *mut ffi::PyObject,
        cls: *mut ffi::PyObject,
    ) -> Option<PyResult<bool>> {
        unsafe {
            let metatype = ffi::Py_TYPE(cls);
            if metatype == std::ptr::addr_of_mut!(ffi::PyType_Type) || ffi::PyType_Check(cls) == 0 {
                // (respectively what `PyObject_IsInstance()` handles inline itself, and not a class)
                return None;
            }
            // What the interpreter looks up (on the metaclass, binding it to `cls`) and calls:
            if !has_type_instancecheck(py, metatype) {
                return None;
            }
            // ... inside this recursion check:
            if ffi::Py_EnterRecursiveCall(c" in __instancecheck__".as_ptr()) != 0 {
                return Some(Err(PyErr::fetch(py)));
            }
            let result = object_isinstance(py, inst, cls.cast());
            ffi::Py_LeaveRecursiveCall();
            Some(result)
        }
    }

    /// What `type.__instancecheck__(cls, inst)` computes (CPython's `object_isinstance()` for a type `cls`): whether
    /// `type(inst)` is a subtype of `cls`, or else whether `inst.__class__` is a different object, a type, and a
    /// subtype of `cls`.
    #[inline]
    unsafe fn object_isinstance(
        py: Python<'_>,
        inst: *mut ffi::PyObject,
        cls: *mut ffi::PyTypeObject,
    ) -> PyResult<bool> {
        unsafe {
            if ffi::PyObject_TypeCheck(inst, cls) != 0 {
                return Ok(true);
            }
            if has_object_class_attribute(ffi::Py_TYPE(inst)) {
                // (`inst.__class__` is `type(inst)`, not a subtype as just established)
                return Ok(false);
            }
            let mut class_attribute: *mut ffi::PyObject = std::ptr::null_mut();
            let found = ffi::compat::PyObject_GetOptionalAttr(
                inst,
                intern!(py, "__class__").as_ptr(),
                &raw mut class_attribute,
            );
            if class_attribute.is_null() {
                return if found == -1 { Err(PyErr::fetch(py)) } else { Ok(false) };
            }
            let result = class_attribute != ffi::Py_TYPE(inst).cast()
                && ffi::PyType_Check(class_attribute) != 0
                && ffi::PyType_IsSubtype(class_attribute.cast(), cls) != 0;
            ffi::Py_DECREF(class_attribute);
            Ok(result)
        }
    }

    /// Whether instances of (exactly) `tp` are known to have `type(inst)` as their `__class__` attribute: the case
    /// of the built-in types validation inputs are usually made of, which are immutable, use the generic attribute
    /// access and leave `__class__` to `object`'s data descriptor (whose getter returns the type of the instance,
    /// and which as a data descriptor found in the MRO is what the generic attribute access returns).
    #[inline]
    unsafe fn has_object_class_attribute(tp: *mut ffi::PyTypeObject) -> bool {
        unsafe {
            tp == std::ptr::addr_of_mut!(ffi::PyDict_Type)
                || tp == std::ptr::addr_of_mut!(ffi::PyList_Type)
                || tp == std::ptr::addr_of_mut!(ffi::PyUnicode_Type)
                || tp == std::ptr::addr_of_mut!(ffi::PyLong_Type)
                || tp == std::ptr::addr_of_mut!(ffi::PyFloat_Type)
                || tp == std::ptr::addr_of_mut!(ffi::PyBool_Type)
                || tp == std::ptr::addr_of_mut!(ffi::PyTuple_Type)
                || tp == std::ptr::addr_of_mut!(ffi::PyBytes_Type)
                || tp == ffi::Py_TYPE(ffi::Py_None())
        }
    }
}
