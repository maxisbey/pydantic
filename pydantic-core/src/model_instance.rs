//! The per-instance state of Pydantic models -- `__dict__` and the `__pydantic_extra__`, `__pydantic_private__`
//! and `__pydantic_fields_set__` slots of `BaseModel.__slots__` -- as model validators and serializers read it
//! (`getattr(instance, name)`) and write it (`object.__setattr__(instance, name, value)`, i.e.
//! `PyObject_GenericSetAttr()`).
//!
//! In C API terms, both resolve `name` in the MRO of the instance's class -- normally to the data descriptors
//! CPython creates for `__slots__` (a getset descriptor for `__dict__`, member descriptors for the others), which
//! take precedence over anything else -- and call the descriptor. Reads first go through the class' attribute
//! access slot, which for models is CPython's generic slot for classes having a Python `__getattr__()`
//! (`BaseModel` defines one): two more MRO lookups (`__getattr__`, `__getattribute__`) plus some reference
//! counting per access before `object.__getattribute__()` gets to the descriptor.
//!
//! `InstanceAttributes` (one per model validator/serializer, for its class) and `TypeCache` (a fixed set of
//! entries indexed by class, for code without such an owner) make these lookups once per class and remember the
//! descriptors together with the class' *version tag*, which CPython invalidates whenever anything that could
//! change the outcome of a lookup happens (an attribute of the class or of any class of its MRO is set or deleted,
//! `__bases__` is assigned, ...): as long as the tag is the remembered one, the same descriptors are called
//! directly -- same calls, same results, same exceptions, minus the lookups. Instances of other classes than an
//! `InstanceAttributes`' (subclasses of the model, duck-typed values), classes customizing `__getattribute__`
//! (for reads), classes shadowing these names with something else, and Python implementations or versions where
//! this can't be established take the generic paths.
use pyo3::prelude::*;
use pyo3::types::{PyString, PyType};
use pyo3::{ffi, intern};

/// One of the per-instance attributes of a model.
#[derive(Debug, Clone, Copy)]
pub enum InstanceAttribute {
    /// `__dict__` (the fields values)
    Dict = 0,
    /// `__pydantic_extra__`
    Extra = 1,
    /// `__pydantic_private__`
    Private = 2,
    /// `__pydantic_fields_set__`
    FieldsSet = 3,
}

impl InstanceAttribute {
    /// The (interned) attribute name.
    pub fn name(self, py: Python<'_>) -> &Bound<'_, PyString> {
        match self {
            Self::Dict => intern!(py, "__dict__"),
            Self::Extra => intern!(py, "__pydantic_extra__"),
            Self::Private => intern!(py, "__pydantic_private__"),
            Self::FieldsSet => intern!(py, "__pydantic_fields_set__"),
        }
    }
}

pub use implementation::InstanceAttributes;
#[cfg(all(Py_3_11, not(any(PyPy, GraalPy, Py_LIMITED_API, Py_GIL_DISABLED))))]
pub use implementation::TypeCache;

impl std::fmt::Debug for InstanceAttributes {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("InstanceAttributes")
    }
}

/// `object.__setattr__(obj, name, value)` (`PyObject_GenericSetAttr()`): sets the attribute through the data
/// descriptor found in the MRO of the class if any, in the instance `__dict__` otherwise -- never through a
/// `__setattr__()` of the class.
#[cfg(not(all(Py_3_11, not(any(PyPy, GraalPy, Py_LIMITED_API, Py_GIL_DISABLED)))))]
pub fn generic_setattr(obj: &Bound<'_, PyAny>, name: &Bound<'_, PyString>, value: &Bound<'_, PyAny>) -> PyResult<()> {
    // SAFETY: valid object pointers; -1 is returned with an exception set.
    unsafe {
        if ffi::PyObject_GenericSetAttr(obj.as_ptr(), name.as_ptr(), value.as_ptr()) == 0 {
            Ok(())
        } else {
            Err(PyErr::fetch(obj.py()))
        }
    }
}

#[cfg(all(Py_3_11, not(any(PyPy, GraalPy, Py_LIMITED_API, Py_GIL_DISABLED))))]
mod implementation {
    use std::ffi::{c_int, c_void};
    use std::sync::atomic::{AtomicPtr, AtomicU8, AtomicU32, Ordering};

    use pyo3::{Python, intern};

    use super::{Bound, InstanceAttribute, Py, PyAny, PyErr, PyResult, PyType, ffi};
    use crate::model_class_lookup::{generic_getattr_hook, object_getattribute_descriptor, type_lookup};

    /// How the attributes of the instances of (exactly) a class can be accessed, as established by `resolve()`
    /// under a version tag of the class.
    #[derive(Clone, Copy, PartialEq, Eq)]
    #[repr(u8)]
    enum Access {
        /// Through the generic paths only (some name doesn't resolve to the kind of descriptor `__slots__` creates).
        Generic = 0,
        /// Writes can call the descriptors directly; reads go through the generic path (the class customizes
        /// `__getattribute__`, or has an attribute access slot other than `object`'s or the generic hook one).
        DirectSet = 1,
        /// Both reads and writes can call the descriptors directly.
        Direct = 2,
    }

    /// The descriptors of the four attributes (indexed by `InstanceAttribute`) for some class.
    type Descriptors = [*mut ffi::PyObject; 4];

    const GENERIC: (Access, Descriptors) = (Access::Generic, [std::ptr::null_mut(); 4]);

    /// What is remembered for one class: under which version tag of which class which access was established,
    /// with the descriptors for the direct accesses (borrowed pointers: the descriptors are owned by the namespace
    /// of a class of the MRO, and any change there invalidates the tag before anything else can run).
    ///
    /// Entries are read and written with the GIL held and no code able to release it in between, which keeps the
    /// fields consistent with each other (this isn't compiled in free-threaded builds).
    pub struct Entry {
        class: AtomicPtr<ffi::PyTypeObject>,
        /// 0 (never a valid tag) for an empty entry.
        tag: AtomicU32,
        /// An `Access` value.
        access: AtomicU8,
        descriptors: [AtomicPtr<ffi::PyObject>; 4],
    }

    /// The current version tag of a type: 0 if none is assigned (CPython assigns them lazily, on MRO lookups, and
    /// resets them on modifications; from Python 3.11 on, a given value is never assigned twice in a process).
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

    /// Establish how instances of (exactly) `tp` can be accessed right now: the access, the descriptors, and the
    /// version tag of `tp` this holds under (0 if it can't be remembered).
    #[cold]
    unsafe fn resolve(py: Python<'_>, tp: *mut ffi::PyTypeObject) -> (Access, Descriptors, u32) {
        unsafe {
            // A lookup first, so that a version tag gets assigned if there is none (and if one can be).
            let getattribute = type_lookup(tp, intern!(py, "__getattribute__").as_ptr());
            let tag = version_tag(tp);
            if tag == 0 {
                // (a class modified more times than CPython is willing to version: nothing can be remembered)
                return (GENERIC.0, GENERIC.1, 0);
            }
            let mut descriptors = [std::ptr::null_mut(); 4];
            let mut access = Access::DirectSet;
            for attribute in [
                InstanceAttribute::Dict,
                InstanceAttribute::Extra,
                InstanceAttribute::Private,
                InstanceAttribute::FieldsSet,
            ] {
                let expected_type = match attribute {
                    InstanceAttribute::Dict => std::ptr::addr_of_mut!(ffi::PyGetSetDescr_Type),
                    _ => std::ptr::addr_of_mut!(ffi::PyMemberDescr_Type),
                };
                let descriptor = type_lookup(tp, attribute.name(py).as_ptr());
                // The kind of data descriptor `__slots__` creates for that name (whose `__get__()`, for what
                // matters below, has no side effect and raises `AttributeError` only for an unset slot):
                if descriptor.is_null()
                    || ffi::Py_TYPE(descriptor) != expected_type
                    || (*expected_type).tp_descr_get.is_none()
                    || (*expected_type).tp_descr_set.is_none()
                {
                    access = Access::Generic;
                    break;
                }
                descriptors[attribute as usize] = descriptor;
            }
            if access == Access::DirectSet {
                // Reads through the attribute access slot amount to `object.__getattribute__()` -- which calls the
                // data descriptor found in the MRO before considering anything else -- if the slot is `object`'s,
                // or if it is CPython's generic slot for a Python-level `__getattr__()`/`__getattribute__()` and the
                // `__getattribute__` in the MRO is `object`'s (the slot then calls the same function, and calls
                // `__getattr__()` only for an `AttributeError`).
                let slot = match (*tp).tp_getattro {
                    Some(f) => f as *mut c_void,
                    None => std::ptr::null_mut(),
                };
                // (`PyObject_GenericGetAttr`, read from `object` rather than taken as the address of the function,
                // which isn't necessarily the same pointer from another shared object)
                let object_slot = match (*std::ptr::addr_of_mut!(ffi::PyBaseObject_Type)).tp_getattro {
                    Some(f) => f as *mut c_void,
                    None => std::ptr::null_mut(),
                };
                let hook_slot = generic_getattr_hook();
                if (slot == object_slot || (!hook_slot.is_null() && slot == hook_slot))
                    && !getattribute.is_null()
                    && getattribute == object_getattribute_descriptor()
                {
                    access = Access::Direct;
                }
            }
            // The lookups above are dictionary lookups in the namespaces of the MRO, which in theory (keys that
            // aren't exact strings) could run code modifying the class: only remember a consistent state.
            if version_tag(tp) != tag {
                return (GENERIC.0, GENERIC.1, 0);
            }
            (access, descriptors, tag)
        }
    }

    impl Entry {
        #[allow(clippy::declare_interior_mutable_const)]
        const EMPTY: Self = Self::new();

        pub const fn new() -> Self {
            Self {
                class: AtomicPtr::new(std::ptr::null_mut()),
                tag: AtomicU32::new(0),
                access: AtomicU8::new(Access::Generic as u8),
                descriptors: [
                    AtomicPtr::new(std::ptr::null_mut()),
                    AtomicPtr::new(std::ptr::null_mut()),
                    AtomicPtr::new(std::ptr::null_mut()),
                    AtomicPtr::new(std::ptr::null_mut()),
                ],
            }
        }

        /// How instances of (exactly) `tp` can be accessed right now, from this entry if it is about `tp` under its
        /// current version tag, established (and stored in this entry) otherwise.
        #[inline]
        unsafe fn access(&self, py: Python<'_>, tp: *mut ffi::PyTypeObject) -> (Access, Descriptors) {
            unsafe {
                let tag = version_tag(tp);
                if tag != 0 && tag == self.tag.load(Ordering::Acquire) && tp == self.class.load(Ordering::Relaxed) {
                    let access = match self.access.load(Ordering::Relaxed) {
                        2 => Access::Direct,
                        1 => Access::DirectSet,
                        _ => Access::Generic,
                    };
                    return (
                        access,
                        std::array::from_fn(|i| self.descriptors[i].load(Ordering::Relaxed)),
                    );
                }
                self.miss(py, tp)
            }
        }

        #[cold]
        unsafe fn miss(&self, py: Python<'_>, tp: *mut ffi::PyTypeObject) -> (Access, Descriptors) {
            unsafe {
                let (access, descriptors, tag) = resolve(py, tp);
                if tag != 0 {
                    self.tag.store(0, Ordering::Relaxed);
                    self.class.store(tp, Ordering::Relaxed);
                    for (i, descriptor) in descriptors.iter().enumerate() {
                        self.descriptors[i].store(*descriptor, Ordering::Relaxed);
                    }
                    self.access.store(access as u8, Ordering::Relaxed);
                    self.tag.store(tag, Ordering::Release);
                }
                (access, descriptors)
            }
        }
    }

    #[cfg(Py_3_13)]
    unsafe extern "C" {
        // Declared in `Include/cpython/object.h` (not exposed by `pyo3-ffi`): the address of the `__dict__` pointer
        // of an instance (null if it can't have one). Only creates the dictionary for the types storing attributes
        // as inline values (excluded above; classes with `BaseModel`'s `__slots__` never are).
        fn _PyObject_GetDictPtr(obj: *mut ffi::PyObject) -> *mut *mut ffi::PyObject;
    }

    /// `Py_TPFLAGS_INLINE_VALUES` (`Include/object.h`, Python 3.13+; not exposed by `pyo3-ffi`).
    #[cfg(Py_3_13)]
    const TPFLAGS_INLINE_VALUES: std::ffi::c_ulong = 1 << 2;

    /// Something establishing how the instances of a class can be accessed.
    trait AccessSource {
        unsafe fn access(&self, py: Python<'_>, tp: *mut ffi::PyTypeObject) -> (Access, Descriptors);
    }

    /// `getattr(obj, name)` at the C level: a new reference, or null with an exception set.
    #[inline]
    unsafe fn get_raw(
        source: &impl AccessSource,
        py: Python<'_>,
        obj: *mut ffi::PyObject,
        attribute: InstanceAttribute,
    ) -> *mut ffi::PyObject {
        // SAFETY (of the callers): the GIL is held; `obj` is a valid object, and see `Entry` for the descriptors.
        unsafe {
            let tp = ffi::Py_TYPE(obj);
            if let (Access::Direct, descriptors) = source.access(py, tp) {
                let descriptor = descriptors[attribute as usize];
                // (what `object.__getattribute__()` does with the data descriptor it finds)
                ffi::Py_INCREF(descriptor);
                let get = (*ffi::Py_TYPE(descriptor)).tp_descr_get.unwrap();
                let result = get(descriptor, obj, tp.cast());
                ffi::Py_DECREF(descriptor);
                if !result.is_null() {
                    return result;
                }
                if ffi::PyErr_ExceptionMatches(ffi::PyExc_AttributeError) == 0 {
                    return result;
                }
                // An unset slot: `object.__getattribute__()` raises this `AttributeError`, which the generic slot
                // swallows to call `__getattr__()` instead. Only half-initialized instances get here: replay the
                // whole generic access (repeating the descriptor call, which has no side effect).
                ffi::PyErr_Clear();
            }
            ffi::PyObject_GetAttr(obj, attribute.name(py).as_ptr())
        }
    }

    /// `object.__setattr__(obj, name, value)` (`PyObject_GenericSetAttr()`) at the C level: 0, or -1 with an
    /// exception set.
    #[inline]
    unsafe fn set_raw(
        source: &impl AccessSource,
        py: Python<'_>,
        obj: *mut ffi::PyObject,
        attribute: InstanceAttribute,
        value: *mut ffi::PyObject,
    ) -> c_int {
        // SAFETY (of the callers): as for `get_raw()`.
        unsafe {
            let tp = ffi::Py_TYPE(obj);
            if let (Access::Direct | Access::DirectSet, descriptors) = source.access(py, tp) {
                let descriptor = descriptors[attribute as usize];
                // (what `PyObject_GenericSetAttr()` does with the descriptor having a `__set__()` it finds)
                ffi::Py_INCREF(descriptor);
                let set = (*ffi::Py_TYPE(descriptor)).tp_descr_set.unwrap();
                let result = set(descriptor, obj, value);
                ffi::Py_DECREF(descriptor);
                return result;
            }
            ffi::PyObject_GenericSetAttr(obj, attribute.name(py).as_ptr(), value)
        }
    }

    /// `getattr(obj, name)`.
    #[inline]
    fn get<'py>(
        source: &impl AccessSource,
        obj: &Bound<'py, PyAny>,
        attribute: InstanceAttribute,
    ) -> PyResult<Bound<'py, PyAny>> {
        // SAFETY: a valid object, GIL held; a new reference or null with an exception set is returned.
        unsafe { Bound::from_owned_ptr_or_err(obj.py(), get_raw(source, obj.py(), obj.as_ptr(), attribute)) }
    }

    /// `object.__setattr__(obj, name, value)`.
    #[inline]
    fn set(
        source: &impl AccessSource,
        obj: &Bound<'_, PyAny>,
        attribute: InstanceAttribute,
        value: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        // SAFETY: valid objects, GIL held.
        unsafe {
            match set_raw(source, obj.py(), obj.as_ptr(), attribute, value.as_ptr()) {
                0 => Ok(()),
                _ => Err(PyErr::fetch(obj.py())),
            }
        }
    }

    /// The accessors of a model validator or serializer, giving the direct accesses to the (exact) instances of
    /// its class only. See the module documentation.
    pub struct InstanceAttributes {
        /// The class of the owner (a borrowed pointer: the owner holds a strong reference to it for at least as
        /// long as it holds this).
        class: *mut ffi::PyTypeObject,
        entry: Entry,
    }

    // SAFETY: `class` is only compared to other pointers; see `Entry` for the rest.
    unsafe impl Send for InstanceAttributes {}
    unsafe impl Sync for InstanceAttributes {}

    impl AccessSource for InstanceAttributes {
        #[inline]
        unsafe fn access(&self, py: Python<'_>, tp: *mut ffi::PyTypeObject) -> (Access, Descriptors) {
            if tp == self.class {
                unsafe { self.entry.access(py, tp) }
            } else {
                GENERIC
            }
        }
    }

    impl InstanceAttributes {
        pub fn new(class: &Py<PyType>) -> Self {
            Self {
                class: class.as_ptr().cast(),
                entry: Entry::new(),
            }
        }

        /// `getattr(obj, name)`.
        pub fn get<'py>(&self, obj: &Bound<'py, PyAny>, attribute: InstanceAttribute) -> PyResult<Bound<'py, PyAny>> {
            get(self, obj, attribute)
        }

        /// `getattr(obj, name, None)` for `hasattr()`-like purposes: `None` if an `AttributeError` is raised.
        pub fn get_if_set<'py>(
            &self,
            obj: &Bound<'py, PyAny>,
            attribute: InstanceAttribute,
        ) -> PyResult<Option<Bound<'py, PyAny>>> {
            match self.get(obj, attribute) {
                Ok(value) => Ok(Some(value)),
                Err(err) if err.is_instance_of::<pyo3::exceptions::PyAttributeError>(obj.py()) => Ok(None),
                Err(err) => Err(err),
            }
        }

        /// `object.__setattr__(obj, name, value)` (`PyObject_GenericSetAttr()`).
        pub fn set(
            &self,
            obj: &Bound<'_, PyAny>,
            attribute: InstanceAttribute,
            value: &Bound<'_, PyAny>,
        ) -> PyResult<()> {
            set(self, obj, attribute, value)
        }
    }

    /// Accessors for the instances of any class, remembering `N` classes (in entries indexed by class address:
    /// classes sharing an entry evict each other). See the module documentation.
    pub struct TypeCache<const N: usize> {
        entries: [Entry; N],
    }

    impl<const N: usize> AccessSource for TypeCache<N> {
        #[inline]
        unsafe fn access(&self, py: Python<'_>, tp: *mut ffi::PyTypeObject) -> (Access, Descriptors) {
            // (type objects are at least 16-bytes aligned and hundreds of bytes long)
            unsafe { self.entries[(tp as usize >> 5) % N].access(py, tp) }
        }
    }

    impl<const N: usize> Default for TypeCache<N> {
        fn default() -> Self {
            Self::new()
        }
    }

    impl<const N: usize> TypeCache<N> {
        pub const fn new() -> Self {
            Self {
                entries: [Entry::EMPTY; N],
            }
        }

        /// Whether reading an attribute of an instance of (exactly) `tp` through its attribute access slot currently
        /// amounts to `object.__getattribute__()` (followed, for a missing attribute only, by the `__getattr__()`
        /// hook if any): the slot is `object`'s or CPython's generic hook slot with `object.__getattribute__` in the
        /// MRO (and the per-instance attributes resolve to their descriptors).
        ///
        /// # Safety
        ///
        /// `tp` must be a valid type object pointer, and the GIL held.
        #[inline]
        pub unsafe fn object_getattribute_reads(&self, py: Python<'_>, tp: *mut ffi::PyTypeObject) -> bool {
            unsafe { self.access(py, tp).0 == Access::Direct }
        }

        /// `getattr(obj, name)` for a name expected to be a plain class attribute (a new reference, or null with an
        /// exception set). On Python 3.13+, when the class has the standard attribute access (see
        /// `object_getattribute_reads()`) and `name` resolves in the MRO to an object without `__get__()`, this is
        /// what `object.__getattribute__()` returns then: the entry of that name in the instance `__dict__` if there
        /// is one (looked up without creating instance dictionaries, swallowing an `AttributeError` from the lookup
        /// like the generic implementation), else that object. Anything else takes the generic path.
        ///
        /// # Safety
        ///
        /// `obj` must be a valid object pointer, `name` an exact (better interned) string, and the GIL held.
        #[inline]
        pub unsafe fn get_class_attribute(
            &self,
            py: Python<'_>,
            obj: *mut ffi::PyObject,
            name: *mut ffi::PyObject,
        ) -> *mut ffi::PyObject {
            unsafe {
                #[cfg(Py_3_13)]
                if let Some(found) = self.lookup_class_attribute(py, obj, name) {
                    return found;
                }
                ffi::PyObject_GetAttr(obj, name)
            }
        }

        /// `getattr(obj, name, None)` for a name expected to be a plain class attribute: `Ok(null)` if the attribute
        /// is missing (`AttributeError`), else as `get_class_attribute()`.
        ///
        /// # Safety
        ///
        /// As for `get_class_attribute()`.
        #[inline]
        pub unsafe fn get_optional_class_attribute(
            &self,
            py: Python<'_>,
            obj: *mut ffi::PyObject,
            name: *mut ffi::PyObject,
        ) -> Result<*mut ffi::PyObject, ()> {
            unsafe {
                #[cfg(Py_3_13)]
                if let Some(found) = self.lookup_class_attribute(py, obj, name) {
                    return if found.is_null() { Err(()) } else { Ok(found) };
                }
                let mut result = std::ptr::null_mut();
                match ffi::compat::PyObject_GetOptionalAttr(obj, name, &raw mut result) {
                    -1 => Err(()),
                    _ => Ok(result),
                }
            }
        }

        /// The direct part of `get_class_attribute()`: `None` if it doesn't apply (nothing done), else the result
        /// (a new reference; null with an exception set for an error, never an `AttributeError` for `name`).
        #[cfg(Py_3_13)]
        #[inline]
        unsafe fn lookup_class_attribute(
            &self,
            py: Python<'_>,
            obj: *mut ffi::PyObject,
            name: *mut ffi::PyObject,
        ) -> Option<*mut ffi::PyObject> {
            unsafe {
                let tp = ffi::Py_TYPE(obj);
                if ffi::PyType_GetFlags(tp) & TPFLAGS_INLINE_VALUES != 0 || !self.object_getattribute_reads(py, tp) {
                    return None;
                }
                let class_attribute = type_lookup(tp, name);
                if class_attribute.is_null() || (*ffi::Py_TYPE(class_attribute)).tp_descr_get.is_some() {
                    return None;
                }
                // (a strong reference: looking the name up in the instance dictionary can run code)
                ffi::Py_INCREF(class_attribute);
                let dict_pointer = _PyObject_GetDictPtr(obj);
                let dict = if dict_pointer.is_null() {
                    std::ptr::null_mut()
                } else {
                    *dict_pointer
                };
                if !dict.is_null() {
                    ffi::Py_INCREF(dict);
                    let mut item: *mut ffi::PyObject = std::ptr::null_mut();
                    let found = ffi::compat::PyDict_GetItemRef(dict, name, &raw mut item);
                    ffi::Py_DECREF(dict);
                    if found == 1 {
                        ffi::Py_DECREF(class_attribute);
                        return Some(item);
                    }
                    // (an error here -- keys comparing badly -- other than an `AttributeError`, which the generic
                    // implementation swallows at this point, propagates)
                    if found == -1 {
                        if ffi::PyErr_ExceptionMatches(ffi::PyExc_AttributeError) == 0 {
                            ffi::Py_DECREF(class_attribute);
                            return Some(std::ptr::null_mut());
                        }
                        ffi::PyErr_Clear();
                    }
                }
                Some(class_attribute)
            }
        }
    }
}

#[cfg(not(all(Py_3_11, not(any(PyPy, GraalPy, Py_LIMITED_API, Py_GIL_DISABLED)))))]
mod implementation {
    use pyo3::exceptions::PyAttributeError;

    use super::{Bound, InstanceAttribute, Py, PyAny, PyAnyMethods, PyResult, PyType, generic_setattr};

    /// See the module documentation (this is the generic implementation).
    pub struct InstanceAttributes;

    impl InstanceAttributes {
        pub fn new(_class: &Py<PyType>) -> Self {
            Self
        }

        /// `getattr(obj, name)`.
        pub fn get<'py>(&self, obj: &Bound<'py, PyAny>, attribute: InstanceAttribute) -> PyResult<Bound<'py, PyAny>> {
            obj.getattr(attribute.name(obj.py()))
        }

        /// `getattr(obj, name, None)` for `hasattr()`-like purposes: `None` if an `AttributeError` is raised.
        pub fn get_if_set<'py>(
            &self,
            obj: &Bound<'py, PyAny>,
            attribute: InstanceAttribute,
        ) -> PyResult<Option<Bound<'py, PyAny>>> {
            match self.get(obj, attribute) {
                Ok(value) => Ok(Some(value)),
                Err(err) if err.is_instance_of::<PyAttributeError>(obj.py()) => Ok(None),
                Err(err) => Err(err),
            }
        }

        /// `object.__setattr__(obj, name, value)` (`PyObject_GenericSetAttr()`).
        pub fn set(
            &self,
            obj: &Bound<'_, PyAny>,
            attribute: InstanceAttribute,
            value: &Bound<'_, PyAny>,
        ) -> PyResult<()> {
            generic_setattr(obj, attribute.name(obj.py()), value)
        }
    }
}
