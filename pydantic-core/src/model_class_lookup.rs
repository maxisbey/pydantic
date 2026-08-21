//! Attribute access on Pydantic model classes, in C API terms:
//!
//! - `_install_model_metaclass_getattro(ModelMetaclass)`, setting -- on that exact (heap) type object -- the
//!   attribute access slot to a C function equivalent to what CPython's generic slot does for a metaclass
//!   defining `__getattr__()` in Python (`type.__getattribute__()`, then for missing attributes the fallback on
//!   the model private attributes that `ModelMetaclass.__getattr__()` implements), see
//!   `model_metaclass_getattro()` and `install_model_metaclass_getattro()`.
//! - `_model_class_getattr(cls, name, default)` / `_model_class_hasattr(cls, name)`, the equivalents of the
//!   `getattr()`/`hasattr()` builtins for such classes used by `pydantic._internal._fields`, which don't involve
//!   any exception for missing attributes (thousands of such lookups, mostly misses, happen during models creation
//!   and schema generation). These are raw `METH_FASTCALL` functions.
//!
//! For these functions, whether the name is present at all (in the MRO of the class or of its metaclass, which is
//! what `type.__getattribute__()` looks at) is first checked without raising anything; if present,
//! `type.__getattribute__()` is used to get the value (so that descriptors, metaclass attributes, etc. are handled
//! exactly as usual); if not, or if that raised an `AttributeError`, the private attributes fallback is applied.
//!
//! Pure Python versions of these are used as a fallback on other Python implementations.
use std::ffi::c_void;
use std::sync::atomic::{AtomicPtr, Ordering};

use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::PyModule;

unsafe extern "C" {
    // Declared in `Include/cpython/object.h` (not exposed by `pyo3-ffi`): looks up a name in the MRO of a type
    // (through the type attribute cache), without invoking descriptors and without setting an exception.
    // Returns a borrowed reference, or null if the name isn't present.
    fn _PyType_Lookup(tp: *mut ffi::PyTypeObject, name: *mut ffi::PyObject) -> *mut ffi::PyObject;
    // Declared in `Include/cpython/object.h` (3.12+; not exposed by `pyo3-ffi`): assigns a version tag to the type if
    // it has none, without looking anything up nor running anything; 1 if it then has a valid one.
    #[cfg(Py_3_12)]
    fn PyUnstable_Type_AssignVersionTag(tp: *mut ffi::PyTypeObject) -> std::ffi::c_int;
}

/// The interned `'__private_attributes__'` string (set when the objects are created, lives forever).
static PRIVATE_ATTRIBUTES_STR: AtomicPtr<ffi::PyObject> = AtomicPtr::new(std::ptr::null_mut());

/// The interned `'__dict__'` string (set when the objects are created, lives forever).
static DICT_STR: AtomicPtr<ffi::PyObject> = AtomicPtr::new(std::ptr::null_mut());

/// The `__dict__` descriptor of `type` (i.e. `type.__dict__['__dict__']`, a borrowed reference living forever).
static TYPE_DICT_DESCRIPTOR: AtomicPtr<ffi::PyObject> = AtomicPtr::new(std::ptr::null_mut());

/// The class' own `__dict__` (borrowed), or null.
#[inline]
unsafe fn type_own_dict(cls: *mut ffi::PyTypeObject) -> *mut ffi::PyObject {
    unsafe {
        let dict = (*cls).tp_dict;
        #[cfg(Py_3_12)]
        if dict.is_null() {
            // Static builtin types (never the case for the classes these functions are meant for):
            let dict = ffi::PyType_GetDict(cls);
            if !dict.is_null() {
                // The type holds a reference to it.
                ffi::Py_DECREF(dict);
            }
            return dict;
        }
        dict
    }
}

/// The private attributes fallback: `cls.__dict__.get('__private_attributes__')`, and if truthy and containing
/// `name`, its `name` item (new reference); `Ok(null)` if there is no such private attribute (no exception set),
/// `Err(())` if an exception is set.
///
/// Python equivalent (the `__getattr__()` method of `ModelMetaclass`, minus the final `raise`):
///
/// ```python
/// def __getattr__(self, item: str) -> Any:
///     """This is necessary to keep attribute access working for class attribute access."""
///     private_attributes = self.__dict__.get('__private_attributes__')
///     if private_attributes and item in private_attributes:
///         return private_attributes[item]
///     raise AttributeError(item)
/// ```
unsafe fn private_attribute(cls: *mut ffi::PyTypeObject, name: *mut ffi::PyObject) -> Result<*mut ffi::PyObject, ()> {
    unsafe {
        let dict = type_own_dict(cls);
        if dict.is_null() {
            return Ok(std::ptr::null_mut());
        }
        // (a strong reference, as arbitrary code can run below)
        let mut private_attributes: *mut ffi::PyObject = std::ptr::null_mut();
        match ffi::compat::PyDict_GetItemRef(
            dict,
            PRIVATE_ATTRIBUTES_STR.load(Ordering::Relaxed),
            &raw mut private_attributes,
        ) {
            -1 => return Err(()),
            0 => return Ok(std::ptr::null_mut()),
            _ => {}
        }
        let result = match ffi::PyObject_IsTrue(private_attributes) {
            -1 => Err(()),
            0 => Ok(std::ptr::null_mut()),
            _ => match ffi::PySequence_Contains(private_attributes, name) {
                -1 => Err(()),
                0 => Ok(std::ptr::null_mut()),
                _ => {
                    let item = ffi::PyObject_GetItem(private_attributes, name);
                    if item.is_null() { Err(()) } else { Ok(item) }
                }
            },
        };
        ffi::Py_DECREF(private_attributes);
        result
    }
}

/// `type.__getattribute__(cls, name)` with the private attributes fallback: returns a new reference to the
/// attribute value, `Ok(null)` if it is missing (no exception set), or `Err(())` if an exception (other than
/// the handled `AttributeError`) is set. `cls` must be a type object.
unsafe fn lookup(cls: *mut ffi::PyObject, name: *mut ffi::PyObject) -> Result<*mut ffi::PyObject, ()> {
    unsafe {
        // SAFETY: `PyType_Type` is a valid static type object, whose `tp_getattro` slot (`type.__getattribute__`)
        // is always set.
        let type_getattro = (*std::ptr::addr_of!(ffi::PyType_Type)).tp_getattro.unwrap();
        if ffi::PyUnicode_Check(name) == 0 {
            // Let `type.__getattribute__()` raise the appropriate `TypeError`:
            let res = type_getattro(cls, name);
            return if res.is_null() { Err(()) } else { Ok(res) };
        }

        let cls_type = cls.cast::<ffi::PyTypeObject>();
        // `type.__getattribute__(cls, name)` raises an `AttributeError` (of its own) if and only if the name is
        // found neither in the MRO of the metaclass nor in the MRO of the class; knowing this in advance avoids
        // the cost of an exception (and of formatting its message) for nothing:
        let present = !_PyType_Lookup(ffi::Py_TYPE(cls), name).is_null() || !_PyType_Lookup(cls_type, name).is_null();
        if present {
            let res = type_getattro(cls, name);
            if !res.is_null() {
                return Ok(res);
            }
            // (this can still be an `AttributeError`, e.g. raised by a descriptor)
            if ffi::PyErr_ExceptionMatches(ffi::PyExc_AttributeError) == 0 {
                return Err(());
            }
            ffi::PyErr_Clear();
        }
        private_attribute(cls_type, name)
    }
}

/// The `tp_getattro` slot installed on `ModelMetaclass` by `install_model_metaclass_getattro()`, i.e. attribute
/// access on model classes: equivalent to `type.__getattribute__()` followed -- for missing attributes -- by the
/// `__getattr__()` shown above.
///
/// Defining `__getattr__()` in Python on a metaclass makes CPython route *every* attribute access on its classes
/// through a generic slot function (`slot_tp_getattr_hook`), calling `type.__getattribute__()` through a temporary
/// method wrapper object and -- for missing attributes -- formatting and raising an `AttributeError`, clearing it,
/// calling `__getattr__()` (a Python frame) and raising again: about 5 and 10 times the cost of the same operations
/// on a plain class. With this slot, present attributes only pay for `type.__getattribute__()`, and missing ones
/// don't involve any Python frame. The `AttributeError` of a miss is the same (`AttributeError(name)`, given the
/// `name`/`obj` context by the interpreter as for one raised by `__getattr__()`).
unsafe extern "C" fn model_metaclass_getattro(cls: *mut ffi::PyObject, name: *mut ffi::PyObject) -> *mut ffi::PyObject {
    unsafe {
        // SAFETY: `PyType_Type` is a valid static type object, whose `tp_getattro` slot (`type.__getattribute__`)
        // is always set.
        let type_getattro = (*std::ptr::addr_of!(ffi::PyType_Type)).tp_getattro.unwrap();
        // Unlike in `lookup()`, no check for the presence of the name first: through this slot (plain attribute
        // accesses on model classes), present attributes are by far the most common.
        let res = type_getattro(cls, name);
        if !res.is_null() || ffi::PyErr_ExceptionMatches(ffi::PyExc_AttributeError) == 0 {
            return res;
        }
        ffi::PyErr_Clear();
        match private_attribute(cls.cast::<ffi::PyTypeObject>(), name) {
            Err(()) => std::ptr::null_mut(),
            Ok(res) if !res.is_null() => res,
            Ok(_) => {
                // `raise AttributeError(item)`:
                ffi::PyErr_SetObject(ffi::PyExc_AttributeError, name);
                std::ptr::null_mut()
            }
        }
    }
}

/// The type check of the `cls` argument of the functions (with the error `type.__getattribute__(cls, name)` raises).
#[inline]
unsafe fn check_type_argument(cls: *mut ffi::PyObject) -> bool {
    unsafe {
        if ffi::PyType_Check(cls) == 0 {
            ffi::PyErr_Format(
                ffi::PyExc_TypeError,
                c"descriptor '__getattribute__' requires a 'type' object but received a '%.100s'".as_ptr(),
                (*ffi::Py_TYPE(cls)).tp_name,
            );
            return false;
        }
        true
    }
}

/// `_model_class_getattr(cls, name, default, /)`
unsafe extern "C" fn model_class_getattr_fastcall(
    _self: *mut ffi::PyObject,
    args: *mut *mut ffi::PyObject,
    nargs: ffi::Py_ssize_t,
) -> *mut ffi::PyObject {
    unsafe {
        if nargs != 3 {
            ffi::PyErr_SetString(
                ffi::PyExc_TypeError,
                c"_model_class_getattr() takes exactly 3 positional arguments".as_ptr(),
            );
            return std::ptr::null_mut();
        }
        if !check_type_argument(*args) {
            return std::ptr::null_mut();
        }
        match lookup(*args, *args.add(1)) {
            Err(()) => std::ptr::null_mut(),
            Ok(res) if res.is_null() => {
                let default = *args.add(2);
                ffi::Py_INCREF(default);
                default
            }
            Ok(res) => res,
        }
    }
}

/// `_model_class_hasattr(cls, name, /)`
unsafe extern "C" fn model_class_hasattr_fastcall(
    _self: *mut ffi::PyObject,
    args: *mut *mut ffi::PyObject,
    nargs: ffi::Py_ssize_t,
) -> *mut ffi::PyObject {
    unsafe {
        if nargs != 2 {
            ffi::PyErr_SetString(
                ffi::PyExc_TypeError,
                c"_model_class_hasattr() takes exactly 2 positional arguments".as_ptr(),
            );
            return std::ptr::null_mut();
        }
        if !check_type_argument(*args) {
            return std::ptr::null_mut();
        }
        match lookup(*args, *args.add(1)) {
            Err(()) => std::ptr::null_mut(),
            Ok(res) => {
                let found = !res.is_null();
                if found {
                    ffi::Py_DECREF(res);
                }
                let result = if found { ffi::Py_True() } else { ffi::Py_False() };
                ffi::Py_INCREF(result);
                result
            }
        }
    }
}

/// Whether `cls.__dict__` (and `vars(cls)`) is known to be the read-only proxy of the class' own namespace, as
/// for any class whose metaclass doesn't customize attribute accesses nor `__dict__`: the attribute is then the
/// `__dict__` data descriptor of `type` found through the standard `type.__getattribute__()` -- either as the slot
/// itself, or through `model_metaclass_getattro()`, or through CPython's generic slot for a metaclass having a
/// Python `__getattr__()` in its MRO (as long as `__getattribute__` is `type`'s: a data descriptor of the metaclass
/// is then found before `__getattr__()` could be involved).
#[inline]
pub(crate) unsafe fn has_standard_type_dict(cls: *mut ffi::PyObject) -> bool {
    unsafe {
        let metatype = ffi::Py_TYPE(cls);
        has_standard_getattro(metatype)
            && _PyType_Lookup(metatype, DICT_STR.load(Ordering::Relaxed))
                == TYPE_DICT_DESCRIPTOR.load(Ordering::Relaxed)
    }
}

/// Whether attribute accesses on the classes of the metaclass `metatype` (present attributes at least) amount to
/// the standard `type.__getattribute__()`: the slot is that function itself, or `model_metaclass_getattro()`, or
/// CPython's generic slot for a metaclass having a Python `__getattr__()` in its MRO with `__getattribute__` being
/// `type`'s (`__getattr__()` is then only involved for missing attributes).
#[inline]
unsafe fn has_standard_getattro(metatype: *mut ffi::PyTypeObject) -> bool {
    unsafe {
        let getattro = getattro_pointer(metatype);
        if getattro != TYPE_GETATTRO.load(Ordering::Relaxed) && getattro != model_metaclass_getattro as *mut c_void {
            let generic_hook = GENERIC_GETATTR_HOOK.load(Ordering::Relaxed);
            if generic_hook.is_null()
                || getattro != generic_hook
                || _PyType_Lookup(metatype, GETATTRIBUTE_STR.load(Ordering::Relaxed))
                    != TYPE_GETATTRIBUTE_DESCRIPTOR.load(Ordering::Relaxed)
            {
                return false;
            }
        }
        true
    }
}

/// What `cls.<name>` -- `type.__getattribute__(cls, name)`, see `has_standard_getattro()` -- evaluates to, when
/// that is a plain (non-descriptor) object of the class' MRO and can be told from MRO lookups alone, i.e. without
/// running anything: a borrowed reference (owned by the namespace of a class of the MRO), or null when this
/// doesn't apply (nothing is raised).
///
/// This follows `type.__getattribute__()`: a *data* descriptor of that name in the metaclass' MRO would take
/// precedence; otherwise the object found in the class' MRO is the result if its type has no `__get__()`.
///
/// # Safety
///
/// `cls` must be a valid type object pointer, `name` an exact (interned) string, and the GIL held.
#[inline]
pub(crate) unsafe fn peek_plain_class_attribute(
    cls: *mut ffi::PyObject,
    name: *mut ffi::PyObject,
) -> *mut ffi::PyObject {
    unsafe {
        let metatype = ffi::Py_TYPE(cls);
        if !has_standard_getattro(metatype) {
            return std::ptr::null_mut();
        }
        let meta_attribute = _PyType_Lookup(metatype, name);
        if !meta_attribute.is_null() {
            let meta_attribute_type = ffi::Py_TYPE(meta_attribute);
            if (*meta_attribute_type).tp_descr_get.is_some() && (*meta_attribute_type).tp_descr_set.is_some() {
                return std::ptr::null_mut();
            }
        }
        let attribute = _PyType_Lookup(cls.cast::<ffi::PyTypeObject>(), name);
        if attribute.is_null() || (*ffi::Py_TYPE(attribute)).tp_descr_get.is_some() {
            return std::ptr::null_mut();
        }
        attribute
    }
}

/// `_PyType_Lookup()`: the object `name` (an exact string) is bound to in the namespace of the first class of the
/// MRO of `tp` having it (a borrowed reference), or null; no descriptor is invoked and no exception is set. Assigns
/// a version tag to the type on the way if it has none (and one is available).
#[inline]
pub(crate) unsafe fn type_lookup(tp: *mut ffi::PyTypeObject, name: *mut ffi::PyObject) -> *mut ffi::PyObject {
    unsafe { _PyType_Lookup(tp, name) }
}

/// The current version tag of a type: 0 if none is assigned (CPython assigns them lazily, on MRO lookups, and
/// resets them on modifications; from Python 3.11 on, a given value is never assigned twice in a process).
#[inline]
pub(crate) unsafe fn version_tag(tp: *mut ffi::PyTypeObject) -> u32 {
    unsafe {
        #[cfg(not(Py_3_12))]
        if (*tp).tp_flags & ffi::Py_TPFLAGS_VALID_VERSION_TAG == 0 {
            return 0;
        }
        (*tp).tp_version_tag
    }
}

/// A version tag of a type taken *before* a series of MRO lookups on it (one being assigned first if it has none),
/// compared with the type's tag *after* them: the bracket under which what the lookups found is one consistent view
/// of the class, current when the bracket closes, and the tag to remember it under if it is to be.
///
/// Those lookups are dictionary lookups in the namespaces along the MRO, which can in theory -- a key there that
/// isn't an exact string, colliding with the name -- run arbitrary code, such as code modifying the class: what an
/// earlier lookup found may be stale, or freed, by the time a later one returns. Any such modification (of the class,
/// a base, its `__bases__`...) resets the version tag of the class before anything else can run, and a given tag
/// value is never assigned twice, so the tag going in still being the type's tag coming out vouches for everything
/// found in between -- borrowed pointers included: they are owned by namespaces that didn't change.
///
/// (Reading the tag only after a first lookup wouldn't do: up to Python 3.12, a lookup running into a modification
/// assigns the fresh tag itself on its way out -- and enters its own, possibly pre-modification, result into the
/// type attribute cache under it, which `close()` deals with.)
pub(crate) struct TypeVersion {
    tp: *mut ffi::PyTypeObject,
    tag: u32,
}

impl TypeVersion {
    /// Open the bracket for lookups on `tp`: `None` if no version tag can be assigned to it (a class modified more
    /// times than CPython is willing to version), in which case nothing found could be vouched for or remembered --
    /// the caller has to leave it all to the interpreter's generic paths, which look things up for themselves.
    ///
    /// # Safety
    ///
    /// `tp` must be a valid type object pointer, kept valid until `close()`, and the GIL held throughout.
    #[inline]
    pub unsafe fn open(tp: *mut ffi::PyTypeObject) -> Option<Self> {
        unsafe {
            let tag = match version_tag(tp) {
                0 => assign_version_tag(tp),
                tag => tag,
            };
            (tag != 0).then_some(Self { tp, tag })
        }
    }

    /// Close the bracket: the (non-zero) tag everything looked up on the type since `open()` is one consistent,
    /// current view under, or `None` if the tag moved -- code ran in the middle of the lookups and modified the class:
    /// what they found is not to be used (let alone remembered), the generic paths are to be taken instead.
    ///
    /// # Safety
    ///
    /// As for `open()`.
    #[inline]
    pub unsafe fn close(self) -> Option<u32> {
        unsafe {
            if version_tag(self.tp) == self.tag {
                Some(self.tag)
            } else {
                self.moved();
                None
            }
        }
    }

    /// The tag moved within the bracket. Up to Python 3.12, the interpreter's lookup that ran into the modification
    /// assigned the fresh tag on its way out and cached its own result -- found in namespaces as they were *before* the
    /// modification, possibly -- under it (3.13 assigns tags before looking, so that such an entry is born stale): left
    /// there, the generic paths about to be taken and any later bracket would be served that until the entry happens to
    /// be evicted. Invalidating the class' entries (`PyType_Modified()`, which the modification itself did a moment
    /// too early) makes the next lookups look at the namespaces again.
    #[cold]
    unsafe fn moved(self) {
        #[cfg(not(Py_3_13))]
        unsafe {
            ffi::PyType_Modified(self.tp);
        }
    }
}

/// Have CPython assign a version tag to `tp` (which has none): the tag, or 0 if none can be assigned any more.
#[cold]
unsafe fn assign_version_tag(tp: *mut ffi::PyTypeObject) -> u32 {
    unsafe {
        #[cfg(Py_3_12)]
        PyUnstable_Type_AssignVersionTag(tp);
        // (no such API before 3.12: any lookup of a cacheable name assigns one on its way out -- whatever that lookup
        // runs into happens before the bracket opens, like anything else that ran before)
        #[cfg(not(Py_3_12))]
        _PyType_Lookup(tp, DICT_STR.load(Ordering::Relaxed));
        version_tag(tp)
    }
}

/// `type_lookup()` of each of `names` in the MRO of `tp`, as one consistent view of the class (see `TypeVersion`,
/// the bracket they are made in): the objects found -- borrowed pointers, valid for as long as the tag is the type's
/// -- together with the (non-zero) version tag of `tp` they were all found under, and are to be remembered under if
/// they are to be; or `None` if the class was modified from within the lookups or can't be given a version tag any
/// more: nothing found is to be used then, the caller has to take the interpreter's generic path (which looks
/// things up for itself).
#[inline]
pub(crate) unsafe fn consistent_lookups<const N: usize>(
    tp: *mut ffi::PyTypeObject,
    names: [*mut ffi::PyObject; N],
) -> Option<([*mut ffi::PyObject; N], u32)> {
    unsafe {
        let version = TypeVersion::open(tp)?;
        let found = names.map(|name| _PyType_Lookup(tp, name));
        version.close().map(|tag| (found, tag))
    }
}

/// The methods of a (mutable) type object whose Rust implementation native lanes call directly -- which is only
/// calling those methods as long as the attributes of the type are the objects the module defines: a class-level
/// replacement (`SchemaValidator.validate_python = wrapper`, `mock.patch.object(SchemaValidator, ...)`) is legal
/// and is to be called then, as the Python code the lanes stand in for would. `record()` remembers the descriptors
/// as defined, at module initialization, with the version tag of the type they were found under; `genuine()`
/// vouches for them per call by comparing the type's current tag with that (one load and compare) and, when it
/// changed -- any modification of the type resets it --, by looking the names up again: still all the recorded
/// objects -> remember the new tag, else `false` (until they are restored, e.g. by `mock.patch` on exit).
///
/// The lanes going by all the recorded methods of a type together (patching one closes them for the others too)
/// keeps this a single flag test.
pub(crate) struct GenuineMethods<const N: usize> {
    tp: AtomicPtr<ffi::PyTypeObject>,
    version: std::sync::atomic::AtomicU32,
    names: [AtomicPtr<ffi::PyObject>; N],
    descriptors: [AtomicPtr<ffi::PyObject>; N],
}

impl<const N: usize> GenuineMethods<N> {
    pub const fn new() -> Self {
        Self {
            tp: AtomicPtr::new(std::ptr::null_mut()),
            version: std::sync::atomic::AtomicU32::new(0),
            names: [const { AtomicPtr::new(std::ptr::null_mut()) }; N],
            descriptors: [const { AtomicPtr::new(std::ptr::null_mut()) }; N],
        }
    }

    /// Record the methods `names` of `tp` as they are now (to be called at module initialization, once they are in
    /// place and before user code can run). Strong references to the interned names and the descriptors are kept
    /// forever; a second call replaces the first.
    ///
    /// # Safety
    ///
    /// `tp` must be a valid type object living as long as the module, and the GIL held.
    pub unsafe fn record(
        &self,
        py: Python<'_>,
        tp: *mut ffi::PyTypeObject,
        names: [&std::ffi::CStr; N],
    ) -> PyResult<()> {
        unsafe {
            let mut name_objects = [std::ptr::null_mut(); N];
            for (i, name) in names.iter().enumerate() {
                let s = ffi::PyUnicode_InternFromString(name.as_ptr());
                if s.is_null() {
                    return Err(PyErr::fetch(py));
                }
                name_objects[i] = s;
            }
            let Some((descriptors, version)) = consistent_lookups(tp, name_objects) else {
                return Err(pyo3::exceptions::PyRuntimeError::new_err(
                    "the methods of a schema type can't be looked up",
                ));
            };
            for (descriptor, name) in descriptors.iter().zip(names) {
                if descriptor.is_null() {
                    return Err(pyo3::exceptions::PyRuntimeError::new_err(format!(
                        "method {name:?} is missing"
                    )));
                }
            }
            self.tp.store(tp, Ordering::Relaxed);
            for i in 0..N {
                ffi::Py_INCREF(descriptors[i]);
                let previous = self.descriptors[i].swap(descriptors[i], Ordering::Relaxed);
                ffi::Py_XDECREF(previous);
                let previous = self.names[i].swap(name_objects[i], Ordering::Relaxed);
                ffi::Py_XDECREF(previous);
            }
            self.version.store(version, Ordering::Relaxed);
        }
        Ok(())
    }

    /// Whether anything was recorded.
    #[inline]
    pub fn recorded(&self) -> bool {
        !self.tp.load(Ordering::Relaxed).is_null()
    }

    /// Whether the recorded methods are (still) the attributes of the type: see the type documentation. `false` if
    /// nothing was recorded.
    ///
    /// # Safety
    ///
    /// The GIL must be held.
    #[inline]
    pub unsafe fn genuine(&self) -> bool {
        unsafe {
            let tp = self.tp.load(Ordering::Relaxed);
            if tp.is_null() {
                return false;
            }
            let version = (*tp).tp_version_tag;
            (version != 0 && version == self.version.load(Ordering::Relaxed)) || self.still_genuine(tp)
        }
    }

    #[cold]
    unsafe fn still_genuine(&self, tp: *mut ffi::PyTypeObject) -> bool {
        unsafe {
            let names: [*mut ffi::PyObject; N] = std::array::from_fn(|i| self.names[i].load(Ordering::Relaxed));
            match consistent_lookups(tp, names) {
                Some((found, version)) if (0..N).all(|i| found[i] == self.descriptors[i].load(Ordering::Relaxed)) => {
                    self.version.store(version, Ordering::Relaxed);
                    true
                }
                _ => false,
            }
        }
    }
}

/// `SchemaValidator.validate_python` / `.validate_json` and `SchemaSerializer.to_python` / `.to_json` as the module
/// defines them (see `GenuineMethods`; recorded by `record_genuine_schema_methods()`).
pub(crate) static SCHEMA_VALIDATOR_METHODS: GenuineMethods<2> = GenuineMethods::new();
pub(crate) static SCHEMA_SERIALIZER_METHODS: GenuineMethods<2> = GenuineMethods::new();

/// Record the schema methods the native lanes call directly, as the module defines them. To be called at module
/// initialization, once the methods of `SchemaValidator` / `SchemaSerializer` (fast entries included) are in place.
pub fn record_genuine_schema_methods(py: Python<'_>) -> PyResult<()> {
    use pyo3::type_object::PyTypeInfo;
    // SAFETY: valid type objects living as long as the module, GIL held
    unsafe {
        SCHEMA_VALIDATOR_METHODS.record(
            py,
            crate::SchemaValidator::type_object_raw(py),
            [c"validate_python", c"validate_json"],
        )?;
        SCHEMA_SERIALIZER_METHODS.record(
            py,
            crate::SchemaSerializer::type_object_raw(py),
            [c"to_python", c"to_json"],
        )?;
    }
    Ok(())
}

/// CPython's generic attribute access slot function for types with a Python `__getattr__()` (see
/// `GENERIC_GETATTR_HOOK`), or null if it isn't known (yet).
#[inline]
pub(crate) fn generic_getattr_hook() -> *mut c_void {
    GENERIC_GETATTR_HOOK.load(Ordering::Relaxed)
}

/// The `__getattribute__` descriptor of `object` (i.e. `object.__dict__['__getattribute__']`, the slot wrapper of
/// `PyObject_GenericGetAttr()`; a borrowed reference living forever, set when the module objects are created).
#[inline]
pub(crate) fn object_getattribute_descriptor() -> *mut ffi::PyObject {
    OBJECT_GETATTRIBUTE_DESCRIPTOR.load(Ordering::Relaxed)
}

static OBJECT_GETATTRIBUTE_DESCRIPTOR: AtomicPtr<ffi::PyObject> = AtomicPtr::new(std::ptr::null_mut());

/// The `tp_getattro` slot of a type, as an untyped pointer (null if unset).
#[inline]
unsafe fn getattro_pointer(tp: *mut ffi::PyTypeObject) -> *mut c_void {
    unsafe {
        match (*tp).tp_getattro {
            Some(f) => f as *mut c_void,
            None => std::ptr::null_mut(),
        }
    }
}

/// The attribute access slot function of `type` (`type.__getattribute__`, as set on the type object).
static TYPE_GETATTRO: AtomicPtr<c_void> = AtomicPtr::new(std::ptr::null_mut());

/// CPython's generic attribute access slot function for types having a Python `__getattr__()` in their MRO
/// (`slot_tp_getattr_hook`, not exposed by the C API): recorded by `install_model_metaclass_getattro()` from the
/// metaclass it is applied to, null until then.
static GENERIC_GETATTR_HOOK: AtomicPtr<c_void> = AtomicPtr::new(std::ptr::null_mut());

/// The interned `'__getattr__'`/`'__getattribute__'` strings (set when the objects are created, live forever).
static GETATTR_STR: AtomicPtr<ffi::PyObject> = AtomicPtr::new(std::ptr::null_mut());
static GETATTRIBUTE_STR: AtomicPtr<ffi::PyObject> = AtomicPtr::new(std::ptr::null_mut());

/// The `__getattribute__` descriptor of `type` (i.e. `type.__dict__['__getattribute__']`, the slot wrapper of
/// `type.__getattribute__`; a borrowed reference living forever).
static TYPE_GETATTRIBUTE_DESCRIPTOR: AtomicPtr<ffi::PyObject> = AtomicPtr::new(std::ptr::null_mut());

/// `_install_model_metaclass_getattro(metaclass, /)`: make `model_metaclass_getattro()` the attribute access
/// slot (`tp_getattro`) of *that exact type object*, Pydantic's `ModelMetaclass`.
///
/// `ModelMetaclass` defines `__getattr__()` in Python (the private attributes fallback), for which CPython computes
/// -- at class creation, from the names found in the MRO namespaces -- its generic `slot_tp_getattr_hook` slot;
/// this replaces the slot function pointer only, leaving the namespaces untouched, which in CPython terms means:
///
/// - Attribute accesses on classes whose metaclass is exactly `ModelMetaclass` (all models, unless a custom
///   metaclass is involved) go through `model_metaclass_getattro()`: same results, without the generic slot costs.
/// - Nothing changes for metaclasses deriving from `ModelMetaclass` (alone or combined with others, defining
///   `__getattr__()`/`__getattribute__()` or not): CPython computes the slots of a new type from the MRO namespaces
///   (`type_new()` -> `fixup_slot_dispatchers()`, after the pointer inherited by `PyType_Ready()`), where it finds
///   `ModelMetaclass.__getattr__()` (or an override) and hence uses its generic slot, calling `__getattribute__()`
///   and `__getattr__()` as resolved in the MRO exactly as before (`super().__getattr__()` included).
/// - Assigning or deleting `__getattr__`/`__getattribute__` on `ModelMetaclass` (or a base of it) later makes
///   CPython recompute the slot of `ModelMetaclass` and of all its subclasses (`type_setattro()` ->
///   `update_slot()`): the generic slot comes back and the assigned function is honoured.
///
/// So this must only be applied to a heap type deriving from `type` whose own namespace defines `__getattr__()`
/// as a function equivalent to the private attributes fallback and whose `__getattribute__` is `type`'s, which
/// is checked (except for what the function does); it is idempotent. Meant to be called right after the class
/// statement (before the class is used by anything else, a requirement on free-threaded builds).
unsafe extern "C" fn install_model_metaclass_getattro(
    _self: *mut ffi::PyObject,
    metaclass: *mut ffi::PyObject,
) -> *mut ffi::PyObject {
    unsafe {
        let invalid = |detail: &std::ffi::CStr| -> *mut ffi::PyObject {
            ffi::PyErr_Format(
                ffi::PyExc_TypeError,
                c"_install_model_metaclass_getattro() expects a heap type deriving from `type`, defining `__getattr__()` (as a function) but not `__getattribute__()` in its own namespace, and whose `__getattribute__` is `type.__getattribute__`: %s"
                    .as_ptr(),
                detail.as_ptr(),
            );
            std::ptr::null_mut()
        };
        if ffi::PyType_Check(metaclass) == 0 {
            return invalid(c"not a type");
        }
        let tp = metaclass.cast::<ffi::PyTypeObject>();
        let flags = ffi::PyType_GetFlags(tp);
        if flags & ffi::Py_TPFLAGS_TYPE_SUBCLASS == 0 {
            return invalid(c"not a subclass of `type`");
        }
        if flags & ffi::Py_TPFLAGS_HEAPTYPE == 0 {
            return invalid(c"not a heap type");
        }
        let dict = type_own_dict(tp);
        if dict.is_null() {
            return invalid(c"no namespace");
        }
        // Own `__getattr__`, a plain function:
        let mut getattr: *mut ffi::PyObject = std::ptr::null_mut();
        match ffi::compat::PyDict_GetItemRef(dict, GETATTR_STR.load(Ordering::Relaxed), &raw mut getattr) {
            -1 => return std::ptr::null_mut(),
            0 => return invalid(c"no `__getattr__` in its namespace"),
            _ => {
                let is_function = ffi::Py_TYPE(getattr) == std::ptr::addr_of_mut!(ffi::PyFunction_Type);
                ffi::Py_DECREF(getattr);
                if !is_function {
                    return invalid(c"`__getattr__` is not a plain function");
                }
            }
        }
        // No own `__getattribute__`, and the one found in the MRO is `type`'s:
        match ffi::PyDict_Contains(dict, GETATTRIBUTE_STR.load(Ordering::Relaxed)) {
            -1 => return std::ptr::null_mut(),
            0 => {}
            _ => return invalid(c"`__getattribute__` in its namespace"),
        }
        if _PyType_Lookup(tp, GETATTRIBUTE_STR.load(Ordering::Relaxed))
            != TYPE_GETATTRIBUTE_DESCRIPTOR.load(Ordering::Relaxed)
        {
            return invalid(c"`__getattribute__` isn't `type.__getattribute__`");
        }

        let current = getattro_pointer(tp);
        if current != model_metaclass_getattro as *mut c_void {
            if current != TYPE_GETATTRO.load(Ordering::Relaxed) {
                // What CPython computed for a `type` subclass with a Python `__getattr__()`: its generic slot.
                GENERIC_GETATTR_HOOK.store(current, Ordering::Relaxed);
            }
            (*tp).tp_getattro = Some(model_metaclass_getattro);
            ffi::PyType_Modified(tp);
        }
        let none = ffi::Py_None();
        ffi::Py_INCREF(none);
        none
    }
}

/// `_type_own_dict_get(cls, name, default, /)`: `cls.__dict__.get(name, default)`.
unsafe extern "C" fn type_own_dict_get_fastcall(
    _self: *mut ffi::PyObject,
    args: *mut *mut ffi::PyObject,
    nargs: ffi::Py_ssize_t,
) -> *mut ffi::PyObject {
    unsafe {
        if nargs != 3 {
            ffi::PyErr_SetString(
                ffi::PyExc_TypeError,
                c"_type_own_dict_get() takes exactly 3 positional arguments".as_ptr(),
            );
            return std::ptr::null_mut();
        }
        let (cls, name, default) = (*args, *args.add(1), *args.add(2));
        if ffi::PyType_Check(cls) != 0 && has_standard_type_dict(cls) {
            let dict = type_own_dict(cls.cast::<ffi::PyTypeObject>());
            if !dict.is_null() {
                let mut value: *mut ffi::PyObject = std::ptr::null_mut();
                return match ffi::compat::PyDict_GetItemRef(dict, name, &raw mut value) {
                    -1 => std::ptr::null_mut(),
                    0 => {
                        ffi::Py_INCREF(default);
                        default
                    }
                    _ => value,
                };
            }
        }
        // Anything else: literally `cls.__dict__.get(name, default)`.
        let namespace = ffi::PyObject_GetAttr(cls, DICT_STR.load(Ordering::Relaxed));
        if namespace.is_null() {
            return std::ptr::null_mut();
        }
        let get_args = [namespace, name, default];
        let result = ffi::PyObject_VectorcallMethod(
            GET_STR.load(Ordering::Relaxed),
            get_args.as_ptr(),
            3 | ffi::PY_VECTORCALL_ARGUMENTS_OFFSET,
            std::ptr::null_mut(),
        );
        ffi::Py_DECREF(namespace);
        result
    }
}

/// The interned `'get'` and `'items'` strings (set when the objects are created, live forever).
static GET_STR: AtomicPtr<ffi::PyObject> = AtomicPtr::new(std::ptr::null_mut());
static ITEMS_STR: AtomicPtr<ffi::PyObject> = AtomicPtr::new(std::ptr::null_mut());

/// `_type_own_namespace_instances(cls, class_or_tuple, skipped_types, /)`:
/// `[(k, v) for k, v in vars(cls).items() if type(v) not in skipped_types and isinstance(v, class_or_tuple)]`
/// (`skipped_types` being a set of types whose instances can't be such instances, as a cheap pre-check).
unsafe extern "C" fn type_own_namespace_instances_fastcall(
    _self: *mut ffi::PyObject,
    args: *mut *mut ffi::PyObject,
    nargs: ffi::Py_ssize_t,
) -> *mut ffi::PyObject {
    unsafe {
        if nargs != 3 {
            ffi::PyErr_SetString(
                ffi::PyExc_TypeError,
                c"_type_own_namespace_instances() takes exactly 3 positional arguments".as_ptr(),
            );
            return std::ptr::null_mut();
        }
        let (cls, class_or_tuple, skipped_types) = (*args, *args.add(1), *args.add(2));
        if ffi::PyAnySet_Check(skipped_types) == 0 {
            ffi::PyErr_SetString(
                ffi::PyExc_TypeError,
                c"_type_own_namespace_instances(): skipped_types must be a set".as_ptr(),
            );
            return std::ptr::null_mut();
        }
        // The items to look at, as a list of `(key, value)` tuples (a snapshot: arbitrary code can run below).
        let items = if ffi::PyType_Check(cls) != 0 && has_standard_type_dict(cls) {
            let dict = type_own_dict(cls.cast::<ffi::PyTypeObject>());
            if dict.is_null() {
                ffi::PyList_New(0)
            } else {
                ffi::PyDict_Items(dict)
            }
        } else {
            // Literally `vars(cls).items()`, as a list:
            let namespace = ffi::PyObject_GetAttr(cls, DICT_STR.load(Ordering::Relaxed));
            if namespace.is_null() {
                return std::ptr::null_mut();
            }
            let items_view = ffi::PyObject_VectorcallMethod(
                ITEMS_STR.load(Ordering::Relaxed),
                [namespace].as_ptr(),
                1 | ffi::PY_VECTORCALL_ARGUMENTS_OFFSET,
                std::ptr::null_mut(),
            );
            ffi::Py_DECREF(namespace);
            if items_view.is_null() {
                return std::ptr::null_mut();
            }
            let items = ffi::PySequence_List(items_view);
            ffi::Py_DECREF(items_view);
            items
        };
        if items.is_null() {
            return std::ptr::null_mut();
        }
        let result = ffi::PyList_New(0);
        if result.is_null() {
            ffi::Py_DECREF(items);
            return std::ptr::null_mut();
        }
        let n = ffi::PyList_GET_SIZE(items);
        for i in 0..n {
            let item = ffi::PyList_GET_ITEM(items, i); // borrowed (kept alive by `items`)
            if ffi::PyTuple_Check(item) == 0 || ffi::PyTuple_GET_SIZE(item) != 2 {
                ffi::PyErr_SetString(
                    ffi::PyExc_TypeError,
                    c"_type_own_namespace_instances(): the namespace items must be pairs".as_ptr(),
                );
                ffi::Py_DECREF(result);
                ffi::Py_DECREF(items);
                return std::ptr::null_mut();
            }
            let value = ffi::PyTuple_GET_ITEM(item, 1);
            match ffi::PySet_Contains(skipped_types, ffi::Py_TYPE(value).cast::<ffi::PyObject>()) {
                1 => continue,
                0 => {}
                _ => {
                    // (e.g. an unhashable type: `type(v) not in skipped_types` would raise as well)
                    ffi::Py_DECREF(result);
                    ffi::Py_DECREF(items);
                    return std::ptr::null_mut();
                }
            }
            match ffi::PyObject_IsInstance(value, class_or_tuple) {
                1 => {
                    if ffi::PyList_Append(result, item) != 0 {
                        ffi::Py_DECREF(result);
                        ffi::Py_DECREF(items);
                        return std::ptr::null_mut();
                    }
                }
                0 => {}
                _ => {
                    ffi::Py_DECREF(result);
                    ffi::Py_DECREF(items);
                    return std::ptr::null_mut();
                }
            }
        }
        ffi::Py_DECREF(items);
        result
    }
}

/// `_type_lookup(cls, name, default, /)`: the object `name` is bound to in the namespace of the first class of
/// the MRO of `cls` having it (i.e. what the interpreter looks up -- through the type attribute cache -- before
/// invoking any descriptor), or `default`.
unsafe extern "C" fn type_lookup_fastcall(
    _self: *mut ffi::PyObject,
    args: *mut *mut ffi::PyObject,
    nargs: ffi::Py_ssize_t,
) -> *mut ffi::PyObject {
    unsafe {
        if nargs != 3 {
            ffi::PyErr_SetString(
                ffi::PyExc_TypeError,
                c"_type_lookup() takes exactly 3 positional arguments".as_ptr(),
            );
            return std::ptr::null_mut();
        }
        let (cls, name, default) = (*args, *args.add(1), *args.add(2));
        if ffi::PyType_Check(cls) == 0 || ffi::PyUnicode_CheckExact(name) == 0 {
            ffi::PyErr_SetString(
                ffi::PyExc_TypeError,
                c"_type_lookup(): expected a class and a string".as_ptr(),
            );
            return std::ptr::null_mut();
        }
        let found = _PyType_Lookup(cls.cast::<ffi::PyTypeObject>(), name);
        let result = if found.is_null() { default } else { found };
        ffi::Py_INCREF(result);
        result
    }
}

struct SyncMethodDef(ffi::PyMethodDef);

// SAFETY: the method definitions are immutable and only point to static data.
unsafe impl Sync for SyncMethodDef {}

static GETATTR_DEF: SyncMethodDef = SyncMethodDef(ffi::PyMethodDef {
    ml_name: c"_model_class_getattr".as_ptr(),
    ml_meth: ffi::PyMethodDefPointer {
        PyCFunctionFast: model_class_getattr_fastcall,
    },
    ml_flags: ffi::METH_FASTCALL,
    ml_doc: c"_model_class_getattr(cls, name, default, /)\n--\n\n\
Equivalent of `getattr(cls, name, default)` for classes whose metaclass is Pydantic's `ModelMetaclass`, \
cheaper for missing attributes."
        .as_ptr(),
});

static HASATTR_DEF: SyncMethodDef = SyncMethodDef(ffi::PyMethodDef {
    ml_name: c"_model_class_hasattr".as_ptr(),
    ml_meth: ffi::PyMethodDefPointer {
        PyCFunctionFast: model_class_hasattr_fastcall,
    },
    ml_flags: ffi::METH_FASTCALL,
    ml_doc: c"_model_class_hasattr(cls, name, /)\n--\n\n\
Equivalent of `hasattr(cls, name)` for classes whose metaclass is Pydantic's `ModelMetaclass`, \
cheaper for missing attributes."
        .as_ptr(),
});

static OWN_DICT_GET_DEF: SyncMethodDef = SyncMethodDef(ffi::PyMethodDef {
    ml_name: c"_type_own_dict_get".as_ptr(),
    ml_meth: ffi::PyMethodDefPointer {
        PyCFunctionFast: type_own_dict_get_fastcall,
    },
    ml_flags: ffi::METH_FASTCALL,
    ml_doc: c"_type_own_dict_get(cls, name, default, /)\n--\n\n\
Equivalent of `cls.__dict__.get(name, default)`, cheaper for classes with the standard `__dict__` attribute."
        .as_ptr(),
});

static OWN_NAMESPACE_INSTANCES_DEF: SyncMethodDef = SyncMethodDef(ffi::PyMethodDef {
    ml_name: c"_type_own_namespace_instances".as_ptr(),
    ml_meth: ffi::PyMethodDefPointer {
        PyCFunctionFast: type_own_namespace_instances_fastcall,
    },
    ml_flags: ffi::METH_FASTCALL,
    ml_doc: c"_type_own_namespace_instances(cls, class_or_tuple, skipped_types, /)\n--\n\n\
Equivalent of `[(k, v) for k, v in vars(cls).items() if type(v) not in skipped_types and isinstance(v, class_or_tuple)]`."
        .as_ptr(),
});

static TYPE_LOOKUP_DEF: SyncMethodDef = SyncMethodDef(ffi::PyMethodDef {
    ml_name: c"_type_lookup".as_ptr(),
    ml_meth: ffi::PyMethodDefPointer {
        PyCFunctionFast: type_lookup_fastcall,
    },
    ml_flags: ffi::METH_FASTCALL,
    ml_doc: c"_type_lookup(cls, name, default, /)\n--\n\n\
The object `name` is bound to in the namespace of the first class of the MRO of `cls` having it, or `default`."
        .as_ptr(),
});

static INSTALL_MODEL_METACLASS_GETATTRO_DEF: SyncMethodDef = SyncMethodDef(ffi::PyMethodDef {
    ml_name: c"_install_model_metaclass_getattro".as_ptr(),
    ml_meth: ffi::PyMethodDefPointer {
        PyCFunction: install_model_metaclass_getattro,
    },
    ml_flags: ffi::METH_O,
    ml_doc: c"_install_model_metaclass_getattro(metaclass, /)\n--\n\n\
Implement the class attributes access of Pydantic's `ModelMetaclass` (`type.__getattribute__()`, and for missing \
attributes the private attributes fallback of its `__getattr__()`) as the C-level slot of that exact type object."
        .as_ptr(),
});

/// Fetch (once) the descriptor bound to a name in the namespace of `type` (a borrowed reference to an object of a
/// static type's namespace, kept forever).
unsafe fn type_descriptor_once(target: &AtomicPtr<ffi::PyObject>, name: &AtomicPtr<ffi::PyObject>) -> PyResult<()> {
    unsafe {
        if target.load(Ordering::Relaxed).is_null() {
            let descriptor = _PyType_Lookup(std::ptr::addr_of_mut!(ffi::PyType_Type), name.load(Ordering::Relaxed));
            if descriptor.is_null() {
                return Err(pyo3::exceptions::PyRuntimeError::new_err(
                    "a descriptor of `type` can't be found",
                ));
            }
            ffi::Py_INCREF(descriptor);
            target.store(descriptor, Ordering::Relaxed);
        }
        Ok(())
    }
}

fn make_function<'py>(module: &Bound<'py, PyModule>, def: &'static SyncMethodDef) -> PyResult<Bound<'py, PyAny>> {
    let py = module.py();
    let module_name = module.name()?;
    // SAFETY: the definition is a valid method definition living forever, `PyCMethod_New`
    // returns a new reference or null with an exception set.
    unsafe {
        Bound::from_owned_ptr_or_err(
            py,
            ffi::PyCMethod_New(
                std::ptr::addr_of!(def.0).cast_mut(),
                std::ptr::null_mut(),
                module_name.as_ptr(),
                std::ptr::null_mut(),
            ),
        )
    }
}

/// The objects to be added to the module: the `_model_class_getattr`, `_model_class_hasattr`,
/// `_type_own_dict_get`, `_type_own_namespace_instances`, `_type_lookup` and `_install_model_metaclass_getattro`
/// built-in functions.
pub struct ModelClassLookupObjects<'py> {
    pub model_class_getattr: Bound<'py, PyAny>,
    pub model_class_hasattr: Bound<'py, PyAny>,
    pub type_own_dict_get: Bound<'py, PyAny>,
    pub type_own_namespace_instances: Bound<'py, PyAny>,
    pub type_lookup: Bound<'py, PyAny>,
    pub install_model_metaclass_getattro: Bound<'py, PyAny>,
}

/// Intern (and leak) a string, once.
unsafe fn intern_once(target: &AtomicPtr<ffi::PyObject>, value: &std::ffi::CStr, py: Python<'_>) -> PyResult<()> {
    unsafe {
        if target.load(Ordering::Relaxed).is_null() {
            let s = ffi::PyUnicode_InternFromString(value.as_ptr());
            if s.is_null() {
                return Err(PyErr::fetch(py));
            }
            target.store(s, Ordering::Relaxed);
        }
        Ok(())
    }
}

/// Create the objects to be added to the module, see `ModelClassLookupObjects`.
pub fn make_model_class_lookup_objects<'py>(module: &Bound<'py, PyModule>) -> PyResult<ModelClassLookupObjects<'py>> {
    let py = module.py();
    // SAFETY: creating (and leaking) interned strings; fetching a descriptor living forever from a static type.
    unsafe {
        intern_once(&PRIVATE_ATTRIBUTES_STR, c"__private_attributes__", py)?;
        intern_once(&DICT_STR, c"__dict__", py)?;
        intern_once(&GETATTR_STR, c"__getattr__", py)?;
        intern_once(&GETATTRIBUTE_STR, c"__getattribute__", py)?;
        intern_once(&GET_STR, c"get", py)?;
        intern_once(&ITEMS_STR, c"items", py)?;
        type_descriptor_once(&TYPE_DICT_DESCRIPTOR, &DICT_STR)?;
        type_descriptor_once(&TYPE_GETATTRIBUTE_DESCRIPTOR, &GETATTRIBUTE_STR)?;
        if OBJECT_GETATTRIBUTE_DESCRIPTOR.load(Ordering::Relaxed).is_null() {
            let descriptor = _PyType_Lookup(
                std::ptr::addr_of_mut!(ffi::PyBaseObject_Type),
                GETATTRIBUTE_STR.load(Ordering::Relaxed),
            );
            if descriptor.is_null() {
                return Err(pyo3::exceptions::PyRuntimeError::new_err(
                    "the `__getattribute__` descriptor of `object` can't be found",
                ));
            }
            ffi::Py_INCREF(descriptor);
            OBJECT_GETATTRIBUTE_DESCRIPTOR.store(descriptor, Ordering::Relaxed);
        }
        // SAFETY: reading a type slot of a valid static type object.
        TYPE_GETATTRO.store(
            getattro_pointer(std::ptr::addr_of_mut!(ffi::PyType_Type)),
            Ordering::Relaxed,
        );
    }
    Ok(ModelClassLookupObjects {
        model_class_getattr: make_function(module, &GETATTR_DEF)?,
        model_class_hasattr: make_function(module, &HASATTR_DEF)?,
        type_own_dict_get: make_function(module, &OWN_DICT_GET_DEF)?,
        type_own_namespace_instances: make_function(module, &OWN_NAMESPACE_INSTANCES_DEF)?,
        type_lookup: make_function(module, &TYPE_LOOKUP_DEF)?,
        install_model_metaclass_getattro: make_function(module, &INSTALL_MODEL_METACLASS_GETATTRO_DEF)?,
    })
}
