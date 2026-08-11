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
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU8, AtomicU32, Ordering};

    use pyo3::prelude::*;
    use pyo3::{Python, intern};

    use super::{Bound, InstanceAttribute, Py, PyAny, PyErr, PyResult, PyType, ffi};
    use crate::model_class_lookup::{
        consistent_lookups, generic_getattr_hook, object_getattribute_descriptor, type_lookup, version_tag,
    };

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

    /// What `resolve()` establishes about the `__dict__` descriptor of a class (see the two functions).
    #[derive(Clone, Copy, PartialEq, Eq)]
    pub struct DictDescriptor {
        /// `plain_dict_setter()`: setting `__dict__` to a dict through it amounts to swapping the instance's dict
        /// pointer
        plain_setter: bool,
        /// `generic_dict()`: calling it for an instance amounts to `PyObject_GenericGetDict()`
        generic_getter: bool,
    }

    const NO_DICT_SHORTCUTS: DictDescriptor = DictDescriptor {
        plain_setter: false,
        generic_getter: false,
    };

    /// What `resolve()` establishes for a class: the access, the descriptors, and the `__dict__` descriptor traits.
    type Resolved = (Access, Descriptors, DictDescriptor);

    const GENERIC: Resolved = (Access::Generic, [std::ptr::null_mut(); 4], NO_DICT_SHORTCUTS);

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
        /// `DictDescriptor::plain_setter`
        plain_dict: AtomicU8,
        descriptors: [AtomicPtr<ffi::PyObject>; 4],
        /// `DictDescriptor::generic_getter`
        dict_generic: AtomicBool,
    }

    /// Establish how instances of (exactly) `tp` can be accessed right now: the access, the descriptors, and the
    /// version tag of `tp` this holds under (0 if it can't be remembered).
    #[cold]
    unsafe fn resolve(py: Python<'_>, tp: *mut ffi::PyTypeObject) -> (Resolved, u32) {
        unsafe {
            // (all five lookups as one consistent view of the class, or nothing to remember -- see the function)
            let Some(([getattribute, found @ ..], tag)) = consistent_lookups(
                tp,
                [
                    intern!(py, "__getattribute__").as_ptr(),
                    InstanceAttribute::Dict.name(py).as_ptr(),
                    InstanceAttribute::Extra.name(py).as_ptr(),
                    InstanceAttribute::Private.name(py).as_ptr(),
                    InstanceAttribute::FieldsSet.name(py).as_ptr(),
                ],
            ) else {
                return (GENERIC, 0);
            };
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
                let descriptor = found[attribute as usize];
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
            let dict = if access == Access::Generic {
                NO_DICT_SHORTCUTS
            } else {
                let descriptor = descriptors[InstanceAttribute::Dict as usize];
                DictDescriptor {
                    // (only reads the descriptor and type flags: nothing runs)
                    plain_setter: plain_dict_setter(tp, descriptor),
                    // (may create a class the first time -- nothing touching this one, but code does run: hence the
                    // version tag checked once more below)
                    generic_getter: generic_dict(py, tp, descriptor).unwrap_or(false),
                }
            };
            if version_tag(tp) != tag {
                return (GENERIC, 0);
            }
            ((access, descriptors, dict), tag)
        }
    }

    /// Whether the getter of the `__dict__` getset `descriptor` found for `tp` is the one CPython gives the
    /// classes declaring `__dict__` in `__slots__` (or getting one implicitly), for a class without a built-in
    /// base class having a `__dict__` of its own: calling the descriptor for an instance then comes to
    /// `PyObject_GenericGetDict()` -- what that getter ends in for such classes.
    unsafe fn generic_dict(
        py: Python<'_>,
        tp: *mut ffi::PyTypeObject,
        descriptor: *mut ffi::PyObject,
    ) -> PyResult<bool> {
        /// The address of that getter, taken from a class created for the purpose.
        static SLOTS_DICT_GETTER: OnceLock<usize> = OnceLock::new();
        let expected = match SLOTS_DICT_GETTER.get() {
            Some(&getter) => getter,
            None => {
                let namespace = pyo3::types::PyDict::new(py);
                namespace.set_item("__slots__", ("__dict__",))?;
                let probe = py.get_type::<pyo3::types::PyType>().call1((
                    "_DictProbe",
                    pyo3::types::PyTuple::empty(py),
                    namespace,
                ))?;
                // SAFETY: a valid (type) object and an interned name
                let getter = unsafe { slots_dict_getter(probe.as_ptr().cast(), py) }.unwrap_or(0);
                *SLOTS_DICT_GETTER.get_or_init(|| getter)
            }
        };
        // SAFETY: caller contract (`tp` valid, GIL held); `descriptor` is a getset descriptor of its MRO
        unsafe {
            Ok(expected != 0
                && slots_dict_getter_of(descriptor) == Some(expected)
                && builtin_base_with_dict(tp).is_null())
        }
    }

    /// The address of the getter of the `__dict__` getset descriptor of `tp`, if it has such a descriptor.
    unsafe fn slots_dict_getter(tp: *mut ffi::PyTypeObject, py: Python<'_>) -> Option<usize> {
        unsafe {
            let descriptor = type_lookup(tp, InstanceAttribute::Dict.name(py).as_ptr());
            if descriptor.is_null() || ffi::Py_TYPE(descriptor) != std::ptr::addr_of_mut!(ffi::PyGetSetDescr_Type) {
                return None;
            }
            slots_dict_getter_of(descriptor)
        }
    }

    /// The address of the getter of a getset descriptor.
    unsafe fn slots_dict_getter_of(descriptor: *mut ffi::PyObject) -> Option<usize> {
        unsafe {
            let getset = (*descriptor.cast::<ffi::PyGetSetDescrObject>()).d_getset;
            if getset.is_null() {
                return None;
            }
            (*getset).get.map(|get| get as usize)
        }
    }

    /// CPython's `get_builtin_base_with_dict()`: the first built-in (non-heap) base class of `tp` other than the
    /// root of its base chain that has a `__dict__` offset, or null.
    unsafe fn builtin_base_with_dict(mut tp: *mut ffi::PyTypeObject) -> *mut ffi::PyTypeObject {
        unsafe {
            while !(*tp).tp_base.is_null() {
                if (*tp).tp_dictoffset != 0 && (*tp).tp_flags & ffi::Py_TPFLAGS_HEAPTYPE == 0 {
                    return tp;
                }
                tp = (*tp).tp_base;
            }
            std::ptr::null_mut()
        }
    }

    /// Whether setting `__dict__` to a dict on an instance of (exactly) `tp` through `descriptor` -- the getset
    /// descriptor that name resolves to -- comes down to swapping the pointer `_PyObject_GetDictPtr()` gives (new
    /// reference in, old one released): the descriptor's setter is one of the interpreter's own `__dict__` setters
    /// (`subtype_setdict()` given by `type.__new__()`, or `PyObject_GenericSetDict()`; identified by the getset
    /// definition living in the interpreter's image), all of which do that for a dict value unless the instance
    /// keeps its attributes as inline values (3.13+; excluded here, as `_PyObject_GetDictPtr()` would materialize
    /// a dict for those first).
    unsafe fn plain_dict_setter(tp: *mut ffi::PyTypeObject, descriptor: *mut ffi::PyObject) -> bool {
        // (established -- and exercised -- for the managed dicts of 3.12+; the descriptor call before that)
        #[cfg(not(Py_3_12))]
        {
            let _ = (tp, descriptor);
            false
        }
        #[cfg(Py_3_12)]
        unsafe {
            #[cfg(Py_3_13)]
            if ffi::PyType_GetFlags(tp) & TPFLAGS_INLINE_VALUES != 0 {
                return false;
            }
            #[cfg(not(Py_3_13))]
            let _ = tp;
            let getset = (*descriptor.cast::<ffi::PyGetSetDescrObject>()).d_getset;
            !getset.is_null()
                && (*getset).set.is_some()
                && !(*getset).name.is_null()
                && std::ffi::CStr::from_ptr((*getset).name) == c"__dict__"
                && in_interpreter_image(getset.cast::<c_void>().cast_const())
        }
    }

    /// Whether `address` -- a `PyGetSetDef` -- lies within the loaded image (shared library or executable) of the
    /// interpreter itself. The distinct definitions ever asked about are a handful of static tables (memoized: the
    /// `dladdr()` walk behind the answer isn't cheap, and this runs whenever a class gets (re)established).
    #[cfg(unix)]
    #[cfg_attr(not(Py_3_12), allow(dead_code))]
    fn in_interpreter_image(address: *const c_void) -> bool {
        const MEMO: usize = 8;
        /// (address, answer + 1) pairs; 0 = empty. GIL-serialized like everything here.
        static SEEN: [(AtomicPtr<c_void>, AtomicU8); MEMO] =
            [const { (AtomicPtr::new(std::ptr::null_mut()), AtomicU8::new(0)) }; MEMO];
        static NEXT: AtomicU8 = AtomicU8::new(0);
        for (seen, answer) in &SEEN {
            match answer.load(Ordering::Acquire) {
                0 => break,
                answer if seen.load(Ordering::Relaxed).cast_const() == address => return answer == 2,
                _ => {}
            }
        }
        let answer = located_in_interpreter_image(address);
        let slot = &SEEN[NEXT.fetch_add(1, Ordering::Relaxed) as usize % MEMO];
        slot.1.store(0, Ordering::Relaxed);
        slot.0.store(address.cast_mut(), Ordering::Relaxed);
        slot.1.store(if answer { 2 } else { 1 }, Ordering::Release);
        answer
    }

    /// The `dladdr()` part of `in_interpreter_image()`.
    #[cfg(unix)]
    #[cfg_attr(not(Py_3_12), allow(dead_code))]
    fn located_in_interpreter_image(address: *const c_void) -> bool {
        #[repr(C)]
        #[allow(clippy::struct_field_names)]
        struct DlInfo {
            dli_fname: *const std::ffi::c_char,
            dli_fbase: *mut c_void,
            dli_sname: *const std::ffi::c_char,
            dli_saddr: *mut c_void,
        }
        unsafe extern "C" {
            fn dladdr(address: *const c_void, info: *mut DlInfo) -> c_int;
        }
        let locate = |address: *const c_void| {
            let mut info = std::mem::MaybeUninit::<DlInfo>::zeroed();
            // SAFETY: `dladdr()` only writes `info`, for any address
            unsafe { (dladdr(address, info.as_mut_ptr()) != 0).then(|| info.assume_init().dli_fbase) }
        };
        let anchor = std::ptr::addr_of!(ffi::PyBaseObject_Type).cast::<c_void>();
        matches!((locate(address), locate(anchor)), (Some(a), Some(b)) if !a.is_null() && a == b)
    }

    #[cfg(not(unix))]
    #[cfg_attr(not(Py_3_12), allow(dead_code))]
    fn in_interpreter_image(_address: *const c_void) -> bool {
        false
    }

    impl Entry {
        #[allow(clippy::declare_interior_mutable_const)]
        const EMPTY: Self = Self::new();

        pub const fn new() -> Self {
            Self {
                class: AtomicPtr::new(std::ptr::null_mut()),
                tag: AtomicU32::new(0),
                access: AtomicU8::new(Access::Generic as u8),
                plain_dict: AtomicU8::new(0),
                descriptors: [
                    AtomicPtr::new(std::ptr::null_mut()),
                    AtomicPtr::new(std::ptr::null_mut()),
                    AtomicPtr::new(std::ptr::null_mut()),
                    AtomicPtr::new(std::ptr::null_mut()),
                ],
                dict_generic: AtomicBool::new(false),
            }
        }

        /// How instances of (exactly) `tp` can be accessed right now, from this entry if it is about `tp` under its
        /// current version tag, established (and stored in this entry) otherwise.
        #[inline]
        unsafe fn access(&self, py: Python<'_>, tp: *mut ffi::PyTypeObject) -> Resolved {
            unsafe {
                match self.hit(tp, version_tag(tp)) {
                    Some(resolved) => resolved,
                    None => self.miss(py, tp),
                }
            }
        }

        /// What this entry remembers for `tp` if it is about `tp` under `tag`, its current version tag.
        #[inline]
        unsafe fn hit(&self, tp: *mut ffi::PyTypeObject, tag: u32) -> Option<Resolved> {
            (tag != 0 && tag == self.tag.load(Ordering::Acquire) && tp == self.class.load(Ordering::Relaxed)).then(
                || {
                    let access = match self.access.load(Ordering::Relaxed) {
                        2 => Access::Direct,
                        1 => Access::DirectSet,
                        _ => Access::Generic,
                    };
                    (
                        access,
                        std::array::from_fn(|i| self.descriptors[i].load(Ordering::Relaxed)),
                        DictDescriptor {
                            plain_setter: self.plain_dict.load(Ordering::Relaxed) != 0,
                            generic_getter: self.dict_generic.load(Ordering::Relaxed),
                        },
                    )
                },
            )
        }

        /// Whether this entry is the one to (re)fill for `tp` in its set: about `tp` already (under an older version
        /// tag), or never filled. (Entries about other classes are only compared by address, never looked into: the
        /// class an entry was filled for may be gone.)
        #[inline]
        fn reusable_for(&self, tp: *mut ffi::PyTypeObject) -> bool {
            let class = self.class.load(Ordering::Relaxed);
            class == tp || class.is_null()
        }

        #[cold]
        unsafe fn miss(&self, py: Python<'_>, tp: *mut ffi::PyTypeObject) -> Resolved {
            unsafe {
                let ((access, descriptors, dict), tag) = resolve(py, tp);
                if tag != 0 {
                    self.tag.store(0, Ordering::Relaxed);
                    self.class.store(tp, Ordering::Relaxed);
                    for (i, descriptor) in descriptors.iter().enumerate() {
                        self.descriptors[i].store(*descriptor, Ordering::Relaxed);
                    }
                    self.access.store(access as u8, Ordering::Relaxed);
                    self.plain_dict.store(u8::from(dict.plain_setter), Ordering::Relaxed);
                    self.dict_generic.store(dict.generic_getter, Ordering::Relaxed);
                    self.tag.store(tag, Ordering::Release);
                }
                (access, descriptors, dict)
            }
        }
    }

    unsafe extern "C" {
        // Declared in `Include/cpython/object.h` (not exposed by `pyo3-ffi`): the address of the `__dict__` pointer
        // of an instance (null if it can't have one). Only creates the dictionary for the types storing attributes
        // as inline values (3.13+, excluded wherever this is used; classes with `BaseModel`'s `__slots__` never are
        // on 3.13) or, before 3.13, still holding the values they are created with (as the `__dict__` setter does).
        fn _PyObject_GetDictPtr(obj: *mut ffi::PyObject) -> *mut *mut ffi::PyObject;
    }

    /// `Py_TPFLAGS_INLINE_VALUES` (`Include/object.h`, Python 3.13+; not exposed by `pyo3-ffi`).
    #[cfg(Py_3_13)]
    const TPFLAGS_INLINE_VALUES: std::ffi::c_ulong = 1 << 2;

    /// Something establishing how the instances of a class can be accessed.
    trait AccessSource {
        unsafe fn access(&self, py: Python<'_>, tp: *mut ffi::PyTypeObject) -> Resolved;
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
            if let (Access::Direct, descriptors, dict) = source.access(py, tp) {
                if matches!(attribute, InstanceAttribute::Dict) && dict.generic_getter {
                    // (what calling the descriptor comes to, see `generic_dict()`)
                    return ffi::PyObject_GenericGetDict(obj, std::ptr::null_mut());
                }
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
            if let (Access::Direct | Access::DirectSet, descriptors, dict) = source.access(py, tp) {
                return store(
                    descriptors[attribute as usize],
                    attribute as usize,
                    dict.plain_setter,
                    obj,
                    value,
                );
            }
            ffi::PyObject_GenericSetAttr(obj, attribute.name(py).as_ptr(), value)
        }
    }

    /// What `PyObject_GenericSetAttr()` does with the data descriptor it finds: call its `__set__()` -- or, for the
    /// slot members (`__pydantic_extra__`, `__pydantic_private__`, `__pydantic_fields_set__`: a member descriptor,
    /// as `resolve()` checked, which applies to `obj`, an instance of the class it was looked up on), what that call
    /// (`member_set()` / `PyMember_SetOne()`) does for a value and a writable `Py_T_OBJECT_EX` member: swap the
    /// pointer at the member offset. 0, or -1 with an exception set.
    ///
    /// Likewise for `__dict__` set to a dict where `plain_dict_setter()`: swap the instance's dict pointer.
    #[inline]
    unsafe fn store(
        descriptor: *mut ffi::PyObject,
        index: usize,
        plain_dict: bool,
        obj: *mut ffi::PyObject,
        value: *mut ffi::PyObject,
    ) -> c_int {
        unsafe {
            if index == InstanceAttribute::Dict as usize {
                if plain_dict
                    && !value.is_null()
                    && ffi::PyDict_Check(value) != 0
                    && let pointer = _PyObject_GetDictPtr(obj)
                    && !pointer.is_null()
                {
                    ffi::Py_INCREF(value);
                    let old = std::ptr::replace(pointer, value);
                    ffi::Py_XDECREF(old);
                    return 0;
                }
            } else if !value.is_null()
                && let member = (*descriptor.cast::<ffi::PyMemberDescrObject>()).d_member
                && (*member).type_code == ffi::Py_T_OBJECT_EX
                && (*member).flags == 0
            {
                // (member offsets of object slots are pointer-aligned)
                #[allow(clippy::cast_ptr_alignment)]
                let slot = obj.cast::<u8>().offset((*member).offset).cast::<*mut ffi::PyObject>();
                ffi::Py_INCREF(value);
                let old = std::ptr::replace(slot, value);
                ffi::Py_XDECREF(old);
                return 0;
            }
            ffi::Py_INCREF(descriptor);
            let set = (*ffi::Py_TYPE(descriptor)).tp_descr_set.unwrap();
            let result = set(descriptor, obj, value);
            ffi::Py_DECREF(descriptor);
            result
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

    /// `object.__setattr__(obj, name, value)` for the four attributes in `InstanceAttribute` order, stopping at the
    /// first failure (the accesses established once for the four).
    #[inline]
    fn set_all(source: &impl AccessSource, obj: &Bound<'_, PyAny>, values: [&Bound<'_, PyAny>; 4]) -> PyResult<()> {
        let py = obj.py();
        // SAFETY: valid objects, GIL held; see `Entry` for the descriptors.
        unsafe {
            let raw = obj.as_ptr();
            let tp = ffi::Py_TYPE(raw);
            let (access, descriptors, dict) = source.access(py, tp);
            for (index, value) in values.into_iter().enumerate() {
                let value = value.as_ptr();
                let result = match access {
                    Access::Direct | Access::DirectSet => {
                        store(descriptors[index], index, dict.plain_setter, raw, value)
                    }
                    Access::Generic => ffi::PyObject_GenericSetAttr(raw, ATTRIBUTES[index].name(py).as_ptr(), value),
                };
                if result != 0 {
                    return Err(PyErr::fetch(py));
                }
            }
            Ok(())
        }
    }

    /// The four attributes, in order.
    const ATTRIBUTES: [InstanceAttribute; 4] = [
        InstanceAttribute::Dict,
        InstanceAttribute::Extra,
        InstanceAttribute::Private,
        InstanceAttribute::FieldsSet,
    ];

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
        unsafe fn access(&self, py: Python<'_>, tp: *mut ffi::PyTypeObject) -> Resolved {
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
        #[inline]
        pub fn get<'py>(&self, obj: &Bound<'py, PyAny>, attribute: InstanceAttribute) -> PyResult<Bound<'py, PyAny>> {
            get(self, obj, attribute)
        }

        /// `getattr(obj, name, None)` for `hasattr()`-like purposes: `None` if an `AttributeError` is raised.
        #[inline]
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

        /// `object.__setattr__()` of `__dict__`, `__pydantic_extra__`, `__pydantic_private__` and
        /// `__pydantic_fields_set__` (in that order) to these `values`, stopping at the first failure.
        pub fn set_all(&self, obj: &Bound<'_, PyAny>, values: [&Bound<'_, PyAny>; 4]) -> PyResult<()> {
            set_all(self, obj, values)
        }
    }

    /// Accessors for the instances of any class, remembering up to `N` classes: `N / WAYS` sets of `WAYS` entries,
    /// a class going in the set its address hashes to (a program cycling through more hot classes than that in one
    /// set re-establishes the evicted ones -- correct, only slower; a direct-mapped table did that for any two hot
    /// classes sharing a slot, which with hundreds of model classes was the norm). See the module documentation.
    pub struct TypeCache<const N: usize> {
        entries: [Entry; N],
        /// round-robin victim choice per set, when no entry of the set is stale
        next_victim: [AtomicU8; N],
    }

    /// Entries per set of a `TypeCache` (all looked at on a lookup: a few loads and compares).
    const WAYS: usize = 4;

    impl<const N: usize> AccessSource for TypeCache<N> {
        #[inline]
        unsafe fn access(&self, py: Python<'_>, tp: *mut ffi::PyTypeObject) -> Resolved {
            const { assert!(N >= WAYS && N.is_multiple_of(WAYS)) };
            // (type objects are large and allocated all over the heap: a multiplicative hash of the address)
            let hash = ((tp as usize) >> 4).wrapping_mul(0x9E37_79B9_7F4A_7C15_u64 as usize);
            let set = (hash >> 16) % (N / WAYS) * WAYS;
            // SAFETY: caller contract (`tp` valid, GIL held)
            unsafe {
                let tag = version_tag(tp);
                for way in 0..WAYS {
                    if let Some(resolved) = self.entries[set + way].hit(tp, tag) {
                        return resolved;
                    }
                }
                self.miss(py, tp, set)
            }
        }
    }

    impl<const N: usize> TypeCache<N> {
        #[cold]
        unsafe fn miss(&self, py: Python<'_>, tp: *mut ffi::PyTypeObject, set: usize) -> Resolved {
            unsafe {
                // the entry to (re)fill: the one about `tp` or an empty one if any, else each of the set in turn
                let way = match (0..WAYS).find(|&way| self.entries[set + way].reusable_for(tp)) {
                    Some(way) => way,
                    None => self.next_victim[set].fetch_add(1, Ordering::Relaxed) as usize % WAYS,
                };
                self.entries[set + way].miss(py, tp)
            }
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
                next_victim: [const { AtomicU8::new(0) }; N],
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

        /// What `getattr(obj, name)` evaluates to, when that is a plain (non-descriptor) object of the MRO of the
        /// class of `obj` and can be told without running anything but the lookup of `name` in the instance
        /// `__dict__` that `object.__getattribute__()` does before returning such a class attribute (see
        /// `object_getattribute_reads()`; a `__dict__` entry of that name, or an error looking it up, make this
        /// not apply): a new reference, or null when this doesn't apply (nothing is raised).
        ///
        /// # Safety
        ///
        /// As for `get_class_attribute()`.
        #[cfg(Py_3_12)]
        #[inline]
        pub unsafe fn peek_class_attribute(
            &self,
            py: Python<'_>,
            obj: *mut ffi::PyObject,
            name: *mut ffi::PyObject,
        ) -> *mut ffi::PyObject {
            unsafe {
                let tp = ffi::Py_TYPE(obj);
                if !self.object_getattribute_reads(py, tp) {
                    return std::ptr::null_mut();
                }
                let class_attribute = type_lookup(tp, name);
                if class_attribute.is_null() || (*ffi::Py_TYPE(class_attribute)).tp_descr_get.is_some() {
                    return std::ptr::null_mut();
                }
                // (a strong reference: looking the name up in the instance dictionary can in theory run code)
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
                    if found != 0 {
                        // Shadowed by the instance (or keys comparing badly): let the generic access tell.
                        if found == 1 {
                            ffi::Py_DECREF(item);
                        } else {
                            ffi::PyErr_Clear();
                        }
                        ffi::Py_DECREF(class_attribute);
                        return std::ptr::null_mut();
                    }
                }
                class_attribute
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

        /// `object.__setattr__(obj, name, value)` (`PyObject_GenericSetAttr()`) at the C level: 0, or -1 with an
        /// exception set.
        ///
        /// # Safety
        ///
        /// `obj` and `value` must be valid object pointers, and the GIL held.
        #[cfg_attr(not(Py_3_13), allow(dead_code))]
        #[inline]
        pub unsafe fn set_raw(
            &self,
            py: Python<'_>,
            obj: *mut ffi::PyObject,
            attribute: InstanceAttribute,
            value: *mut ffi::PyObject,
        ) -> c_int {
            unsafe { set_raw(self, py, obj, attribute, value) }
        }

        /// `getattr(obj, name)` at the C level: a new reference, or null with an exception set.
        ///
        /// # Safety
        ///
        /// `obj` must be a valid object pointer, and the GIL held.
        #[inline]
        pub unsafe fn get_raw(
            &self,
            py: Python<'_>,
            obj: *mut ffi::PyObject,
            attribute: InstanceAttribute,
        ) -> *mut ffi::PyObject {
            unsafe { get_raw(self, py, obj, attribute) }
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

        /// `object.__setattr__()` of `__dict__`, `__pydantic_extra__`, `__pydantic_private__` and
        /// `__pydantic_fields_set__` (in that order) to these `values`, stopping at the first failure.
        pub fn set_all(&self, obj: &Bound<'_, PyAny>, values: [&Bound<'_, PyAny>; 4]) -> PyResult<()> {
            for (attribute, value) in [
                InstanceAttribute::Dict,
                InstanceAttribute::Extra,
                InstanceAttribute::Private,
                InstanceAttribute::FieldsSet,
            ]
            .into_iter()
            .zip(values)
            {
                self.set(obj, attribute, value)?;
            }
            Ok(())
        }
    }
}
