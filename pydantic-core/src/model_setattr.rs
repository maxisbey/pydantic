//! Attribute assignment on Pydantic model instances, in C API terms.
//!
//! `BaseModel` defines `__setattr__()` (and `__delattr__()`) in Python, so CPython gives every model class its
//! generic attribute assignment slot: `instance.name = value` looks `__setattr__` up in the MRO and calls it in a
//! Python frame, which -- for a name it has seen before -- gets a memoized handler from the class'
//! `__pydantic_setattr_handlers__` and calls it, usually `_model_field_setattr_handler()` (a second Python frame
//! storing the value in `__dict__` and the name in `__pydantic_fields_set__`).
//!
//! `_register_model_setattr(BaseModel, model_field_handler)` (called once by `pydantic.main`) records these
//! functions, and `install()` (which `ModelValidator` calls for its class when built; `_install_model_setattro(cls)`
//! from Python) sets -- on classes for which the interpreter resolves `__setattr__` and `__delattr__` to
//! `BaseModel`'s and computed its generic slot -- the slot to `model_setattro()`, which does what these two Python functions do, call by call,
//! without the frames: same lookups (`self.__pydantic_setattr_handlers__`, its `get()`, `self.__dict__`, ...),
//! same calls for anything else (other or replaced handlers, `_setattr_handler()` for new names, `__delattr__()`
//! for deletions), same results and exceptions.
//!
//! As with any slot CPython computed from Python-level definitions, assigning or deleting `__setattr__` /
//! `__delattr__` on such a class or any class of its MRO later makes CPython recompute the slot of every class
//! concerned (back to the generic one, calling whatever is defined then); classes defining or inheriting another
//! `__setattr__()`/`__delattr__()` before `BaseModel`'s never get `model_setattro()` in the first place.
use std::ffi::c_void;
use std::sync::atomic::{AtomicPtr, Ordering};

use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::PyModule;

#[cfg(all(Py_3_13, not(Py_GIL_DISABLED)))]
use crate::model_class_lookup::TypeVersion;
use crate::model_class_lookup::type_lookup;
use crate::model_instance::InstanceAttribute;

/// `BaseModel` (a borrowed reference to a class living as long as the module using this), null until registered.
static BASE_MODEL: AtomicPtr<ffi::PyObject> = AtomicPtr::new(std::ptr::null_mut());
/// `BaseModel.__dict__['__setattr__']` and `BaseModel.__dict__['__delattr__']` (plain functions; strong references
/// kept forever), null until registered.
static SETATTR_FUNCTION: AtomicPtr<ffi::PyObject> = AtomicPtr::new(std::ptr::null_mut());
static DELATTR_FUNCTION: AtomicPtr<ffi::PyObject> = AtomicPtr::new(std::ptr::null_mut());
/// `pydantic.main._model_field_setattr_handler` (a plain function; a strong reference kept forever), the memoized
/// handler for model fields, which `model_setattro()` implements inline.
static MODEL_FIELD_HANDLER: AtomicPtr<ffi::PyObject> = AtomicPtr::new(std::ptr::null_mut());
/// The code objects of `SETATTR_FUNCTION` and `MODEL_FIELD_HANDLER` as registered (strong references kept forever):
/// these functions are what `model_setattro()` implements as long as their `__code__` is that (assigning it, as code
/// reloaders do, being the one way to change what a function does in place) -- else they get called.
static SETATTR_CODE: AtomicPtr<ffi::PyObject> = AtomicPtr::new(std::ptr::null_mut());
static MODEL_FIELD_HANDLER_CODE: AtomicPtr<ffi::PyObject> = AtomicPtr::new(std::ptr::null_mut());
/// CPython's generic attribute assignment slot function for classes with a Python-level `__setattr__()` /
/// `__delattr__()` (`slot_tp_setattro`, not exposed by the C API), as found on `BaseModel` when registered.
static GENERIC_SETATTR_SLOT: AtomicPtr<c_void> = AtomicPtr::new(std::ptr::null_mut());

/// The interned strings used below (created at registration, living forever).
static SETATTR_STR: AtomicPtr<ffi::PyObject> = AtomicPtr::new(std::ptr::null_mut());
static DELATTR_STR: AtomicPtr<ffi::PyObject> = AtomicPtr::new(std::ptr::null_mut());
static HANDLERS_STR: AtomicPtr<ffi::PyObject> = AtomicPtr::new(std::ptr::null_mut());
static SETATTR_HANDLER_STR: AtomicPtr<ffi::PyObject> = AtomicPtr::new(std::ptr::null_mut());
static GET_STR: AtomicPtr<ffi::PyObject> = AtomicPtr::new(std::ptr::null_mut());
static ADD_STR: AtomicPtr<ffi::PyObject> = AtomicPtr::new(std::ptr::null_mut());

#[inline]
fn load(p: &AtomicPtr<ffi::PyObject>) -> *mut ffi::PyObject {
    p.load(Ordering::Relaxed)
}

/// The current code object of a function object (borrowed).
#[inline]
unsafe fn code_of(function: *mut ffi::PyObject) -> *mut ffi::PyObject {
    unsafe { (*function.cast::<ffi::PyFunctionObject>()).func_code }
}

/// `function(*args)` for its effect: 0, or -1 with an exception set.
#[cold]
unsafe fn call_for_effect(function: *mut ffi::PyObject, args: &[*mut ffi::PyObject]) -> std::ffi::c_int {
    unsafe {
        let result = ffi::PyObject_Vectorcall(function, args.as_ptr(), args.len(), std::ptr::null_mut());
        if result.is_null() {
            -1
        } else {
            ffi::Py_DECREF(result);
            0
        }
    }
}

/// The `tp_setattro` slot of a type, as an untyped pointer (null if unset).
#[inline]
unsafe fn setattro_pointer(tp: *mut ffi::PyTypeObject) -> *mut c_void {
    unsafe {
        match (*tp).tp_setattro {
            Some(f) => f as *mut c_void,
            None => std::ptr::null_mut(),
        }
    }
}

/// `type(self).__delattr__(self, name)` the way the generic slot calls it (`vectorcall_method()`): looked up on
/// the type (not the instance), called unbound if it is a method-like descriptor, else bound through its
/// `__get__()` if it has one, else as is.
unsafe fn call_delattr(self_: *mut ffi::PyObject, name: *mut ffi::PyObject) -> std::ffi::c_int {
    unsafe {
        let tp = ffi::Py_TYPE(self_);
        let function = type_lookup(tp, load(&DELATTR_STR));
        if function.is_null() {
            if ffi::PyErr_Occurred().is_null() {
                ffi::PyErr_SetObject(ffi::PyExc_AttributeError, load(&DELATTR_STR));
            }
            return -1;
        }
        ffi::Py_INCREF(function);
        let result = if ffi::PyType_HasFeature(ffi::Py_TYPE(function), ffi::Py_TPFLAGS_METHOD_DESCRIPTOR) != 0 {
            let args = [self_, name];
            ffi::PyObject_Vectorcall(function, args.as_ptr(), 2, std::ptr::null_mut())
        } else if let Some(get) = (*ffi::Py_TYPE(function)).tp_descr_get {
            let bound = get(function, self_, tp.cast());
            if bound.is_null() {
                ffi::Py_DECREF(function);
                return -1;
            }
            let args = [name];
            let result = ffi::PyObject_Vectorcall(bound, args.as_ptr(), 1, std::ptr::null_mut());
            ffi::Py_DECREF(bound);
            result
        } else {
            let args = [name];
            ffi::PyObject_Vectorcall(function, args.as_ptr(), 1, std::ptr::null_mut())
        };
        ffi::Py_DECREF(function);
        if result.is_null() {
            -1
        } else {
            ffi::Py_DECREF(result);
            0
        }
    }
}

/// How the instances of the model classes seen assigning attributes can be accessed (see `model_instance`).
#[cfg(all(Py_3_11, not(Py_GIL_DISABLED)))]
static INSTANCE_ATTRIBUTES: crate::model_instance::TypeCache<64> = crate::model_instance::TypeCache::new();

/// `getattr(model, '__dict__')` / `getattr(model, '__pydantic_fields_set__')` (a new reference, or null with an
/// exception set), through the descriptors remembered for the class when possible.
#[inline]
unsafe fn get_instance_attribute(model: *mut ffi::PyObject, attribute: InstanceAttribute) -> *mut ffi::PyObject {
    unsafe {
        #[cfg(all(Py_3_11, not(Py_GIL_DISABLED)))]
        {
            INSTANCE_ATTRIBUTES.get_raw(Python::assume_attached(), model, attribute)
        }
        #[cfg(not(all(Py_3_11, not(Py_GIL_DISABLED))))]
        {
            ffi::PyObject_GetAttr(model, attribute.name(Python::assume_attached()).as_ptr())
        }
    }
}

/// `self.__pydantic_setattr_handlers__` (a new reference, or null with an exception set), a class attribute read
/// through the instance: see `TypeCache::get_class_attribute()`.
#[inline]
unsafe fn get_handlers(self_: *mut ffi::PyObject) -> *mut ffi::PyObject {
    unsafe {
        #[cfg(all(Py_3_11, not(Py_GIL_DISABLED)))]
        {
            INSTANCE_ATTRIBUTES.get_class_attribute(Python::assume_attached(), self_, load(&HANDLERS_STR))
        }
        #[cfg(not(all(Py_3_11, not(Py_GIL_DISABLED))))]
        {
            ffi::PyObject_GetAttr(self_, load(&HANDLERS_STR))
        }
    }
}

/// `_model_field_setattr_handler(model, name, val)`:
///
/// ```python
/// def _model_field_setattr_handler(model: BaseModel, name: str, val: Any) -> None:
///     model.__dict__[name] = val
///     model.__pydantic_fields_set__.add(name)
/// ```
unsafe fn model_field_handler(
    model: *mut ffi::PyObject,
    name: *mut ffi::PyObject,
    value: *mut ffi::PyObject,
) -> std::ffi::c_int {
    unsafe {
        let dict = get_instance_attribute(model, InstanceAttribute::Dict);
        if dict.is_null() {
            return -1;
        }
        let result = ffi::PyObject_SetItem(dict, name, value);
        ffi::Py_DECREF(dict);
        if result != 0 {
            return -1;
        }
        let fields_set = get_instance_attribute(model, InstanceAttribute::FieldsSet);
        if fields_set.is_null() {
            return -1;
        }
        // `fields_set.add(name)`: the method of `set` for a `set` (what the method call resolves to), a method
        // call otherwise.
        let result = if ffi::Py_TYPE(fields_set) == std::ptr::addr_of_mut!(ffi::PySet_Type) {
            ffi::PySet_Add(fields_set, name)
        } else {
            let args = [fields_set, name];
            let result = ffi::PyObject_VectorcallMethod(
                load(&ADD_STR),
                args.as_ptr(),
                2 | ffi::PY_VECTORCALL_ARGUMENTS_OFFSET,
                std::ptr::null_mut(),
            );
            if result.is_null() {
                -1
            } else {
                ffi::Py_DECREF(result);
                0
            }
        };
        ffi::Py_DECREF(fields_set);
        result
    }
}

/// `handler(self, name, value)` for a handler found in (or returned for) `__pydantic_setattr_handlers__`:
/// `_model_field_setattr_handler()` inline, anything else called.
#[inline]
unsafe fn call_handler(
    handler: *mut ffi::PyObject,
    self_: *mut ffi::PyObject,
    name: *mut ffi::PyObject,
    value: *mut ffi::PyObject,
) -> std::ffi::c_int {
    unsafe {
        if handler == load(&MODEL_FIELD_HANDLER) && code_of(handler) == load(&MODEL_FIELD_HANDLER_CODE) {
            return model_field_handler(self_, name, value);
        }
        call_for_effect(handler, &[self_, name, value])
    }
}

/// The `tp_setattro` slot installed by `install_model_setattro()`: for a deletion, `__delattr__()` as the generic
/// slot calls it; for an assignment, `BaseModel.__setattr__()`:
///
/// ```python
/// def __setattr__(self, name: str, value: Any) -> None:
///     if (setattr_handler := self.__pydantic_setattr_handlers__.get(name)) is not None:
///         setattr_handler(self, name, value)
///     # if None is returned from _setattr_handler, the attribute was set directly
///     elif (setattr_handler := self._setattr_handler(name, value)) is not None:
///         setattr_handler(self, name, value)  # call here to not memo on possibly unknown fields
///         self.__pydantic_setattr_handlers__[name] = setattr_handler  # memoize the handler for faster access
/// ```
unsafe extern "C" fn model_setattro(
    self_: *mut ffi::PyObject,
    name: *mut ffi::PyObject,
    value: *mut ffi::PyObject,
) -> std::ffi::c_int {
    unsafe {
        if value.is_null() {
            return call_delattr(self_, name);
        }
        let setattr = load(&SETATTR_FUNCTION);
        if code_of(setattr) != load(&SETATTR_CODE) {
            // (not the code this implements any more: that function is to be called, as the generic slot would)
            return call_for_effect(setattr, &[self_, name, value]);
        }
        // `self.__pydantic_setattr_handlers__.get(name)`
        let handlers = get_handlers(self_);
        if handlers.is_null() {
            return -1;
        }
        let handler = if ffi::PyDict_CheckExact(handlers) != 0 {
            // (`dict.get()`: the item or `None`, i.e. no handler either way below)
            let item = ffi::PyDict_GetItemWithError(handlers, name);
            if item.is_null() && !ffi::PyErr_Occurred().is_null() {
                ffi::Py_DECREF(handlers);
                return -1;
            }
            ffi::Py_XINCREF(item);
            item
        } else {
            let args = [handlers, name];
            let item = ffi::PyObject_VectorcallMethod(
                load(&GET_STR),
                args.as_ptr(),
                2 | ffi::PY_VECTORCALL_ARGUMENTS_OFFSET,
                std::ptr::null_mut(),
            );
            if item.is_null() {
                ffi::Py_DECREF(handlers);
                return -1;
            }
            item
        };
        ffi::Py_DECREF(handlers);
        if !handler.is_null() && handler != ffi::Py_None() {
            let result = call_handler(handler, self_, name, value);
            ffi::Py_DECREF(handler);
            return result;
        }
        ffi::Py_XDECREF(handler);

        // `self._setattr_handler(name, value)`
        let args = [self_, name, value];
        let handler = ffi::PyObject_VectorcallMethod(
            load(&SETATTR_HANDLER_STR),
            args.as_ptr(),
            3 | ffi::PY_VECTORCALL_ARGUMENTS_OFFSET,
            std::ptr::null_mut(),
        );
        if handler.is_null() {
            return -1;
        }
        if handler == ffi::Py_None() {
            ffi::Py_DECREF(handler);
            return 0;
        }
        if call_handler(handler, self_, name, value) != 0 {
            ffi::Py_DECREF(handler);
            return -1;
        }
        // `self.__pydantic_setattr_handlers__[name] = setattr_handler`
        let handlers = get_handlers(self_);
        if handlers.is_null() {
            ffi::Py_DECREF(handler);
            return -1;
        }
        let result = ffi::PyObject_SetItem(handlers, name, handler);
        ffi::Py_DECREF(handlers);
        ffi::Py_DECREF(handler);
        result
    }
}

/// `_register_model_setattr(base_model, model_field_handler, /)`: record `BaseModel` -- right after its class
/// statement: a heap type defining `__setattr__()` and `__delattr__()` as plain functions in its namespace, whose
/// attribute assignment slot is therefore CPython's generic one -- and the model fields handler function.
unsafe extern "C" fn register_model_setattr(
    _self: *mut ffi::PyObject,
    args: *mut *mut ffi::PyObject,
    nargs: ffi::Py_ssize_t,
) -> *mut ffi::PyObject {
    unsafe {
        let invalid = |detail: &std::ffi::CStr| -> *mut ffi::PyObject {
            ffi::PyErr_Format(
                ffi::PyExc_TypeError,
                c"_register_model_setattr() expects a heap type defining `__setattr__()` and `__delattr__()` as functions in its own namespace (with the attribute assignment slot CPython computes for that) and a function: %s"
                    .as_ptr(),
                detail.as_ptr(),
            );
            std::ptr::null_mut()
        };
        if nargs != 2 {
            return invalid(c"two arguments expected");
        }
        let (base_model, model_field_handler) = (*args, *args.add(1));
        if ffi::PyType_Check(base_model) == 0 || ffi::PyType_GetFlags(base_model.cast()) & ffi::Py_TPFLAGS_HEAPTYPE == 0
        {
            return invalid(c"not a heap type");
        }
        if ffi::Py_TYPE(model_field_handler) != std::ptr::addr_of_mut!(ffi::PyFunction_Type) {
            return invalid(c"the handler is not a plain function");
        }
        let tp = base_model.cast::<ffi::PyTypeObject>();
        let dict = (*tp).tp_dict;
        if dict.is_null() {
            return invalid(c"no namespace");
        }
        let mut functions = [std::ptr::null_mut(); 2];
        for (i, name) in [&SETATTR_STR, &DELATTR_STR].into_iter().enumerate() {
            let mut function: *mut ffi::PyObject = std::ptr::null_mut();
            match ffi::compat::PyDict_GetItemRef(dict, load(name), &raw mut function) {
                -1 => return std::ptr::null_mut(),
                0 => return invalid(c"`__setattr__` or `__delattr__` missing from its namespace"),
                _ => {}
            }
            if ffi::Py_TYPE(function) != std::ptr::addr_of_mut!(ffi::PyFunction_Type) {
                ffi::Py_DECREF(function);
                return invalid(c"`__setattr__` or `__delattr__` is not a plain function");
            }
            functions[i] = function;
        }
        let slot = setattro_pointer(tp);
        // (`PyObject_GenericSetAttr` read from `object` rather than taken as the address of the function, which isn't
        // necessarily the same pointer from another shared object)
        let object_slot = setattro_pointer(std::ptr::addr_of_mut!(ffi::PyBaseObject_Type));
        if slot.is_null() || slot == object_slot || slot == model_setattro as *mut c_void {
            ffi::Py_DECREF(functions[0]);
            ffi::Py_DECREF(functions[1]);
            return invalid(c"unexpected attribute assignment slot");
        }
        // (references kept forever; a second registration replaces the first)
        ffi::Py_INCREF(model_field_handler);
        let (setattr_code, handler_code) = (code_of(functions[0]), code_of(model_field_handler));
        ffi::Py_INCREF(setattr_code);
        ffi::Py_INCREF(handler_code);
        let previous = [
            SETATTR_FUNCTION.swap(functions[0], Ordering::Relaxed),
            DELATTR_FUNCTION.swap(functions[1], Ordering::Relaxed),
            MODEL_FIELD_HANDLER.swap(model_field_handler, Ordering::Relaxed),
            SETATTR_CODE.swap(setattr_code, Ordering::Relaxed),
            MODEL_FIELD_HANDLER_CODE.swap(handler_code, Ordering::Relaxed),
        ];
        for p in previous {
            ffi::Py_XDECREF(p);
        }
        GENERIC_SETATTR_SLOT.store(slot, Ordering::Relaxed);
        BASE_MODEL.store(base_model, Ordering::Relaxed);
        let none = ffi::Py_None();
        ffi::Py_INCREF(none);
        none
    }
}

/// Whether every (direct) base of `tp` currently has `model_setattro()` as its attribute assignment slot and the
/// namespace of `tp` defines neither `__setattr__` nor `__delattr__` (1), or not (0); -1 with an exception set on
/// error. See `install_model_setattro()`.
unsafe fn resolves_like_installed_bases(tp: *mut ffi::PyTypeObject) -> std::ffi::c_int {
    unsafe {
        let bases = (*tp).tp_bases;
        if bases.is_null() || ffi::PyTuple_GET_SIZE(bases) == 0 {
            return 0;
        }
        for i in 0..ffi::PyTuple_GET_SIZE(bases) {
            let base = ffi::PyTuple_GET_ITEM(bases, i);
            if ffi::PyType_Check(base) == 0 || setattro_pointer(base.cast()) != model_setattro as *mut c_void {
                return 0;
            }
        }
        let dict = (*tp).tp_dict;
        if dict.is_null() {
            return 0;
        }
        for name in [&SETATTR_STR, &DELATTR_STR] {
            match ffi::PyDict_Contains(dict, load(name)) {
                0 => {}
                1 => return 0,
                _ => return -1,
            }
        }
        1
    }
}

/// What `name` resolves to in the MRO of `tp` (a borrowed pointer, null if nothing or on error -- exception then
/// set), looked up in the namespaces along `tp.__mro__` like `_PyType_Lookup()` does on a cache miss
/// (`find_name_in_mro()`), but without going through -- or filling -- the type attribute cache: for a couple of
/// lookups on a class this new (whose entries would only be invalidated again by the class attributes about to be
/// set on it), that cache is pure overhead, and evictions there cost other lookups later.
unsafe fn resolve_in_mro(tp: *mut ffi::PyTypeObject, name: *mut ffi::PyObject) -> *mut ffi::PyObject {
    unsafe {
        let mro = (*tp).tp_mro;
        if mro.is_null() {
            return std::ptr::null_mut();
        }
        for i in 0..ffi::PyTuple_GET_SIZE(mro) {
            let base = ffi::PyTuple_GET_ITEM(mro, i);
            let dict = (*base.cast::<ffi::PyTypeObject>()).tp_dict;
            if dict.is_null() {
                continue;
            }
            let mut found: *mut ffi::PyObject = std::ptr::null_mut();
            match ffi::compat::PyDict_GetItemRef(dict, name, &raw mut found) {
                1 => {
                    // (borrowed: the namespace holds it)
                    ffi::Py_DECREF(found);
                    return found;
                }
                0 => {}
                _ => return std::ptr::null_mut(),
            }
        }
        std::ptr::null_mut()
    }
}

/// If `tp` is a heap type deriving from the registered `BaseModel` whose `__setattr__` and `__delattr__` (as the
/// interpreter looks them up, in the MRO) are `BaseModel`'s and whose attribute assignment slot is the generic one
/// CPython computes in that case, make `model_setattro()` its slot. 1 if the class has that slot afterwards, 0 if
/// not, -1 on error (exception set). A no-op (0) where this doesn't apply (nothing registered, Python < 3.13,
/// free-threaded builds). Idempotent.
///
/// This changes nothing to what attribute assignment on the instances does (see `model_setattro()`), only how much
/// it costs.
///
/// # Safety
///
/// `tp` must be a valid type object pointer, and the GIL held.
pub(crate) unsafe fn install(tp: *mut ffi::PyTypeObject) -> std::ffi::c_int {
    // Python 3.13+ only: up to 3.12, `object.__setattr__(instance, ...)` (which Pydantic itself uses to bypass
    // `__setattr__()`) refuses to operate on an instance whose class has an attribute assignment slot other than
    // `object`'s or the generic one for Python classes ("can't apply this __setattr__ to ... object"); from 3.13
    // on that check only concerns type objects. Not on free-threaded builds either (unsynchronized slot update).
    #[cfg(any(not(Py_3_13), Py_GIL_DISABLED))]
    {
        let _ = tp;
        0
    }
    #[cfg(all(Py_3_13, not(Py_GIL_DISABLED)))]
    unsafe {
        let base_model = BASE_MODEL.load(Ordering::Relaxed);
        if base_model.is_null() || ffi::PyType_GetFlags(tp) & ffi::Py_TPFLAGS_HEAPTYPE == 0 {
            return 0;
        }
        let slot = setattro_pointer(tp);
        if slot == model_setattro as *mut c_void {
            return 1;
        }
        if slot != GENERIC_SETATTR_SLOT.load(Ordering::Relaxed) {
            return 0;
        }
        // The checks below are dictionary lookups in class namespaces, which can in theory -- a key there that isn't
        // an exact string, colliding with the name -- run arbitrary code, such as code modifying this very class:
        // they vouch for the class only as one consistent view of it, i.e. if it still carries afterwards the
        // version tag it has (or is given) going in (any modification resets it, and tags are never reused: see
        // `model_class_lookup::TypeVersion`), and the slot is looked at again after them.
        let Some(version) = TypeVersion::open(tp) else {
            // (a class modified more times than CPython is willing to version: the Python methods, then)
            return 0;
        };
        // What `__setattr__` / `__delattr__` resolve to for this class is what they resolve to for its bases, in MRO
        // order, unless its own namespace defines them. A base whose slot is `model_setattro()` *right now* resolves
        // both to `BaseModel`'s functions right now (the slot is only ever set below, after checking exactly that,
        // and CPython recomputes the slot of a class and of all its subclasses whenever `__setattr__` /
        // `__delattr__` is assigned or deleted anywhere in its MRO), and the MRO of this class orders the classes
        // of each base's MRO as that base's MRO does: if every base has that slot -- the usual situation for models
        // deriving from models -- and the namespace defines neither name, the class resolves both names to
        // `BaseModel`'s functions too, without walking its (often long) MRO twice.
        match resolves_like_installed_bases(tp) {
            -1 => return -1,
            1 => {}
            _ => {
                if ffi::PyType_IsSubtype(tp, base_model.cast()) == 0 {
                    return 0;
                }
                for (name, function) in [(&SETATTR_STR, &SETATTR_FUNCTION), (&DELATTR_STR, &DELATTR_FUNCTION)] {
                    let found = resolve_in_mro(tp, load(name));
                    if found.is_null() && !ffi::PyErr_Occurred().is_null() {
                        // (as `_PyType_Lookup()`: a failing lookup counts as nothing found)
                        ffi::PyErr_Clear();
                    }
                    if found != load(function) {
                        return 0;
                    }
                }
            }
        }
        if version.close().is_none() || setattro_pointer(tp) != GENERIC_SETATTR_SLOT.load(Ordering::Relaxed) {
            // (modified meanwhile: whatever the interpreter made of it stands)
            return 0;
        }
        // No `PyType_Modified()`: nothing the interpreter caches or specializes under the version tag of a class
        // depends on this slot being the generic one (attribute assignments are only specialized for classes having
        // `object`'s slot, which this class never had), and invalidating the type attribute cache entries of a
        // class about to be used by other class definitions isn't free.
        (*tp).tp_setattro = Some(model_setattro);
        1
    }
}

/// `_install_model_setattro(cls, /)`: `install()` for the class `cls`, returning whether it has the slot
/// afterwards. `ModelValidator` does this for its class when built; this entry point serves anything else wanting
/// to ensure or check it from Python (tests, mostly).
unsafe extern "C" fn install_model_setattro(_self: *mut ffi::PyObject, cls: *mut ffi::PyObject) -> *mut ffi::PyObject {
    unsafe {
        if ffi::PyType_Check(cls) == 0 {
            ffi::PyErr_SetString(
                ffi::PyExc_TypeError,
                c"_install_model_setattro() expects a class".as_ptr(),
            );
            return std::ptr::null_mut();
        }
        match install(cls.cast()) {
            -1 => std::ptr::null_mut(),
            installed => {
                let result = if installed == 1 {
                    ffi::Py_True()
                } else {
                    ffi::Py_False()
                };
                ffi::Py_INCREF(result);
                result
            }
        }
    }
}

/// `_object_setattrs(obj, names, *values)`: `object.__setattr__(obj, name, value)` for each `(name, value)` pair in
/// order (`names` a tuple of strings, as many as values), stopping at the first error -- i.e., on Python 3.13+
/// where `object.__setattr__()` applied to a non-type instance is exactly `PyObject_GenericSetAttr()`, the same as
/// the corresponding sequence of `object.__setattr__()` calls, in one call, with the per-instance attributes of models
/// (`__dict__`, `__pydantic_extra__`, `__pydantic_private__`, `__pydantic_fields_set__`) set through the
/// descriptors remembered for the class (see `model_instance`).
#[cfg(all(Py_3_13, not(Py_GIL_DISABLED)))]
unsafe extern "C" fn object_setattrs(
    _self: *mut ffi::PyObject,
    args: *mut *mut ffi::PyObject,
    nargs: ffi::Py_ssize_t,
) -> *mut ffi::PyObject {
    unsafe {
        if nargs < 2 || ffi::PyTuple_CheckExact(*args.add(1)) == 0 || ffi::PyTuple_GET_SIZE(*args.add(1)) != nargs - 2 {
            ffi::PyErr_SetString(
                ffi::PyExc_TypeError,
                c"_object_setattrs(obj, names, *values) expects a tuple of names and as many values".as_ptr(),
            );
            return std::ptr::null_mut();
        }
        let py = Python::assume_attached();
        let (obj, names) = (*args, *args.add(1));
        for i in 0..nargs - 2 {
            let (name, value) = (ffi::PyTuple_GET_ITEM(names, i), *args.add(2 + i as usize));
            let attribute = [
                InstanceAttribute::Dict,
                InstanceAttribute::Extra,
                InstanceAttribute::Private,
                InstanceAttribute::FieldsSet,
            ]
            .into_iter()
            .find(|attribute| attribute.name(py).as_ptr() == name);
            let result = match attribute {
                Some(attribute) => INSTANCE_ATTRIBUTES.set_raw(py, obj, attribute, value),
                None => ffi::PyObject_GenericSetAttr(obj, name, value),
            };
            if result != 0 {
                return std::ptr::null_mut();
            }
        }
        let none = ffi::Py_None();
        ffi::Py_INCREF(none);
        none
    }
}

#[cfg(all(Py_3_13, not(Py_GIL_DISABLED)))]
static OBJECT_SETATTRS_DEF: SyncMethodDef = SyncMethodDef(ffi::PyMethodDef {
    ml_name: c"_object_setattrs".as_ptr(),
    ml_meth: ffi::PyMethodDefPointer {
        PyCFunctionFast: object_setattrs,
    },
    ml_flags: ffi::METH_FASTCALL,
    ml_doc: c"_object_setattrs(obj, names, /, *values)\n--\n\n\
`object.__setattr__(obj, name, value)` for each name of the `names` tuple with the corresponding value, in order."
        .as_ptr(),
});

/// Create the `_object_setattrs` built-in function (Python 3.13+, non free-threaded builds only: `None` otherwise).
pub fn make_object_setattrs_function<'py>(module: &Bound<'py, PyModule>) -> PyResult<Option<Bound<'py, PyAny>>> {
    #[cfg(all(Py_3_13, not(Py_GIL_DISABLED)))]
    {
        Ok(Some(make_function(module, &OBJECT_SETATTRS_DEF)?))
    }
    #[cfg(not(all(Py_3_13, not(Py_GIL_DISABLED))))]
    {
        let _ = module;
        Ok(None)
    }
}

struct SyncMethodDef(ffi::PyMethodDef);

// SAFETY: the method definitions are immutable and only point to static data.
unsafe impl Sync for SyncMethodDef {}

static REGISTER_DEF: SyncMethodDef = SyncMethodDef(ffi::PyMethodDef {
    ml_name: c"_register_model_setattr".as_ptr(),
    ml_meth: ffi::PyMethodDefPointer {
        PyCFunctionFast: register_model_setattr,
    },
    ml_flags: ffi::METH_FASTCALL,
    ml_doc: c"_register_model_setattr(base_model, model_field_handler, /)\n--\n\n\
Record Pydantic's `BaseModel` (its `__setattr__()`/`__delattr__()` functions and generic attribute assignment slot) \
and the model fields assignment handler, for `_install_model_setattro()`."
        .as_ptr(),
});

static INSTALL_DEF: SyncMethodDef = SyncMethodDef(ffi::PyMethodDef {
    ml_name: c"_install_model_setattro".as_ptr(),
    ml_meth: ffi::PyMethodDefPointer {
        PyCFunction: install_model_setattro,
    },
    ml_flags: ffi::METH_O,
    ml_doc: c"_install_model_setattro(cls, /)\n--\n\n\
Implement attribute assignment on the instances of a model class resolving `__setattr__`/`__delattr__` to \
`BaseModel`'s as the C-level slot of that class (what `BaseModel.__setattr__()` does, without the Python frames); \
returns whether the class has that slot."
        .as_ptr(),
});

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

/// Create the `_register_model_setattr` and `_install_model_setattro` built-in functions.
pub fn make_model_setattr_functions<'py>(
    module: &Bound<'py, PyModule>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let py = module.py();
    // SAFETY: creating (and leaking) interned strings.
    unsafe {
        intern_once(&SETATTR_STR, c"__setattr__", py)?;
        intern_once(&DELATTR_STR, c"__delattr__", py)?;
        intern_once(&HANDLERS_STR, c"__pydantic_setattr_handlers__", py)?;
        intern_once(&SETATTR_HANDLER_STR, c"_setattr_handler", py)?;
        intern_once(&GET_STR, c"get", py)?;
        intern_once(&ADD_STR, c"add", py)?;
    }
    Ok((
        make_function(module, &REGISTER_DEF)?,
        make_function(module, &INSTALL_DEF)?,
    ))
}
