//! Native bodies for the hot Python-level methods of `BaseModel` and `TypeAdapter` (CPython 3.12+, non
//! free-threaded builds: this module isn't built otherwise).
//!
//! `BaseModel.model_validate()`, `model_dump()`, `TypeAdapter.validate_python()`, ... are one-statement Python
//! functions forwarding their arguments to a method of the class' / adapter's `SchemaValidator` or
//! `SchemaSerializer` (`BaseModel.__init__` called as a function -- `super().__init__(**data)` -- is handled the
//! same way). Per call, that statement costs a Python frame (pushed, its ~15 keyword-only parameters
//! bound and the missing ones filled from `__kwdefaults__` one dictionary lookup each, popped), the attribute
//! lookups and a keyword call re-binding everything on the other side: 150-250 ns, a quarter of a small model's
//! validation or dump.
//!
//! CPython (3.12+) lets an extension give a *function object* another implementation of the vectorcall protocol
//! (`PyFunction_SetVectorcall()`), which the interpreter then calls instead of pushing a frame for the function's
//! code -- everywhere: the generic `CALL`/`CALL_KW` paths check for it, and the function's version being reset,
//! no call site specializes (inlines) it any more. The function object itself is unchanged: same `__code__`,
//! signature, defaults, docstring, identity, place in the class namespace; overriding the method in a subclass,
//! replacing it, wrapping it, `super()` calls to it... all keep their meaning since only *what calling that very
//! object does* is affected -- and CPython's documented condition for this API is precisely that the behavior of
//! calling it is preserved.
//!
//! `_use_native_method_bodies(**functions)` (called by `pydantic.main` and `pydantic.type_adapter` with their
//! functions) does that for the functions it knows (see `BODIES`), after checking that their signature is the
//! one the native body was written against. A native body does exactly what the Python body does -- same
//! lookups, same call into the same Rust implementation with the same argument conversions -- when it can tell,
//! *without running anything*, that this is all the Python body would do:
//!
//! - the function is (still) the registered one with the same `__code__`, no `__defaults__`, and the same
//!   `__kwdefaults__` dictionary holding the same values (it is watched: after a modification, the Python body
//!   runs until the values are all the original objects again);
//! - the positional parameters are passed positionally and the keyword arguments are given by their interned
//!   names, once each (what compiled call sites do);
//! - the object the Python body would call the method of is known from MRO / instance dictionary lookups alone
//!   (standard attribute access slots and `__getattribute__`, no data descriptor in the way, no instance-level
//!   shadowing -- see `Receiver`) and is a genuine `SchemaValidator` / `SchemaSerializer` (not a plugin wrapper,
//!   not the mock of an incomplete model or adapter, whose rebuilding inspects the *calling frame*);
//! - every argument value is of a type the inline conversions of `crate::fast_kwargs` handle (they are the ones
//!   of the fast method entries, falling back to pyo3's conversions -- hence identical results and errors);
//! - for the validation methods, `by_alias`/`by_name` aren't the combination the Python body raises a
//!   `PydanticUserError` for.
//!
//! Anything else calls the original implementation (the Python code, in its frame), unchanged. The warning the
//! serialization methods may emit at the end (`Pydantic serializer warnings: ...`, against the current frame) is
//! emitted with the context that frame would have given it (file name, line of the call, module name, registry of
//! the module globals). So results, exceptions and warnings are identical; the observable differences are those
//! of the frame that doesn't exist:
//! tracebacks of exceptions raised by the validation / serialization (`ValidationError` included) lack the entry
//! of the method (a `__tracebackhide__` frame for the validation ones), `sys.settrace()`/`sys.setprofile()`/
//! `sys.monitoring` see neither that call nor the `c_call` of the schema method (profilers attribute the time to
//! the calling line), and code running during validation / serialization (validators, serializers, default
//! factories, `model_post_init()`) sees one frame less on the stack.
use std::cell::Cell;
use std::ffi::{c_int, c_void};
use std::marker::PhantomData;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU32, Ordering};

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::type_object::PyTypeInfo;
use pyo3::types::{PyDict, PyDictMethods, PyString, PyTuple};
use pyo3::{Borrowed, ffi};

use crate::fast_kwargs::{Fallback, Fast, KeywordBinder, bool_or, object, opt_bool, opt_object, opt_str, partial_mode};
use crate::model_class_lookup::{
    SCHEMA_SERIALIZER_METHODS, SCHEMA_VALIDATOR_METHODS, TypeVersion, peek_plain_class_attribute, type_lookup,
    version_tag,
};
use crate::model_instance::TypeCache;
use crate::serializers::WarningSite;
use crate::serializers::fast_methods::{indent, ser_mode, warnings_mode};
use crate::{SchemaSerializer, SchemaValidator};

unsafe extern "C" {
    // Public C API (3.12+) not exposed by `pyo3-ffi`.
    fn PyFunction_SetVectorcall(func: *mut ffi::PyObject, vectorcall: ffi::vectorcallfunc);
    fn PyDict_AddWatcher(
        callback: unsafe extern "C" fn(c_int, *mut ffi::PyObject, *mut ffi::PyObject, *mut ffi::PyObject) -> c_int,
    ) -> c_int;
    fn PyDict_Watch(watcher_id: c_int, dict: *mut ffi::PyObject) -> c_int;
    // Declared in `Include/cpython/object.h`: the address of the `__dict__` pointer of an instance (null if it can't
    // have one), creating the dictionary only for a class storing attributes as inline values that has none yet.
    fn _PyObject_GetDictPtr(obj: *mut ffi::PyObject) -> *mut *mut ffi::PyObject;
}

/// The interned attribute names (created at first registration, living forever).
static VALIDATOR_STR: AtomicPtr<ffi::PyObject> = AtomicPtr::new(std::ptr::null_mut());
static SERIALIZER_STR: AtomicPtr<ffi::PyObject> = AtomicPtr::new(std::ptr::null_mut());
static ADAPTER_VALIDATOR_STR: AtomicPtr<ffi::PyObject> = AtomicPtr::new(std::ptr::null_mut());
static ADAPTER_SERIALIZER_STR: AtomicPtr<ffi::PyObject> = AtomicPtr::new(std::ptr::null_mut());
/// The `SchemaValidator` and `SchemaSerializer` type objects (borrowed, living as long as the module).
static SCHEMA_VALIDATOR_TYPE: AtomicPtr<ffi::PyTypeObject> = AtomicPtr::new(std::ptr::null_mut());
static SCHEMA_SERIALIZER_TYPE: AtomicPtr<ffi::PyTypeObject> = AtomicPtr::new(std::ptr::null_mut());
/// The id of the dictionary watcher over the `__kwdefaults__` of the registered functions (-1 until created).
static KWDEFAULTS_WATCHER: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(-1);

/// How the attributes of model instances are read, per class (see `crate::model_instance`).
static MODEL_INSTANCES: TypeCache<64> = TypeCache::new();

#[inline]
fn load<T>(p: &AtomicPtr<T>) -> *mut T {
    p.load(Ordering::Relaxed)
}

/// The object a `Receiver` prediction leads to for a model class (see `resolve_class_validator()` /
/// `resolve_instance_serializer()`), remembered per class under the version tags of the class and of its metaclass:
/// like CPython's type attribute cache (whose probes this saves), an entry holds a *borrowed* pointer -- owned by the
/// namespace of a class along the MRO -- and is only trusted while both tags are the ones it was filled under. Any
/// change to the class, a base, the metaclass or a base of it that could alter these lookups, the attribute access
/// slots or that ownership resets the tags concerned before anything else can run (`PyType_Modified()`; tags are never
/// reused), so under matching tags the pointer is what the lookups would find right now, alive. (Holding strong
/// references here instead would keep model classes -- referenced by their own validator / serializer -- alive until
/// their entry happens to be evicted.)
///
/// Two rules keep that sound in the presence of namespace keys running code from within lookups (a `str` subclass
/// with a colliding hash and a Python `__eq__`, which can modify the class -- freeing what an earlier lookup found --
/// in the middle of a later one), and they are the whole interface: `get()` hands out a *new reference*, taken right
/// after the tags matched with nothing able to run in between, so no caller ever holds a borrowed pointer across an
/// operation that can run code; and `miss()` brackets the lookups establishing an entry between version tags taken
/// *before* them and compared *after* them (`TypeVersion`), using and remembering what they found only if nothing
/// moved -- else the Python body runs and looks things up for itself.
///
/// Set-associative by class address (`CLASS_MEMO_WAYS` entries per set, all looked at on a lookup: two hot classes
/// hashing alike coexist, which a direct-mapped table -- with hundreds of model classes around -- turned into
/// re-establishing both on every call); the GIL serializes accesses (non-free-threaded builds only).
struct ClassMemo {
    entries: [MemoEntry; CLASS_MEMO_SIZE],
    /// round-robin victim choice per set, when no entry of the set is stale
    next_victim: [std::sync::atomic::AtomicU8; CLASS_MEMO_SIZE / CLASS_MEMO_WAYS],
    /// What this memo remembers for a class: `resolve_class_validator()` or `resolve_instance_serializer()`.
    resolve: unsafe fn(*mut ffi::PyTypeObject) -> *mut ffi::PyObject,
}

const CLASS_MEMO_BITS: u32 = 8;
const CLASS_MEMO_SIZE: usize = 1 << CLASS_MEMO_BITS;
const CLASS_MEMO_WAYS: usize = 4;
const CLASS_MEMO_SET_BITS: u32 = CLASS_MEMO_BITS - 2;

struct MemoEntry {
    class: AtomicPtr<ffi::PyTypeObject>,
    /// 0: empty / being filled.
    class_version: AtomicU32,
    metaclass_version: AtomicU32,
    /// What `ClassMemo::resolve` found for the class under these tags (borrowed, see `ClassMemo`), or null if the
    /// prediction doesn't apply to it.
    target: AtomicPtr<ffi::PyObject>,
}

impl ClassMemo {
    const fn new(resolve: unsafe fn(*mut ffi::PyTypeObject) -> *mut ffi::PyObject) -> Self {
        #[allow(clippy::declare_interior_mutable_const)]
        const EMPTY: MemoEntry = MemoEntry {
            class: AtomicPtr::new(std::ptr::null_mut()),
            class_version: AtomicU32::new(0),
            metaclass_version: AtomicU32::new(0),
            target: AtomicPtr::new(std::ptr::null_mut()),
        };
        Self {
            entries: [EMPTY; CLASS_MEMO_SIZE],
            next_victim: [const { std::sync::atomic::AtomicU8::new(0) }; CLASS_MEMO_SIZE / CLASS_MEMO_WAYS],
            resolve,
        }
    }

    /// The index of the first entry of the set `tp` goes in.
    #[inline]
    fn set(tp: *mut ffi::PyTypeObject) -> usize {
        // (type objects are large and allocated all over the heap: a multiplicative hash of the address)
        let hash = ((tp as usize) >> 4).wrapping_mul(0x9E37_79B9_7F4A_7C15_u64 as usize);
        (hash >> (usize::BITS - CLASS_MEMO_SET_BITS)) * CLASS_MEMO_WAYS
    }

    /// What this memo's `resolve` finds for `tp` as it (and its metaclass) is now -- remembered, or established (and
    /// remembered if it can be): a *new reference*, or null if the prediction doesn't apply (nothing raised).
    ///
    /// # Safety
    ///
    /// `tp` must be a valid type object pointer and the GIL held.
    #[inline]
    unsafe fn get(&self, tp: *mut ffi::PyTypeObject) -> *mut ffi::PyObject {
        let set = Self::set(tp);
        // SAFETY: caller contract; see the type documentation for the validity of `target`
        unsafe {
            let class_version = version_tag(tp);
            let metaclass_version = version_tag(ffi::Py_TYPE(tp.cast::<ffi::PyObject>()));
            if class_version != 0 {
                for entry in &self.entries[set..set + CLASS_MEMO_WAYS] {
                    if entry.class.load(Ordering::Relaxed) == tp
                        && entry.class_version.load(Ordering::Acquire) == class_version
                        && entry.metaclass_version.load(Ordering::Relaxed) == metaclass_version
                    {
                        // The tags vouch for the pointer and nothing has run since they were read: own it now,
                        // before the caller does anything that could.
                        let target = entry.target.load(Ordering::Relaxed);
                        ffi::Py_XINCREF(target);
                        return target;
                    }
                }
            }
            self.miss(tp, set)
        }
    }

    /// The entry of the set at `set` to (re)fill for `tp`: the one about `tp` or never filled if any, else each of
    /// the set in turn. (Entries about other classes are only compared by address, never looked into: the class an
    /// entry was filled for may be gone.)
    fn victim(&self, set: usize, tp: *mut ffi::PyTypeObject) -> &MemoEntry {
        let entries = &self.entries[set..set + CLASS_MEMO_WAYS];
        let reusable = entries.iter().find(|entry| {
            let class = entry.class.load(Ordering::Relaxed);
            class == tp || class.is_null()
        });
        match reusable {
            Some(entry) => entry,
            None => {
                let next_victim = &self.next_victim[set / CLASS_MEMO_WAYS];
                &entries[next_victim.fetch_add(1, Ordering::Relaxed) as usize % CLASS_MEMO_WAYS]
            }
        }
    }

    #[cold]
    unsafe fn miss(&self, tp: *mut ffi::PyTypeObject, set: usize) -> *mut ffi::PyObject {
        // SAFETY: caller contract of `get()`
        unsafe {
            // The lookups of `resolve` -- on the class and on its metaclass -- bracketed by the version tags of both,
            // taken before and compared after (see `TypeVersion`): if either moved, code ran in the middle of them
            // and modified things; whatever they found is neither used nor remembered, and the Python body will look
            // for itself. Likewise, up front, for a class that can't be given a version tag any more.
            let (Some(class), Some(metaclass)) = (
                TypeVersion::open(tp),
                TypeVersion::open(ffi::Py_TYPE(tp.cast::<ffi::PyObject>())),
            ) else {
                return std::ptr::null_mut();
            };
            let target = (self.resolve)(tp);
            let (Some(class_version), Some(metaclass_version)) = (class.close(), metaclass.close()) else {
                return std::ptr::null_mut();
            };
            // Nothing has run since the tags were compared: `target` is what the lookups found, alive. Own it for the
            // caller, then remember it (borrowed) under those tags.
            ffi::Py_XINCREF(target);
            let entry = self.victim(set, tp);
            entry.class_version.store(0, Ordering::Release);
            entry.class.store(tp, Ordering::Relaxed);
            entry.metaclass_version.store(metaclass_version, Ordering::Relaxed);
            entry.target.store(target, Ordering::Relaxed);
            entry.class_version.store(class_version, Ordering::Release);
            target
        }
    }
}

/// What `cls.__pydantic_validator__` evaluates to for the model class `tp`, when that is known from MRO lookups alone
/// (`peek_plain_class_attribute()`: standard class attribute access, no data descriptor of that name on the metaclass)
/// and is a genuine `SchemaValidator`: a borrowed pointer (see `ClassMemo`), else null. `Receiver::ClassValidator`.
///
/// (Only that name is looked up, as the Python body would: a class-namespace key observing lookups sees the same ones.)
unsafe fn resolve_class_validator(tp: *mut ffi::PyTypeObject) -> *mut ffi::PyObject {
    unsafe {
        let found = peek_plain_class_attribute(tp.cast::<ffi::PyObject>(), load(&VALIDATOR_STR));
        if !found.is_null() && ffi::Py_TYPE(found) == load(&SCHEMA_VALIDATOR_TYPE) {
            found
        } else {
            std::ptr::null_mut()
        }
    }
}

/// What `instance.__pydantic_serializer__` evaluates to for the instances of (exactly) the model class `tp` whose
/// `__dict__` has no entry of that name, when that is known from MRO lookups alone -- reading their attributes amounts
/// to `object.__getattribute__()` (`object_getattribute_reads()`), which returns the object of that name found in the
/// MRO when it has no `__get__()` (a `SchemaSerializer` hasn't) and the instance `__dict__` doesn't have the name -- and
/// is a genuine `SchemaSerializer`: a borrowed pointer (see `ClassMemo`), else null. `Receiver::InstanceSerializer`,
/// which checks the instance `__dict__` per call.
unsafe fn resolve_instance_serializer(tp: *mut ffi::PyTypeObject) -> *mut ffi::PyObject {
    unsafe {
        if !MODEL_INSTANCES.object_getattribute_reads(Python::assume_attached(), tp) {
            return std::ptr::null_mut();
        }
        let found = type_lookup(tp, load(&SERIALIZER_STR));
        if !found.is_null() && ffi::Py_TYPE(found) == load(&SCHEMA_SERIALIZER_TYPE) {
            found
        } else {
            std::ptr::null_mut()
        }
    }
}

/// The memos of the two predictions about model classes.
static CLASS_VALIDATORS: ClassMemo = ClassMemo::new(resolve_class_validator);
static INSTANCE_SERIALIZERS: ClassMemo = ClassMemo::new(resolve_instance_serializer);

/// Where the Python body finds the object whose method it calls, from its first positional argument.
#[derive(Clone, Copy)]
enum Receiver {
    /// `cls.__pydantic_validator__` on a class (`model_validate()` & co, classmethods).
    ClassValidator,
    /// `self.__pydantic_serializer__` on a model instance (`model_dump()` & co).
    InstanceSerializer,
    /// `self.validator` on a `TypeAdapter` (an entry of the instance `__dict__`).
    AdapterValidator,
    /// `self.serializer` on a `TypeAdapter`.
    AdapterSerializer,
}

impl Receiver {
    /// The object the Python body would call the method of, when it is known without running anything (see the
    /// module documentation) and is a genuine `SchemaValidator` / `SchemaSerializer` whose methods are the genuine
    /// ones (`GenuineMethods`: not, say, wrappers patched over them on the type, which are to be called then): a new
    /// reference, else null (nothing raised).
    ///
    /// # Safety
    ///
    /// `first` must be a valid object pointer and the GIL held.
    #[inline]
    unsafe fn target(self, first: *mut ffi::PyObject) -> *mut ffi::PyObject {
        unsafe {
            let methods = match self {
                Self::ClassValidator | Self::AdapterValidator => &SCHEMA_VALIDATOR_METHODS,
                Self::InstanceSerializer | Self::AdapterSerializer => &SCHEMA_SERIALIZER_METHODS,
            };
            if !methods.genuine() {
                return std::ptr::null_mut();
            }
            match self {
                Self::ClassValidator => {
                    if ffi::PyType_Check(first) == 0 {
                        return std::ptr::null_mut();
                    }
                    CLASS_VALIDATORS.get(first.cast())
                }
                Self::InstanceSerializer => {
                    // (owned before the instance dictionary is looked at, which can run anything -- replacing the
                    // class attribute included: `object.__getattribute__()` holds its own reference to what it found
                    // in the MRO across that lookup the same way, and returns it then)
                    let found = INSTANCE_SERIALIZERS.get(ffi::Py_TYPE(first));
                    if !found.is_null() && instance_dict_has(first, load(&SERIALIZER_STR)) {
                        ffi::Py_DECREF(found);
                        return std::ptr::null_mut();
                    }
                    found
                }
                Self::AdapterValidator => {
                    adapter_attribute(first, load(&ADAPTER_VALIDATOR_STR), load(&SCHEMA_VALIDATOR_TYPE))
                }
                Self::AdapterSerializer => {
                    adapter_attribute(first, load(&ADAPTER_SERIALIZER_STR), load(&SCHEMA_SERIALIZER_TYPE))
                }
            }
        }
    }
}

/// `getattr(adapter, name)` for a name expected to be an entry of the instance `__dict__` of a plain object,
/// when evaluating it can't run anything -- the attribute access slot of the class is `object`'s and nothing of
/// that name exists in its MRO, so that `object.__getattribute__()` only looks the (string) name up in the
/// instance dictionary -- and it is an instance of exactly `expected_type`: a new reference, else null (nothing
/// raised; a missing attribute is left for the Python body to raise for).
#[inline]
unsafe fn adapter_attribute(
    adapter: *mut ffi::PyObject,
    name: *mut ffi::PyObject,
    expected_type: *mut ffi::PyTypeObject,
) -> *mut ffi::PyObject {
    unsafe {
        let tp = ffi::Py_TYPE(adapter);
        // (`PyObject_GenericGetAttr`, read from `object` rather than taken as the address of the function, which
        // isn't necessarily the same pointer from another shared object)
        let object_getattro = (*std::ptr::addr_of!(ffi::PyBaseObject_Type))
            .tp_getattro
            .map(|f| f as *mut c_void);
        if (*tp).tp_getattro.map(|f| f as *mut c_void) != object_getattro || !type_lookup(tp, name).is_null() {
            return std::ptr::null_mut();
        }
        let found = ffi::PyObject_GetAttr(adapter, name);
        if found.is_null() {
            ffi::PyErr_Clear();
            return std::ptr::null_mut();
        }
        if ffi::Py_TYPE(found) != expected_type {
            ffi::Py_DECREF(found);
            return std::ptr::null_mut();
        }
        found
    }
}

/// Whether the instance `__dict__` of `obj` has (or may have: an error looking it up, cleared) an entry `name`, i.e.
/// whether `object.__getattribute__()` wouldn't get to a plain class attribute of that name. Looked up like it
/// does, without creating instance dictionaries that don't exist unless the class stores attributes as inline
/// values (which changes nothing observable).
///
/// # Safety
///
/// `obj` must be a valid object pointer, `name` an exact string, and the GIL held.
#[inline]
unsafe fn instance_dict_has(obj: *mut ffi::PyObject, name: *mut ffi::PyObject) -> bool {
    unsafe {
        let dict_pointer = _PyObject_GetDictPtr(obj);
        if dict_pointer.is_null() || (*dict_pointer).is_null() {
            return false;
        }
        let dict = *dict_pointer;
        ffi::Py_INCREF(dict);
        let mut item: *mut ffi::PyObject = std::ptr::null_mut();
        let found = ffi::compat::PyDict_GetItemRef(dict, name, &raw mut item);
        ffi::Py_DECREF(dict);
        match found {
            0 => false,
            1 => {
                ffi::Py_DECREF(item);
                true
            }
            _ => {
                ffi::PyErr_Clear();
                true
            }
        }
    }
}

/// The native body of one method: `N` parameters of which the first `P` are positional (passed positionally by
/// every regular call) and the rest keyword-only.
trait Method<const N: usize, const P: usize>: Sized + Sync + 'static {
    /// The registration keyword naming the function.
    const KEY: &'static str;
    /// The parameter names, in signature order.
    const PARAMS: [&'static str; N];
    /// Where the receiver leads.
    const RECEIVER: Receiver;
    /// The static entry of this method.
    fn entry() -> &'static NativeBody<Self, N, P>;
    /// Whether the Python body must run for these (bound) arguments regardless of anything else.
    #[inline]
    fn vetoed(_args: &[*mut ffi::PyObject; N]) -> bool {
        false
    }
    /// The statement of the Python body, on the target `Receiver::target()` found and the bound arguments (null
    /// for missing ones): `Err(Fallback)` -- before having run anything -- if an argument value isn't of a type
    /// converted inline, else the result.
    ///
    /// # Safety
    ///
    /// `target` must be what `RECEIVER` designates, the argument pointers valid (borrowed for the call).
    unsafe fn run(
        py: Python<'_>,
        target: *mut ffi::PyObject,
        args: &[*mut ffi::PyObject; N],
    ) -> Fast<PyResult<*mut ffi::PyObject>>;
}

/// `by_alias is False and by_name is not True` (the condition the validation methods raise a usage error for).
#[inline]
fn by_alias_and_name_unusable(by_alias: *mut ffi::PyObject, by_name: *mut ffi::PyObject) -> bool {
    // SAFETY: pointer comparisons against the singletons
    unsafe { by_alias == ffi::Py_False() && by_name != ffi::Py_True() }
}

/// The registration state of one method (the part of `NativeBody` that doesn't depend on the method).
struct Registration {
    /// The keyword arguments binder over the parameters (created at the first registration).
    binder: OnceLock<KeywordBinder>,
    /// Where the frame of the Python body attributes a warning emitted by the schema method it calls (replaced at
    /// each registration; the previous ones are leaked, references to them may be in use).
    warning_site: AtomicPtr<WarningSite>,
    /// The function object (a strong reference kept forever), null until registered.
    function: AtomicPtr<ffi::PyObject>,
    /// Its `__code__` and `__kwdefaults__` when registered, and a copy of the latter then (strong references kept
    /// forever).
    code: AtomicPtr<ffi::PyObject>,
    kwdefaults: AtomicPtr<ffi::PyObject>,
    original_kwdefaults: AtomicPtr<ffi::PyObject>,
    /// The vectorcall implementation the function had (CPython's, running the code in a new frame).
    original: AtomicPtr<c_void>,
    /// Cleared when the `__kwdefaults__` dictionary gets modified in place; set again by a call finding the
    /// original values there (`kwdefaults_restored()`).
    kwdefaults_intact: AtomicBool,
}

impl Registration {
    const fn new() -> Self {
        Self {
            binder: OnceLock::new(),
            warning_site: AtomicPtr::new(std::ptr::null_mut()),
            function: AtomicPtr::new(std::ptr::null_mut()),
            code: AtomicPtr::new(std::ptr::null_mut()),
            kwdefaults: AtomicPtr::new(std::ptr::null_mut()),
            original_kwdefaults: AtomicPtr::new(std::ptr::null_mut()),
            original: AtomicPtr::new(std::ptr::null_mut()),
            kwdefaults_intact: AtomicBool::new(false),
        }
    }

    /// Give `function` -- which must have the signature described by `params` (the first `positional` positional,
    /// the others keyword-only) and `varkeywords` (whether a `**` parameter follows) -- the vectorcall
    /// implementation `vectorcall`.
    #[allow(clippy::too_many_arguments)]
    fn register(
        &self,
        py: Python<'_>,
        function: &Bound<'_, PyAny>,
        key: &str,
        params: &[&'static str],
        positional: usize,
        varkeywords: bool,
        vectorcall: ffi::vectorcallfunc,
    ) -> PyResult<()> {
        // SAFETY: type checked first; the code object attributes are read through the Python API; the pointers
        // stored are strong references leaked on purpose (or replaced ones released).
        unsafe {
            if ffi::Py_TYPE(function.as_ptr()) != std::ptr::addr_of_mut!(ffi::PyFunction_Type) {
                return Err(unfit(key, "not a plain function"));
            }
            let code = function.getattr("__code__")?;
            let flags: u32 = code.getattr("co_flags")?.extract()?;
            let argcount: usize = code.getattr("co_argcount")?.extract()?;
            let kwonlyargcount: usize = code.getattr("co_kwonlyargcount")?.extract()?;
            let varnames = code.getattr("co_varnames")?.cast_into::<PyTuple>()?;
            // (CO_VARARGS, CO_VARKEYWORDS)
            if flags & 0x04 != 0
                || (flags & 0x08 != 0) != varkeywords
                || argcount != positional
                || kwonlyargcount != params.len() - positional
                || varnames.len() < params.len()
            {
                return Err(unfit(key, "not the expected signature"));
            }
            for (name, param) in varnames.iter().zip(params) {
                if name.cast::<PyString>()? != *param {
                    return Err(unfit(key, "not the expected signature"));
                }
            }
            if !function.getattr("__defaults__")?.is_none() {
                return Err(unfit(key, "unexpected __defaults__"));
            }
            // (`None` -- a null pointer in the function object -- for a function without keyword-only parameters)
            let kwdefaults = function.getattr("__kwdefaults__")?;
            let original_kwdefaults = if kwdefaults.is_none() {
                None
            } else if let Ok(kwdefaults) = kwdefaults.cast_exact::<PyDict>() {
                Some(kwdefaults.copy()?)
            } else {
                return Err(unfit(key, "unexpected __kwdefaults__"));
            };
            // The line such a frame is at while in the schema method: that of the call, the first line of the body
            // having instructions (`co_lines()` starts with the `RESUME` at `co_firstlineno`) -- which the statement
            // making that call is on for the bodies this matters for (the serialization ones, see `WarningSite`).
            let firstlineno: c_int = code.getattr("co_firstlineno")?.extract()?;
            let mut lineno = firstlineno;
            for range in code.call_method0("co_lines")?.try_iter()? {
                let line = range?.get_item(2)?;
                if !line.is_none() {
                    let line: c_int = line.extract()?;
                    if line != firstlineno {
                        lineno = line;
                        break;
                    }
                }
            }
            let warning_site = Box::new(WarningSite {
                filename: code.getattr("co_filename")?.unbind(),
                lineno,
                globals: function.getattr("__globals__")?.cast_into::<PyDict>()?.unbind(),
            });
            let Some(original) = ffi::PyVectorcall_Function(function.as_ptr()) else {
                return Err(unfit(key, "no vectorcall implementation"));
            };
            if original as *mut c_void == vectorcall as *mut c_void {
                // (registered already: a repeated call with the same function)
                return Ok(());
            }
            if original_kwdefaults.is_some()
                && PyDict_Watch(KWDEFAULTS_WATCHER.load(Ordering::Relaxed), kwdefaults.as_ptr()) != 0
            {
                return Err(PyErr::fetch(py));
            }
            self.binder.get_or_init(|| KeywordBinder::new(py, params, positional));
            // A previous registration (a reload of the Python module) leaves its function with the native body,
            // which from now on takes the original path (`applies()` compares with the current registration).
            self.kwdefaults_intact.store(false, Ordering::Relaxed);
            let (kwdefaults, original_kwdefaults) = match original_kwdefaults {
                Some(original) => (kwdefaults.into_ptr(), original.into_ptr()),
                None => (std::ptr::null_mut(), std::ptr::null_mut()),
            };
            for (slot, object) in [
                (&self.function, function.clone().into_ptr()),
                (&self.code, code.into_ptr()),
                (&self.kwdefaults, kwdefaults),
                (&self.original_kwdefaults, original_kwdefaults),
            ] {
                let previous = slot.swap(object, Ordering::Relaxed);
                if !previous.is_null() {
                    ffi::Py_DECREF(previous);
                }
            }
            self.original.store(original as *mut c_void, Ordering::Relaxed);
            self.warning_site.store(Box::into_raw(warning_site), Ordering::Relaxed);
            self.kwdefaults_intact.store(true, Ordering::Release);
            PyFunction_SetVectorcall(function.as_ptr(), vectorcall);
        }
        Ok(())
    }

    /// Where the frame of the Python body attributes a warning emitted by the schema method it calls.
    #[inline]
    fn warning_site(&self) -> Option<&WarningSite> {
        // SAFETY: null or a leaked `Box` (see the field).
        unsafe { load(&self.warning_site).as_ref() }
    }

    /// Whether `function`, being called, is the registered one in its registered state.
    ///
    /// # Safety
    ///
    /// `function` must be a function object.
    #[inline]
    unsafe fn applies(&self, function: *mut ffi::PyObject) -> bool {
        unsafe {
            let f = function.cast::<ffi::PyFunctionObject>();
            function == load(&self.function)
                && (*f).func_code == load(&self.code)
                && (*f).func_defaults.is_null()
                && (*f).func_kwdefaults == load(&self.kwdefaults)
                && (self.kwdefaults_intact.load(Ordering::Relaxed) || self.kwdefaults_restored())
        }
    }

    /// After a modification of the `__kwdefaults__` dictionary: whether it holds exactly the original values again
    /// (compared by identity: no code runs), which is remembered.
    #[cold]
    fn kwdefaults_restored(&self) -> bool {
        // SAFETY: valid dictionaries (strong references held since the registration), string keys, GIL held.
        unsafe {
            let (current, original) = (load(&self.kwdefaults), load(&self.original_kwdefaults));
            if ffi::PyDict_Size(current) != ffi::PyDict_Size(original) {
                return false;
            }
            let mut position: ffi::Py_ssize_t = 0;
            let mut key: *mut ffi::PyObject = std::ptr::null_mut();
            let mut value: *mut ffi::PyObject = std::ptr::null_mut();
            while ffi::PyDict_Next(original, &raw mut position, &raw mut key, &raw mut value) != 0 {
                let mut current_value: *mut ffi::PyObject = std::ptr::null_mut();
                match ffi::compat::PyDict_GetItemRef(current, key, &raw mut current_value) {
                    1 => {
                        ffi::Py_DECREF(current_value);
                        if current_value != value {
                            return false;
                        }
                    }
                    0 => return false,
                    _ => {
                        ffi::PyErr_Clear();
                        return false;
                    }
                }
            }
            self.kwdefaults_intact.store(true, Ordering::Relaxed);
            true
        }
    }

    /// The `__kwdefaults__` watcher callback, for this registration.
    fn kwdefaults_modified(&self, dict: *mut ffi::PyObject) {
        if !dict.is_null() && dict == load(&self.kwdefaults) {
            self.kwdefaults_intact.store(false, Ordering::Relaxed);
        }
    }

    /// The original vectorcall implementation of the function.
    ///
    /// # Safety
    ///
    /// The arguments of a vectorcall of the registered function (this is only reachable through one).
    #[inline]
    unsafe fn original(
        &self,
        function: *mut ffi::PyObject,
        args: *const *mut ffi::PyObject,
        nargsf: usize,
        kwnames: *mut ffi::PyObject,
    ) -> *mut ffi::PyObject {
        unsafe {
            let original: ffi::vectorcallfunc = std::mem::transmute(load(&self.original));
            original(function, args, nargsf, kwnames)
        }
    }
}

/// One method given a native body: its registration and its vectorcall implementation.
struct NativeBody<M, const N: usize, const P: usize> {
    registration: Registration,
    method: PhantomData<M>,
}

/// What crosses into the attached (pyo3) part of a call, see `NativeBody::vectorcall()`.
struct Call<'a> {
    run: &'a dyn Fn(Python<'_>) -> Fast<PyResult<*mut ffi::PyObject>>,
    fell_back: &'a Cell<bool>,
}

/// The attached part of a call (in the shape pyo3's `METH_FASTCALL | METH_KEYWORDS` trampoline expects, `slf`
/// carrying the `Call`): the thread marked attached for pyo3, Rust panics turned into `PanicException`.
unsafe fn attached(
    py: Python<'_>,
    call: *mut ffi::PyObject,
    _args: *const *mut ffi::PyObject,
    _nargs: ffi::Py_ssize_t,
    _kwnames: *mut ffi::PyObject,
) -> PyResult<*mut ffi::PyObject> {
    // SAFETY: `call` points to the `Call` of `NativeBody::vectorcall()`, alive for this call.
    let call = unsafe { &*call.cast::<Call<'_>>() };
    match (call.run)(py) {
        Ok(result) => result,
        Err(Fallback) => {
            call.fell_back.set(true);
            // (no exception set: the trampoline hands the null through)
            Ok(std::ptr::null_mut())
        }
    }
}

impl<M: Method<N, P>, const N: usize, const P: usize> NativeBody<M, N, P> {
    const fn new() -> Self {
        Self {
            registration: Registration::new(),
            method: PhantomData,
        }
    }

    /// Where the frame of the Python body attributes a warning emitted by the schema method it calls.
    #[inline]
    fn warning_site(&self) -> Option<&WarningSite> {
        self.registration.warning_site()
    }

    /// The vectorcall implementation of the function: the native body when it applies (see the module
    /// documentation), else the original implementation.
    unsafe extern "C" fn vectorcall(
        function: *mut ffi::PyObject,
        args: *const *mut ffi::PyObject,
        nargsf: usize,
        kwnames: *mut ffi::PyObject,
    ) -> *mut ffi::PyObject {
        let entry = M::entry();
        // SAFETY: the contract of the vectorcall protocol (valid borrowed argument pointers, `kwnames` null or a
        // tuple of strings, GIL held); `function` is a function object (this is only ever installed on one).
        unsafe {
            let nargs = ffi::PyVectorcall_NARGS(nargsf);
            'native: {
                if nargs as usize != P || !entry.registration.applies(function) {
                    break 'native;
                }
                let mut bound = [std::ptr::null_mut(); N];
                bound[..P].copy_from_slice(std::slice::from_raw_parts(args, P));
                if !kwnames.is_null()
                    && ffi::PyTuple_GET_SIZE(kwnames) != 0
                    && !entry
                        .registration
                        .binder
                        .get()
                        .expect("registered")
                        .bind(&mut bound, args.add(P), kwnames)
                {
                    break 'native;
                }
                if M::vetoed(&bound) {
                    break 'native;
                }
                let target = M::RECEIVER.target(bound[0]);
                if target.is_null() {
                    break 'native;
                }
                let fell_back = Cell::new(false);
                let run = |py: Python<'_>| M::run(py, target, &bound);
                let call = Call {
                    run: &run,
                    fell_back: &fell_back,
                };
                let trampoline =
                    pyo3::impl_::trampoline::get_trampoline_function!(fastcall_cfunction_with_keywords, attached);
                let result = trampoline(std::ptr::addr_of!(call) as *mut ffi::PyObject, args, nargs, kwnames);
                ffi::Py_DECREF(target);
                if !fell_back.get() {
                    return result;
                }
                debug_assert!(result.is_null());
            }
            entry.registration.original(function, args, nargsf, kwnames)
        }
    }
}

#[cold]
fn unfit(key: &str, reason: &str) -> PyErr {
    PyRuntimeError::new_err(format!("cannot use a native body for '{key}': {reason}"))
}

/// The `__kwdefaults__` watcher: a modification of the dictionary of a registered function closes its native body
/// (the Python body reads the defaults from there at each call; the native one has them built in) until a call
/// finds the original values restored. (Events are delivered before the modification takes place.)
unsafe extern "C" fn kwdefaults_modified(
    _event: c_int,
    dict: *mut ffi::PyObject,
    _key: *mut ffi::PyObject,
    _new_value: *mut ffi::PyObject,
) -> c_int {
    for body in BODIES {
        body.registration().kwdefaults_modified(dict);
    }
    0
}

/// The type-erased interface of `NativeBody` for `BODIES`.
trait AnyBody: Sync {
    fn key(&self) -> &'static str;
    fn registration(&self) -> &Registration;
    fn register(&'static self, py: Python<'_>, function: &Bound<'_, PyAny>) -> PyResult<()>;
}

impl<M: Method<N, P>, const N: usize, const P: usize> AnyBody for NativeBody<M, N, P> {
    fn key(&self) -> &'static str {
        M::KEY
    }
    fn registration(&self) -> &Registration {
        &self.registration
    }
    fn register(&'static self, py: Python<'_>, function: &Bound<'_, PyAny>) -> PyResult<()> {
        self.registration
            .register(py, function, M::KEY, &M::PARAMS, P, false, Self::vectorcall)
    }
}

// ---------------------------------------------------------------------------------------------------------------
// The methods.

/// # Safety
///
/// `target` must be a `SchemaValidator`.
#[inline]
unsafe fn validator<'a>(py: Python<'_>, target: *mut ffi::PyObject) -> Borrowed<'a, '_, SchemaValidator> {
    unsafe { Borrowed::from_ptr(py, target).cast_unchecked() }
}

/// # Safety
///
/// `target` must be a `SchemaSerializer`.
#[inline]
unsafe fn serializer<'a>(py: Python<'_>, target: *mut ffi::PyObject) -> Borrowed<'a, '_, SchemaSerializer> {
    unsafe { Borrowed::from_ptr(py, target).cast_unchecked() }
}

// The schema methods, out of line (they are `#[inline(always)]` for their pyo3 / fast-method entries): one copy
// shared by the bodies calling each.

#[allow(clippy::too_many_arguments)]
#[inline(never)]
unsafe fn validate_python(
    py: Python<'_>,
    target: *mut ffi::PyObject,
    input: *mut ffi::PyObject,
    strict: Option<bool>,
    extra: Option<Borrowed<'_, '_, PyString>>,
    from_attributes: Option<bool>,
    context: *mut ffi::PyObject,
    allow_partial: jiter::PartialMode,
    by_alias: Option<bool>,
    by_name: Option<bool>,
) -> PyResult<*mut ffi::PyObject> {
    unsafe {
        validator(py, target)
            .get()
            .validate_python(
                py,
                &object(py, input),
                strict,
                extra.as_deref(),
                from_attributes,
                opt_object(py, context).as_deref(),
                None,
                allow_partial,
                by_alias,
                by_name,
            )
            .map(Py::into_ptr)
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
unsafe fn validate_json(
    py: Python<'_>,
    target: *mut ffi::PyObject,
    input: *mut ffi::PyObject,
    strict: Option<bool>,
    extra: Option<Borrowed<'_, '_, PyString>>,
    context: *mut ffi::PyObject,
    allow_partial: jiter::PartialMode,
    by_alias: Option<bool>,
    by_name: Option<bool>,
) -> PyResult<*mut ffi::PyObject> {
    unsafe {
        validator(py, target)
            .get()
            .validate_json(
                py,
                &object(py, input),
                strict,
                extra.as_deref(),
                opt_object(py, context).as_deref(),
                None,
                allow_partial,
                by_alias,
                by_name,
            )
            .map(Py::into_ptr)
    }
}

/// (`a`: value, mode, include, exclude, by_alias, exclude_unset, exclude_defaults, exclude_none,
/// exclude_computed_fields, round_trip, warnings, fallback, serialize_as_any, polymorphic_serialization, context --
/// `to_python()`'s parameter order)
#[inline(never)]
unsafe fn to_python(
    py: Python<'_>,
    target: *mut ffi::PyObject,
    a: [*mut ffi::PyObject; 15],
    warning_site: Option<&WarningSite>,
) -> Fast<PyResult<*mut ffi::PyObject>> {
    unsafe {
        let mode = ser_mode(py, a[1])?;
        let by_alias = opt_bool(a[4])?;
        let exclude_unset = bool_or(a[5], false)?;
        let exclude_defaults = bool_or(a[6], false)?;
        let exclude_none = bool_or(a[7], false)?;
        let exclude_computed_fields = bool_or(a[8], false)?;
        let round_trip = bool_or(a[9], false)?;
        let warnings_mode = warnings_mode(py, a[10])?;
        let serialize_as_any = bool_or(a[12], false)?;
        let polymorphic_serialization = opt_bool(a[13])?;
        Ok(serializer(py, target)
            .get()
            .to_python_impl(
                py,
                &object(py, a[0]),
                mode,
                opt_object(py, a[2]).map(Borrowed::to_owned),
                opt_object(py, a[3]).map(Borrowed::to_owned),
                by_alias,
                exclude_unset,
                exclude_defaults,
                exclude_none,
                exclude_computed_fields,
                round_trip,
                warnings_mode,
                opt_object(py, a[11]).map(Borrowed::to_owned),
                serialize_as_any,
                polymorphic_serialization,
                opt_object(py, a[14]).map(Borrowed::to_owned),
                warning_site,
            )
            .map(Py::into_ptr))
    }
}

/// (`a`: value, indent, ensure_ascii, include, exclude, by_alias, exclude_unset, exclude_defaults, exclude_none,
/// exclude_computed_fields, round_trip, warnings, fallback, serialize_as_any, polymorphic_serialization, context --
/// `to_json()`'s parameter order; the document as `str` instead of `bytes` if `decode`)
#[inline(never)]
unsafe fn to_json(
    py: Python<'_>,
    target: *mut ffi::PyObject,
    a: [*mut ffi::PyObject; 16],
    warning_site: Option<&WarningSite>,
    decode: bool,
) -> Fast<PyResult<*mut ffi::PyObject>> {
    unsafe {
        let indent = indent(py, a[1])?;
        let ensure_ascii = bool_or(a[2], false)?;
        let by_alias = opt_bool(a[5])?;
        let exclude_unset = bool_or(a[6], false)?;
        let exclude_defaults = bool_or(a[7], false)?;
        let exclude_none = bool_or(a[8], false)?;
        let exclude_computed_fields = bool_or(a[9], false)?;
        let round_trip = bool_or(a[10], false)?;
        let warnings_mode = warnings_mode(py, a[11])?;
        let serialize_as_any = bool_or(a[13], false)?;
        let polymorphic_serialization = opt_bool(a[14])?;
        Ok(serializer(py, target)
            .get()
            .to_json_vec(
                py,
                &object(py, a[0]),
                indent,
                ensure_ascii,
                opt_object(py, a[3]).map(Borrowed::to_owned),
                opt_object(py, a[4]).map(Borrowed::to_owned),
                by_alias,
                exclude_unset,
                exclude_defaults,
                exclude_none,
                exclude_computed_fields,
                round_trip,
                warnings_mode,
                opt_object(py, a[12]).map(Borrowed::to_owned),
                serialize_as_any,
                polymorphic_serialization,
                opt_object(py, a[15]).map(Borrowed::to_owned),
                warning_site,
            )
            .and_then(|json| {
                if decode {
                    // `bytes.decode()`: UTF-8, strict (what `PyUnicode_FromStringAndSize()` decodes with).
                    Bound::from_owned_ptr_or_err(
                        py,
                        ffi::PyUnicode_FromStringAndSize(json.as_ptr().cast(), json.len() as ffi::Py_ssize_t),
                    )
                    .map(Bound::into_ptr)
                } else {
                    Ok(pyo3::types::PyBytes::new(py, &json).into_ptr())
                }
            }))
    }
}

/// ```python
/// @classmethod
/// def model_validate(cls, obj, *, strict=None, extra=None, from_attributes=None, context=None, by_alias=None,
///                    by_name=None):
///     __tracebackhide__ = True
///     if by_alias is False and by_name is not True:
///         raise PydanticUserError(...)
///     return cls.__pydantic_validator__.validate_python(
///         obj, strict=strict, extra=extra, from_attributes=from_attributes, context=context, by_alias=by_alias,
///         by_name=by_name,
///     )
/// ```
struct ModelValidate;
static MODEL_VALIDATE: NativeBody<ModelValidate, 8, 2> = NativeBody::new();
impl Method<8, 2> for ModelValidate {
    const KEY: &'static str = "model_validate";
    const PARAMS: [&'static str; 8] = [
        "cls",
        "obj",
        "strict",
        "extra",
        "from_attributes",
        "context",
        "by_alias",
        "by_name",
    ];
    const RECEIVER: Receiver = Receiver::ClassValidator;
    fn entry() -> &'static NativeBody<Self, 8, 2> {
        &MODEL_VALIDATE
    }
    fn vetoed(a: &[*mut ffi::PyObject; 8]) -> bool {
        by_alias_and_name_unusable(a[6], a[7])
    }
    unsafe fn run(
        py: Python<'_>,
        target: *mut ffi::PyObject,
        a: &[*mut ffi::PyObject; 8],
    ) -> Fast<PyResult<*mut ffi::PyObject>> {
        unsafe {
            let (strict, extra, from_attributes) = (opt_bool(a[2])?, opt_str(py, a[3])?, opt_bool(a[4])?);
            let (by_alias, by_name) = (opt_bool(a[6])?, opt_bool(a[7])?);
            let allow_partial = jiter::PartialMode::Off;
            Ok(validate_python(
                py,
                target,
                a[1],
                strict,
                extra,
                from_attributes,
                a[5],
                allow_partial,
                by_alias,
                by_name,
            ))
        }
    }
}

/// ```python
/// @classmethod
/// def model_validate_json(cls, json_data, *, strict=None, extra=None, context=None, by_alias=None, by_name=None):
///     __tracebackhide__ = True
///     if by_alias is False and by_name is not True:
///         raise PydanticUserError(...)
///     return cls.__pydantic_validator__.validate_json(
///         json_data, strict=strict, extra=extra, context=context, by_alias=by_alias, by_name=by_name
///     )
/// ```
struct ModelValidateJson;
static MODEL_VALIDATE_JSON: NativeBody<ModelValidateJson, 7, 2> = NativeBody::new();
impl Method<7, 2> for ModelValidateJson {
    const KEY: &'static str = "model_validate_json";
    const PARAMS: [&'static str; 7] = ["cls", "json_data", "strict", "extra", "context", "by_alias", "by_name"];
    const RECEIVER: Receiver = Receiver::ClassValidator;
    fn entry() -> &'static NativeBody<Self, 7, 2> {
        &MODEL_VALIDATE_JSON
    }
    fn vetoed(a: &[*mut ffi::PyObject; 7]) -> bool {
        by_alias_and_name_unusable(a[5], a[6])
    }
    unsafe fn run(
        py: Python<'_>,
        target: *mut ffi::PyObject,
        a: &[*mut ffi::PyObject; 7],
    ) -> Fast<PyResult<*mut ffi::PyObject>> {
        unsafe {
            let (strict, extra) = (opt_bool(a[2])?, opt_str(py, a[3])?);
            let (by_alias, by_name) = (opt_bool(a[5])?, opt_bool(a[6])?);
            let allow_partial = jiter::PartialMode::Off;
            Ok(validate_json(
                py,
                target,
                a[1],
                strict,
                extra,
                a[4],
                allow_partial,
                by_alias,
                by_name,
            ))
        }
    }
}

/// ```python
/// def model_dump(self, *, mode='python', include=None, exclude=None, context=None, by_alias=None,
///                exclude_unset=False, exclude_defaults=False, exclude_none=False, exclude_computed_fields=False,
///                round_trip=False, warnings=True, fallback=None, serialize_as_any=False,
///                polymorphic_serialization=None):
///     return self.__pydantic_serializer__.to_python(self, mode=mode, by_alias=by_alias, include=include, ...)
/// ```
struct ModelDump;
static MODEL_DUMP: NativeBody<ModelDump, 15, 1> = NativeBody::new();
impl Method<15, 1> for ModelDump {
    const KEY: &'static str = "model_dump";
    const PARAMS: [&'static str; 15] = [
        "self",
        "mode",
        "include",
        "exclude",
        "context",
        "by_alias",
        "exclude_unset",
        "exclude_defaults",
        "exclude_none",
        "exclude_computed_fields",
        "round_trip",
        "warnings",
        "fallback",
        "serialize_as_any",
        "polymorphic_serialization",
    ];
    const RECEIVER: Receiver = Receiver::InstanceSerializer;
    fn entry() -> &'static NativeBody<Self, 15, 1> {
        &MODEL_DUMP
    }
    unsafe fn run(
        py: Python<'_>,
        target: *mut ffi::PyObject,
        a: &[*mut ffi::PyObject; 15],
    ) -> Fast<PyResult<*mut ffi::PyObject>> {
        // (`context` comes 4th here, last in `to_python()`)
        let a = [
            a[0], a[1], a[2], a[3], a[5], a[6], a[7], a[8], a[9], a[10], a[11], a[12], a[13], a[14], a[4],
        ];
        unsafe { to_python(py, target, a, Self::entry().warning_site()) }
    }
}

/// ```python
/// def model_dump_json(self, *, indent=None, ensure_ascii=False, include=None, exclude=None, context=None,
///                     by_alias=None, exclude_unset=False, exclude_defaults=False, exclude_none=False,
///                     exclude_computed_fields=False, round_trip=False, warnings=True, fallback=None,
///                     serialize_as_any=False, polymorphic_serialization=None):
///     return self.__pydantic_serializer__.to_json(self, indent=indent, ensure_ascii=ensure_ascii, ...).decode()
/// ```
struct ModelDumpJson;
static MODEL_DUMP_JSON: NativeBody<ModelDumpJson, 16, 1> = NativeBody::new();
impl Method<16, 1> for ModelDumpJson {
    const KEY: &'static str = "model_dump_json";
    const PARAMS: [&'static str; 16] = [
        "self",
        "indent",
        "ensure_ascii",
        "include",
        "exclude",
        "context",
        "by_alias",
        "exclude_unset",
        "exclude_defaults",
        "exclude_none",
        "exclude_computed_fields",
        "round_trip",
        "warnings",
        "fallback",
        "serialize_as_any",
        "polymorphic_serialization",
    ];
    const RECEIVER: Receiver = Receiver::InstanceSerializer;
    fn entry() -> &'static NativeBody<Self, 16, 1> {
        &MODEL_DUMP_JSON
    }
    unsafe fn run(
        py: Python<'_>,
        target: *mut ffi::PyObject,
        a: &[*mut ffi::PyObject; 16],
    ) -> Fast<PyResult<*mut ffi::PyObject>> {
        // (`context` comes 5th here, last in `to_json()`)
        let a = [
            a[0], a[1], a[2], a[3], a[4], a[6], a[7], a[8], a[9], a[10], a[11], a[12], a[13], a[14], a[15], a[5],
        ];
        unsafe { to_json(py, target, a, Self::entry().warning_site(), true) }
    }
}

/// ```python
/// def validate_python(self, object, /, *, strict=None, extra=None, from_attributes=None, context=None,
///                     experimental_allow_partial=False, by_alias=None, by_name=None):
///     if by_alias is False and by_name is not True:
///         raise PydanticUserError(...)
///     return self.validator.validate_python(object, strict=strict, extra=extra, from_attributes=from_attributes,
///         context=context, allow_partial=experimental_allow_partial, by_alias=by_alias, by_name=by_name)
/// ```
struct AdapterValidatePython;
static ADAPTER_VALIDATE_PYTHON: NativeBody<AdapterValidatePython, 9, 2> = NativeBody::new();
impl Method<9, 2> for AdapterValidatePython {
    const KEY: &'static str = "type_adapter_validate_python";
    const PARAMS: [&'static str; 9] = [
        "self",
        "object",
        "strict",
        "extra",
        "from_attributes",
        "context",
        "experimental_allow_partial",
        "by_alias",
        "by_name",
    ];
    const RECEIVER: Receiver = Receiver::AdapterValidator;
    fn entry() -> &'static NativeBody<Self, 9, 2> {
        &ADAPTER_VALIDATE_PYTHON
    }
    fn vetoed(a: &[*mut ffi::PyObject; 9]) -> bool {
        by_alias_and_name_unusable(a[7], a[8])
    }
    unsafe fn run(
        py: Python<'_>,
        target: *mut ffi::PyObject,
        a: &[*mut ffi::PyObject; 9],
    ) -> Fast<PyResult<*mut ffi::PyObject>> {
        unsafe {
            let (strict, extra, from_attributes) = (opt_bool(a[2])?, opt_str(py, a[3])?, opt_bool(a[4])?);
            let (allow_partial, by_alias, by_name) = (partial_mode(py, a[6])?, opt_bool(a[7])?, opt_bool(a[8])?);
            Ok(validate_python(
                py,
                target,
                a[1],
                strict,
                extra,
                from_attributes,
                a[5],
                allow_partial,
                by_alias,
                by_name,
            ))
        }
    }
}

/// ```python
/// def validate_json(self, data, /, *, strict=None, extra=None, context=None, experimental_allow_partial=False,
///                   by_alias=None, by_name=None):
///     if by_alias is False and by_name is not True:
///         raise PydanticUserError(...)
///     return self.validator.validate_json(data, strict=strict, extra=extra, context=context,
///         allow_partial=experimental_allow_partial, by_alias=by_alias, by_name=by_name)
/// ```
struct AdapterValidateJson;
static ADAPTER_VALIDATE_JSON: NativeBody<AdapterValidateJson, 8, 2> = NativeBody::new();
impl Method<8, 2> for AdapterValidateJson {
    const KEY: &'static str = "type_adapter_validate_json";
    const PARAMS: [&'static str; 8] = [
        "self",
        "data",
        "strict",
        "extra",
        "context",
        "experimental_allow_partial",
        "by_alias",
        "by_name",
    ];
    const RECEIVER: Receiver = Receiver::AdapterValidator;
    fn entry() -> &'static NativeBody<Self, 8, 2> {
        &ADAPTER_VALIDATE_JSON
    }
    fn vetoed(a: &[*mut ffi::PyObject; 8]) -> bool {
        by_alias_and_name_unusable(a[6], a[7])
    }
    unsafe fn run(
        py: Python<'_>,
        target: *mut ffi::PyObject,
        a: &[*mut ffi::PyObject; 8],
    ) -> Fast<PyResult<*mut ffi::PyObject>> {
        unsafe {
            let (strict, extra) = (opt_bool(a[2])?, opt_str(py, a[3])?);
            let (allow_partial, by_alias, by_name) = (partial_mode(py, a[5])?, opt_bool(a[6])?, opt_bool(a[7])?);
            Ok(validate_json(
                py,
                target,
                a[1],
                strict,
                extra,
                a[4],
                allow_partial,
                by_alias,
                by_name,
            ))
        }
    }
}

/// ```python
/// def dump_python(self, instance, /, *, mode='python', include=None, exclude=None, by_alias=None,
///                 exclude_unset=False, exclude_defaults=False, exclude_none=False, exclude_computed_fields=False,
///                 round_trip=False, warnings=True, fallback=None, serialize_as_any=False,
///                 polymorphic_serialization=None, context=None):
///     return self.serializer.to_python(instance, mode=mode, by_alias=by_alias, include=include, ...)
/// ```
struct AdapterDumpPython;
static ADAPTER_DUMP_PYTHON: NativeBody<AdapterDumpPython, 16, 2> = NativeBody::new();
impl Method<16, 2> for AdapterDumpPython {
    const KEY: &'static str = "type_adapter_dump_python";
    const PARAMS: [&'static str; 16] = [
        "self",
        "instance",
        "mode",
        "include",
        "exclude",
        "by_alias",
        "exclude_unset",
        "exclude_defaults",
        "exclude_none",
        "exclude_computed_fields",
        "round_trip",
        "warnings",
        "fallback",
        "serialize_as_any",
        "polymorphic_serialization",
        "context",
    ];
    const RECEIVER: Receiver = Receiver::AdapterSerializer;
    fn entry() -> &'static NativeBody<Self, 16, 2> {
        &ADAPTER_DUMP_PYTHON
    }
    unsafe fn run(
        py: Python<'_>,
        target: *mut ffi::PyObject,
        a: &[*mut ffi::PyObject; 16],
    ) -> Fast<PyResult<*mut ffi::PyObject>> {
        // (minus `self`: `to_python()`'s parameters in order)
        let a = [
            a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], a[9], a[10], a[11], a[12], a[13], a[14], a[15],
        ];
        unsafe { to_python(py, target, a, Self::entry().warning_site()) }
    }
}

/// ```python
/// def dump_json(self, instance, /, *, indent=None, ensure_ascii=False, include=None, exclude=None, by_alias=None,
///               exclude_unset=False, exclude_defaults=False, exclude_none=False, exclude_computed_fields=False,
///               round_trip=False, warnings=True, fallback=None, serialize_as_any=False,
///               polymorphic_serialization=None, context=None):
///     return self.serializer.to_json(instance, indent=indent, ensure_ascii=ensure_ascii, include=include, ...)
/// ```
struct AdapterDumpJson;
static ADAPTER_DUMP_JSON: NativeBody<AdapterDumpJson, 17, 2> = NativeBody::new();
impl Method<17, 2> for AdapterDumpJson {
    const KEY: &'static str = "type_adapter_dump_json";
    const PARAMS: [&'static str; 17] = [
        "self",
        "instance",
        "indent",
        "ensure_ascii",
        "include",
        "exclude",
        "by_alias",
        "exclude_unset",
        "exclude_defaults",
        "exclude_none",
        "exclude_computed_fields",
        "round_trip",
        "warnings",
        "fallback",
        "serialize_as_any",
        "polymorphic_serialization",
        "context",
    ];
    const RECEIVER: Receiver = Receiver::AdapterSerializer;
    fn entry() -> &'static NativeBody<Self, 17, 2> {
        &ADAPTER_DUMP_JSON
    }
    unsafe fn run(
        py: Python<'_>,
        target: *mut ffi::PyObject,
        a: &[*mut ffi::PyObject; 17],
    ) -> Fast<PyResult<*mut ffi::PyObject>> {
        // (minus `self`: `to_json()`'s parameters in order)
        let a = [
            a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], a[9], a[10], a[11], a[12], a[13], a[14], a[15], a[16],
        ];
        unsafe { to_json(py, target, a, Self::entry().warning_site(), false) }
    }
}

/// ```python
/// def __init__(self, /, **data: Any) -> None:
///     __tracebackhide__ = True
///     validated_self = self.__pydantic_validator__.validate_python(data, self_instance=self)
///     if self is not validated_self:
///         warnings.warn(<not-self message>, stacklevel=2)
/// ```
/// `BaseModel.__init__` when called as a function -- typically `super().__init__(**data)` from the `__init__()`
/// of a subclass, or the class instantiation protocol when the class vectorcall lane of `model_class_call`
/// doesn't apply -- through `model_class_call::base_model_init()`, what that lane runs (which needs its own
/// registration to have happened): `data` built from the keyword arguments, the Rust `validate_python`, the
/// warning against the calling frame.
struct BaseModelInit {
    registration: Registration,
}
static BASE_MODEL_INIT: BaseModelInit = BaseModelInit {
    registration: Registration::new(),
};

impl BaseModelInit {
    unsafe extern "C" fn vectorcall(
        function: *mut ffi::PyObject,
        args: *const *mut ffi::PyObject,
        nargsf: usize,
        kwnames: *mut ffi::PyObject,
    ) -> *mut ffi::PyObject {
        let registration = &BASE_MODEL_INIT.registration;
        // SAFETY: the contract of the vectorcall protocol; `function` is a function object.
        unsafe {
            'native: {
                if ffi::PyVectorcall_NARGS(nargsf) != 1
                    || !registration.applies(function)
                    || !crate::model_class_call::base_model_init_registered()
                {
                    break 'native;
                }
                let obj = *args;
                // `self.__pydantic_validator__`: the class attribute, read through the instance
                let validator =
                    MODEL_INSTANCES.peek_class_attribute(Python::assume_attached(), obj, load(&VALIDATOR_STR));
                if validator.is_null() {
                    break 'native;
                }
                if ffi::Py_TYPE(validator) != load(&SCHEMA_VALIDATOR_TYPE) || !SCHEMA_VALIDATOR_METHODS.genuine() {
                    // (not the genuine `SchemaValidator`, or its `validate_python` isn't the genuine method: to be
                    // looked up and called, as the Python body does)
                    ffi::Py_DECREF(validator);
                    break 'native;
                }
                let kwnames = if !kwnames.is_null() && ffi::PyTuple_GET_SIZE(kwnames) == 0 {
                    std::ptr::null_mut()
                } else {
                    kwnames
                };
                let result = crate::model_class_call::base_model_init(obj, validator, args.add(1), kwnames);
                ffi::Py_DECREF(validator);
                if result != 0 {
                    return std::ptr::null_mut();
                }
                let none = ffi::Py_None();
                ffi::Py_INCREF(none);
                return none;
            }
            registration.original(function, args, nargsf, kwnames)
        }
    }
}

impl AnyBody for BaseModelInit {
    fn key(&self) -> &'static str {
        "base_model_init"
    }
    fn registration(&self) -> &Registration {
        &self.registration
    }
    fn register(&'static self, py: Python<'_>, function: &Bound<'_, PyAny>) -> PyResult<()> {
        self.registration
            .register(py, function, self.key(), &["self"], 1, true, Self::vectorcall)
    }
}

/// The methods a native body exists for.
static BODIES: [&'static dyn AnyBody; 9] = [
    &MODEL_VALIDATE,
    &MODEL_VALIDATE_JSON,
    &MODEL_DUMP,
    &MODEL_DUMP_JSON,
    &ADAPTER_VALIDATE_PYTHON,
    &ADAPTER_VALIDATE_JSON,
    &ADAPTER_DUMP_PYTHON,
    &ADAPTER_DUMP_JSON,
    &BASE_MODEL_INIT,
];

/// `_use_native_method_bodies(**functions)`: give the functions (among `model_validate`, `model_validate_json`,
/// `model_dump`, `model_dump_json`, `type_adapter_validate_python`, `type_adapter_validate_json`,
/// `type_adapter_dump_python`, `type_adapter_dump_json`, `base_model_init`: the plain functions, i.e. `__func__`
/// of the classmethods)
/// their native body, see the module documentation. Raises `RuntimeError` for a function whose signature isn't the
/// expected one, `TypeError` for an unknown name.
#[pyfunction]
#[pyo3(signature = (**functions))]
pub fn _use_native_method_bodies(py: Python<'_>, functions: Option<&Bound<'_, PyDict>>) -> PyResult<()> {
    init_statics(py)?;
    let Some(functions) = functions else {
        return Ok(());
    };
    'functions: for (key, function) in functions.iter() {
        let key = key.cast::<PyString>()?;
        let key = key.to_str()?;
        for body in BODIES {
            if key == body.key() {
                body.register(py, &function)?;
                continue 'functions;
            }
        }
        return Err(pyo3::exceptions::PyTypeError::new_err(format!(
            "_use_native_method_bodies() got an unexpected keyword argument '{key}'"
        )));
    }
    Ok(())
}

/// Create the objects / record the pointers this module relies on (idempotent).
fn init_statics(py: Python<'_>) -> PyResult<()> {
    // SAFETY: creating (and leaking) interned strings; borrowing the type objects of this module's classes.
    unsafe {
        for (string, value) in [
            (&VALIDATOR_STR, c"__pydantic_validator__"),
            (&SERIALIZER_STR, c"__pydantic_serializer__"),
            (&ADAPTER_VALIDATOR_STR, c"validator"),
            (&ADAPTER_SERIALIZER_STR, c"serializer"),
        ] {
            if load(string).is_null() {
                let s = ffi::PyUnicode_InternFromString(value.as_ptr());
                if s.is_null() {
                    return Err(PyErr::fetch(py));
                }
                string.store(s, Ordering::Relaxed);
            }
        }
        SCHEMA_VALIDATOR_TYPE.store(SchemaValidator::type_object_raw(py), Ordering::Relaxed);
        SCHEMA_SERIALIZER_TYPE.store(SchemaSerializer::type_object_raw(py), Ordering::Relaxed);
        if KWDEFAULTS_WATCHER.load(Ordering::Relaxed) < 0 {
            let id = PyDict_AddWatcher(kwdefaults_modified);
            if id < 0 {
                return Err(PyErr::fetch(py));
            }
            KWDEFAULTS_WATCHER.store(id, Ordering::Relaxed);
        }
    }
    Ok(())
}
