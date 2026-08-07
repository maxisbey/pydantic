//! `core_schema._dict_not_none(**kwargs)` implemented as a raw `METH_FASTCALL | METH_KEYWORDS`
//! function: the keyword arguments are read directly from the arguments array of the call,
//! without materializing the `kwargs` dict (which is where most of the time is spent in the
//! pure Python version, used as a fallback on other Python implementations).
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::PyModule;

/// `{k: v for k, v in kwargs.items() if v is not None}`
unsafe extern "C" fn dict_not_none_fastcall(
    _self: *mut ffi::PyObject,
    args: *const *mut ffi::PyObject,
    nargs: ffi::Py_ssize_t,
    kwnames: *mut ffi::PyObject,
) -> *mut ffi::PyObject {
    unsafe {
        if nargs != 0 {
            ffi::PyErr_SetString(
                ffi::PyExc_TypeError,
                c"_dict_not_none() takes 0 positional arguments".as_ptr(),
            );
            return std::ptr::null_mut();
        }
        let dict = ffi::PyDict_New();
        if dict.is_null() || kwnames.is_null() {
            return dict;
        }
        let none = ffi::Py_None();
        // keyword argument `i` is named `kwnames[i]`, with the value at `args[nargs + i]` (nargs is 0):
        for i in 0..ffi::PyTuple_GET_SIZE(kwnames) {
            let value = *args.offset(i);
            if value != none {
                let key = ffi::PyTuple_GET_ITEM(kwnames, i);
                if ffi::PyDict_SetItem(dict, key, value) < 0 {
                    ffi::Py_DECREF(dict);
                    return std::ptr::null_mut();
                }
            }
        }
        dict
    }
}

struct SyncMethodDef(ffi::PyMethodDef);

// SAFETY: the method definition is immutable and only points to static data.
unsafe impl Sync for SyncMethodDef {}

static DICT_NOT_NONE_DEF: SyncMethodDef = SyncMethodDef(ffi::PyMethodDef {
    ml_name: c"_dict_not_none".as_ptr(),
    ml_meth: ffi::PyMethodDefPointer {
        PyCFunctionFastWithKeywords: dict_not_none_fastcall,
    },
    ml_flags: ffi::METH_FASTCALL | ffi::METH_KEYWORDS,
    ml_doc: c"_dict_not_none(**kwargs)\n--\n\nReturn the keyword arguments whose value is not None as a dict.".as_ptr(),
});

/// Create the `_dict_not_none` built-in function object, to be added to the module.
pub fn make_dict_not_none<'py>(module: &Bound<'py, PyModule>) -> PyResult<Bound<'py, PyAny>> {
    let py = module.py();
    let module_name = module.name()?;
    // SAFETY: `DICT_NOT_NONE_DEF` is a valid method definition living forever, `PyCMethod_New`
    // returns a new reference or null with an exception set.
    unsafe {
        Bound::from_owned_ptr_or_err(
            py,
            ffi::PyCMethod_New(
                std::ptr::addr_of!(DICT_NOT_NONE_DEF.0).cast_mut(),
                std::ptr::null_mut(),
                module_name.as_ptr(),
                std::ptr::null_mut(),
            ),
        )
    }
}
