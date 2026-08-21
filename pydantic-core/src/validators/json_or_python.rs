use std::sync::Arc;

use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::definitions::DefinitionsBuilder;
use crate::errors::ValResult;
use crate::input::Input;
use crate::tools::SchemaDict;

use super::{BuildValidator, CombinedValidator, InputType, ValidationState, Validator, build_validator};

#[derive(Debug)]
pub struct JsonOrPython {
    json: Arc<CombinedValidator>,
    python: Arc<CombinedValidator>,
    name: String,
}

impl BuildValidator for JsonOrPython {
    const EXPECTED_TYPE: &'static str = "json-or-python";

    fn build(
        schema: &Bound<'_, PyDict>,
        config: Option<&Bound<'_, PyDict>>,
        definitions: &mut DefinitionsBuilder<Arc<CombinedValidator>>,
    ) -> PyResult<Arc<CombinedValidator>> {
        let py = schema.py();
        let json_schema = schema.get_as_req(intern!(py, "json_schema"))?;
        let python_schema = schema.get_as_req(intern!(py, "python_schema"))?;

        let json = build_validator(&json_schema, config, definitions)?;
        let python = build_validator(&python_schema, config, definitions)?;

        let name = format!(
            "{}[json={},python={}]",
            Self::EXPECTED_TYPE,
            json.get_name(),
            python.get_name(),
        );
        Ok(CombinedValidator::JsonOrPython(Self { json, python, name }).into())
    }
}

impl_py_gc_traverse!(JsonOrPython { json, python });

impl Validator for JsonOrPython {
    fn validate<'py>(
        &self,
        py: Python<'py>,
        input: &(impl Input<'py> + ?Sized),
        state: &mut ValidationState<'_, 'py>,
    ) -> ValResult<Py<PyAny>> {
        match state.extra().input_type {
            InputType::Python => self.python.validate(py, input, state),
            _ => self.json.validate(py, input, state),
        }
    }

    fn is_inert(&self, visit: &mut super::InertVisit) -> bool {
        self.json.is_inert(visit) && self.python.is_inert(visit)
    }

    fn may_quick_reject(&self) -> bool {
        self.json.may_quick_reject() || self.python.may_quick_reject()
    }

    fn quick_reject<'py>(&self, input: &(impl Input<'py> + ?Sized), state: &mut ValidationState<'_, 'py>) -> bool {
        match state.extra().input_type {
            InputType::Python => self.python.quick_reject(input, state),
            _ => self.json.quick_reject(input, state),
        }
    }

    fn adds_fields_set(&self) -> bool {
        self.json.adds_fields_set() || self.python.adds_fields_set()
    }

    fn get_name(&self) -> &str {
        &self.name
    }
}
