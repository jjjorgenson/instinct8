//! Python bindings for SFHM.
//!
//! Provides a Python interface to the Rust SFHM implementation
//! for use in the evaluation framework.

use pyo3::prelude::*;
use pyo3::types::PyDict;
use sfhm_core::{MemoryConfig, MemoryManager, Role, Turn};
use std::collections::HashMap;

/// Python wrapper for MemoryManager.
#[pyclass(name = "SFHMMemoryManager")]
struct PySFHMMemoryManager {
    inner: MemoryManager,
}

#[pymethods]
impl PySFHMMemoryManager {
    /// Create a new SFHM Memory Manager.
    #[new]
    #[pyo3(signature = (context_window=128000, auto_compress=true))]
    fn new(context_window: usize, auto_compress: bool) -> Self {
        let config = MemoryConfig {
            context_window,
            auto_compress,
            ..Default::default()
        };
        Self {
            inner: MemoryManager::new(config),
        }
    }

    /// Initialize with goal and constraints.
    fn initialize(&mut self, goal: &str, constraints: Vec<String>) {
        self.inner.initialize(goal, constraints);
    }

    /// Ingest a conversation turn.
    #[pyo3(signature = (turn_dict))]
    fn ingest_turn(&mut self, turn_dict: &Bound<'_, PyDict>) -> PyResult<()> {
        let id = turn_dict
            .get_item("id")?
            .map(|v| v.extract::<u64>())
            .transpose()?
            .unwrap_or(0);

        let role_str = turn_dict
            .get_item("role")?
            .map(|v| v.extract::<String>())
            .transpose()?
            .unwrap_or_else(|| "user".to_string());

        let role = match role_str.as_str() {
            "assistant" => Role::Assistant,
            "system" => Role::System,
            "tool" => Role::Tool,
            _ => Role::User,
        };

        let content = turn_dict
            .get_item("content")?
            .map(|v| v.extract::<String>())
            .transpose()?
            .unwrap_or_default();

        self.inner.ingest_turn(Turn {
            id,
            role,
            content,
            ..Default::default()
        });

        Ok(())
    }

    /// Build context string for LLM.
    #[pyo3(signature = (query=None))]
    fn build_context(&self, query: Option<&str>) -> PyResult<String> {
        self.inner
            .build_context(query)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(e.to_string()))
    }

    /// Get total token usage.
    fn get_total_tokens(&self) -> usize {
        self.inner.get_total_tokens()
    }

    /// Compress to target utilization.
    #[pyo3(signature = (target=None))]
    fn compress(&mut self, target: Option<f64>) -> usize {
        self.inner.compress(target)
    }

    /// Get memory statistics as a dictionary.
    fn get_stats(&self) -> PyResult<HashMap<String, PyObject>> {
        let stats = self.inner.get_stats();

        Python::with_gil(|py| {
            let mut result = HashMap::new();

            result.insert("total_tokens".to_string(), stats.total_tokens.into_py(py));
            result.insert("budget_tokens".to_string(), stats.budget_tokens.into_py(py));
            result.insert("utilization".to_string(), stats.utilization.into_py(py));
            result.insert(
                "compression_count".to_string(),
                stats.compression_count.into_py(py),
            );
            result.insert(
                "salience_extractions".to_string(),
                stats.salience_extractions.into_py(py),
            );

            // Layer stats
            let layer_dict = PyDict::new_bound(py);
            for (name, layer_stats) in &stats.layer_stats {
                let stats_dict = PyDict::new_bound(py);
                stats_dict.set_item("tokens", layer_stats.tokens)?;
                stats_dict.set_item("budget", layer_stats.budget)?;
                stats_dict.set_item("utilization", layer_stats.utilization)?;
                stats_dict.set_item("items", layer_stats.items)?;
                layer_dict.set_item(name.clone(), stats_dict)?;
            }
            result.insert("layer_stats".to_string(), layer_dict.into_py(py));

            Ok(result)
        })
    }

    /// Reset all layers.
    fn reset(&mut self) {
        self.inner.reset();
    }

    /// Convert state to JSON string.
    fn to_json(&self) -> String {
        serde_json::to_string_pretty(&self.inner.to_json()).unwrap_or_default()
    }
}

/// Python module for SFHM.
#[pymodule]
fn sfhm_py(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PySFHMMemoryManager>()?;

    // Add version info
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_py_manager() {
        let mut manager = PySFHMMemoryManager::new(128000, true);
        manager.initialize("Test goal", vec!["Constraint".to_string()]);
        assert!(manager.get_total_tokens() > 0);
    }
}
