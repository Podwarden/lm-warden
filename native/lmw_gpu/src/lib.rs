//! lmw_gpu: LM Warden's NVML GPU probe.
//!
//! Replaces the nvidia-smi shell-outs and text parsers in
//! `app/system/gpu.py` with direct NVML calls. Python sees one function,
//! `snapshot()`, returning plain dicts whose keys are the `GpuLive` /
//! `GpuComputeApp` / `GpuTopology` field names; `app/system/gpu_nvml.py`
//! turns them into the dataclasses. NVML is loaded at runtime
//! (`libnvidia-ml.so.1`), so the module imports on a machine with no NVIDIA
//! driver and only `snapshot()` fails there, with `NvmlUnavailable`.

pub mod model;
pub mod probe;
pub mod session;

#[cfg(feature = "python")]
mod python {
    use pyo3::create_exception;
    use pyo3::exceptions::PyException;
    use pyo3::prelude::*;
    use pyo3::types::{PyDict, PyList};

    use crate::model::{Snapshot, Throttle};
    use crate::session::{NvmlSession, ProbeFailure};

    create_exception!(
        lmw_gpu,
        NvmlUnavailable,
        PyException,
        "NVML could not be loaded or initialised (no driver, no libnvidia-ml, or no permission)."
    );
    create_exception!(
        lmw_gpu,
        NvmlProbeError,
        PyException,
        "NVML is loaded but the device list could not be read."
    );

    static SESSION: NvmlSession = NvmlSession::new();

    fn throttle_dict<'py>(py: Python<'py>, t: &Throttle) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("mask", t.mask)?;
        d.set_item("sw_thermal", t.sw_thermal)?;
        d.set_item("hw_thermal", t.hw_thermal)?;
        d.set_item("sw_power_cap", t.sw_power_cap)?;
        d.set_item("hw_slowdown", t.hw_slowdown)?;
        d.set_item("hw_power_brake", t.hw_power_brake)?;
        d.set_item("idle", t.idle)?;
        Ok(d)
    }

    fn to_py<'py>(py: Python<'py>, s: &Snapshot) -> PyResult<Bound<'py, PyDict>> {
        let gpus = PyList::empty(py);
        for g in &s.gpus {
            let d = PyDict::new(py);
            d.set_item("index", g.index)?;
            d.set_item("uuid", &g.uuid)?;
            d.set_item("name", &g.name)?;
            d.set_item("memory_total_mib", g.memory_total_mib)?;
            d.set_item("memory_used_mib", g.memory_used_mib)?;
            d.set_item("memory_free_mib", g.memory_free_mib)?;
            d.set_item("utilization_pct", g.utilization_pct)?;
            d.set_item("compute_cap", g.compute_cap)?;
            d.set_item("bus_id", g.bus_id.as_deref())?;
            d.set_item("temperature_c", g.temperature_c)?;
            d.set_item("fan_pct", g.fan_pct)?;
            d.set_item("power_w", g.power_w)?;
            d.set_item("power_limit_w", g.power_limit_w)?;
            d.set_item("ecc_enabled", g.ecc_enabled)?;
            d.set_item("pstate", g.pstate.as_deref())?;
            d.set_item("sm_clock_mhz", g.sm_clock_mhz)?;
            d.set_item("sm_clock_max_mhz", g.sm_clock_max_mhz)?;
            d.set_item("mem_clock_mhz", g.mem_clock_mhz)?;
            d.set_item("mem_clock_max_mhz", g.mem_clock_max_mhz)?;
            d.set_item("pcie_gen_current", g.pcie_gen_current)?;
            d.set_item("pcie_gen_max", g.pcie_gen_max)?;
            d.set_item("pcie_width_current", g.pcie_width_current)?;
            d.set_item("pcie_width_max", g.pcie_width_max)?;
            d.set_item("pcie_gen_gpu_max", g.pcie_gen_gpu_max)?;
            d.set_item("temp_slowdown_c", g.temp_slowdown_c)?;
            d.set_item("temp_shutdown_c", g.temp_shutdown_c)?;
            d.set_item("temp_max_operating_c", g.temp_max_operating_c)?;
            match &g.nvlink {
                Some(n) => {
                    let nd = PyDict::new(py);
                    nd.set_item("state", n.state.as_str())?;
                    nd.set_item("active_links", n.active_links)?;
                    nd.set_item("total_links", n.total_links)?;
                    d.set_item("nvlink", nd)?;
                }
                None => d.set_item("nvlink", py.None())?,
            }
            match &g.throttle {
                Some(t) => d.set_item("throttle", throttle_dict(py, t)?)?,
                None => d.set_item("throttle", py.None())?,
            }
            gpus.append(d)?;
        }
        let apps = PyList::empty(py);
        for a in &s.apps {
            let d = PyDict::new(py);
            d.set_item("pid", a.pid)?;
            d.set_item("gpu_uuid", &a.gpu_uuid)?;
            d.set_item("process_name", &a.process_name)?;
            d.set_item("memory_mib", a.memory_mib)?;
            apps.append(d)?;
        }
        let out = PyDict::new(py);
        out.set_item("driver_version", s.driver_version.as_deref())?;
        out.set_item("cuda_version", s.cuda_version.as_deref())?;
        out.set_item("gpus", gpus)?;
        out.set_item("apps", apps)?;
        match &s.topology {
            Some(t) => {
                let td = PyDict::new(py);
                td.set_item("indices", t.indices.clone())?;
                td.set_item("matrix", t.matrix.clone())?;
                out.set_item("topology", td)?;
            }
            None => out.set_item("topology", py.None())?,
        }
        Ok(out)
    }

    /// Read every GPU through NVML. Blocking: call it from a worker thread
    /// (gpu_nvml.py runs it on its own daemon thread). The GIL is released while NVML
    /// runs, so a slow driver does not stall other Python threads.
    #[pyfunction]
    fn snapshot<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        match py.detach(|| SESSION.snapshot()) {
            Ok(s) => to_py(py, &s),
            Err(ProbeFailure::Unavailable(m)) => Err(NvmlUnavailable::new_err(m)),
            Err(ProbeFailure::Failed(m)) => Err(NvmlProbeError::new_err(m)),
        }
    }

    #[pymodule]
    fn lmw_gpu(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add_function(wrap_pyfunction!(snapshot, m)?)?;
        m.add("NvmlUnavailable", m.py().get_type::<NvmlUnavailable>())?;
        m.add("NvmlProbeError", m.py().get_type::<NvmlProbeError>())?;
        m.add("__version__", env!("CARGO_PKG_VERSION"))?;
        Ok(())
    }
}
