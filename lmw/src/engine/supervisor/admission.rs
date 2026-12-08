//! GPU admission: the collaborator every load claims through before its engine is spawned,
//! and that every unload, engine exit and failed spawn releases.
//!
//! - [`GpuOwnership`] (discrete GPUs, every profile but `apple`) is a port of
//!   `app/runtime/gpu_ownership.py`: one loaded model per GPU, an exclusivity rule rather
//!   than a capacity check.
//! - [`UnifiedAdmission`] (`apple`) is the ledger half of `UnifiedMemoryAdmission`
//!   (`app/runtime/unified_admission.py`): it admits a load only while the firm bytes
//!   (weights and a firm KV cache) fit the unified-memory budget, and shares what the firm
//!   bytes leave among the soft KV wants, first claimed first. The sizes are inputs: Python
//!   still measures the weights from the snapshot files and the KV cache from `config.json`
//!   and sends the numbers with the claim ([`ClaimRequest`]).
//!
//! A refusal is the text of the `GpuConflict` Python raises, byte for byte: it becomes the
//! model's `last_error` and the load route's answer.

use std::collections::{BTreeMap, HashMap};

const GIB: u64 = 1 << 30;

/// Unknown KV shape: a soft reserve of a quarter of the weights (`KV_FALLBACK_DIVISOR`).
pub const KV_FALLBACK_DIVISOR: u64 = 4;

/// `_gib` in `unified_admission.py`: `f"{n / _GIB:.1f} GiB"`. Rust's `{:.1}` rounds the
/// exact binary value half to even, as Python's `.1f` does.
pub fn gib(n: u64) -> String {
    format!("{:.1} GiB", n as f64 / GIB as f64)
}

/// The KV cache a load will hold: `nbytes` for `context` tokens. `firm` means the engine
/// is told this context, so it must fit; a soft reserve is held only up to the room the
/// firm bytes leave.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvReserve {
    pub nbytes: u64,
    pub context: u64,
    pub firm: bool,
}

/// One load's claim. `GpuOwnership` reads `gpu_indices` and `label`; `UnifiedAdmission`
/// reads `label`, `weights_bytes` and `kv`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ClaimRequest {
    pub gpu_indices: Vec<u32>,
    /// The operator-facing name a refusal shows; empty for none (the model id is shown).
    pub label: String,
    /// The weights estimate; `None` or `0` means it could not be measured (refused).
    pub weights_bytes: Option<u64>,
    /// The KV estimate; `None` means its shape is unknown (the soft quarter-of-the-weights
    /// fallback). A claim with no KV to charge sends `{nbytes: 0, context: 0, firm: false}`.
    pub kv: Option<KvReserve>,
}

/// The supervisor's admission, chosen once from the deployment profile.
#[derive(Debug)]
pub enum Admission {
    Gpus(GpuOwnership),
    Unified(UnifiedAdmission),
}

impl Admission {
    /// Admits `model_id`'s load, or the refusal text.
    pub fn claim(&mut self, model_id: &str, req: &ClaimRequest) -> Result<(), String> {
        match self {
            Admission::Gpus(g) => g.claim(model_id, &req.gpu_indices, &req.label),
            Admission::Unified(u) => u.claim(model_id, req),
        }
    }

    /// Hands back whatever `model_id` holds; a model holding nothing is ignored.
    pub fn release(&mut self, model_id: &str) {
        match self {
            Admission::Gpus(g) => g.release(model_id),
            Admission::Unified(u) => u.release(model_id),
        }
    }

    /// The model holding GPU `idx` (always `None` on unified memory, which owns no GPU).
    pub fn owner_of(&self, idx: u32) -> Option<String> {
        match self {
            Admission::Gpus(g) => g.owner_of(idx),
            Admission::Unified(_) => None,
        }
    }

    /// GPU index to owning model (empty on unified memory; `UnifiedMemoryAdmission` has no
    /// `all_claims`, which the Python supervisor reads as none).
    pub fn all_claims(&self) -> BTreeMap<u32, String> {
        match self {
            Admission::Gpus(g) => g.all_claims(),
            Admission::Unified(_) => BTreeMap::new(),
        }
    }

    /// Model to the bytes it holds, firm and soft (empty for GPU ownership).
    pub fn resident(&self) -> BTreeMap<String, u64> {
        match self {
            Admission::Gpus(_) => BTreeMap::new(),
            Admission::Unified(u) => u.resident(),
        }
    }
}

/// Exclusive GPU ownership: GPU index to model id, and the label each model claimed with.
#[derive(Debug, Default)]
pub struct GpuOwnership {
    owner: BTreeMap<u32, String>,
    labels: HashMap<String, String>,
}

impl GpuOwnership {
    pub fn new() -> Self {
        Self::default()
    }

    /// Takes `gpu_indices` for `model_id`, or refuses naming each occupant. A model may
    /// re-claim its own GPUs. An empty `label` keeps the one the model had.
    pub fn claim(
        &mut self,
        model_id: &str,
        gpu_indices: &[u32],
        label: &str,
    ) -> Result<(), String> {
        let conflicts: Vec<u32> = gpu_indices
            .iter()
            .copied()
            .filter(|g| self.owner.get(g).is_some_and(|m| m != model_id))
            .collect();
        if !conflicts.is_empty() {
            return Err(self.conflict_message(&conflicts));
        }
        for g in gpu_indices {
            self.owner.insert(*g, model_id.to_string());
        }
        if !label.is_empty() {
            self.labels.insert(model_id.to_string(), label.to_string());
        }
        Ok(())
    }

    /// Names the occupant and the way out (`_conflict_message`).
    fn conflict_message(&self, conflicts: &[u32]) -> String {
        let occupant = |gpu: &u32| -> &str {
            let owner = &self.owner[gpu];
            self.labels.get(owner).unwrap_or(owner)
        };
        let head = match conflicts {
            [gpu] => format!("GPU {gpu} is already serving '{}'", occupant(gpu)),
            _ => {
                let listed: Vec<String> = conflicts
                    .iter()
                    .map(|g| format!("{g} ('{}')", occupant(g)))
                    .collect();
                format!(
                    "GPUs {} are already serving other models",
                    listed.join(", ")
                )
            }
        };
        format!(
            "{head} — unload it first, or load this model on a free GPU. \
             LM Warden runs one loaded model per GPU."
        )
    }

    pub fn release(&mut self, model_id: &str) {
        self.owner.retain(|_, m| m != model_id);
        self.labels.remove(model_id);
    }

    pub fn owner_of(&self, idx: u32) -> Option<String> {
        self.owner.get(&idx).cloned()
    }

    pub fn all_claims(&self) -> BTreeMap<u32, String> {
        self.owner.clone()
    }
}

/// One admitted model in the unified-memory ledger.
#[derive(Debug)]
struct Holding {
    model_id: String,
    /// Weights plus a firm KV cache: the only bytes admission counts.
    firm: u64,
    soft_want: u64,
    soft_held: u64,
    /// Empty for none.
    label: String,
}

/// The unified-memory ledger against a weights budget in bytes (`<= 0` refuses every load).
#[derive(Debug)]
pub struct UnifiedAdmission {
    budget_bytes: i64,
    /// In claim order: soft room goes first-claimed first, and a refusal lists the
    /// occupants in this order, as the Python dicts iterate.
    holdings: Vec<Holding>,
}

impl UnifiedAdmission {
    pub fn new(budget_bytes: i64) -> Self {
        Self {
            budget_bytes,
            holdings: Vec::new(),
        }
    }

    pub fn budget_bytes(&self) -> i64 {
        self.budget_bytes
    }

    pub fn claim(&mut self, model_id: &str, req: &ClaimRequest) -> Result<(), String> {
        let name = if req.label.is_empty() {
            model_id
        } else {
            req.label.as_str()
        };
        if self.holdings.iter().any(|h| h.model_id == model_id) {
            return Ok(()); // re-claim by the holder: already counted
        }
        if self.budget_bytes <= 0 {
            return Err(format!(
                "Cannot load '{name}': the unified-memory budget could not be determined \
                 (machine memory unreadable, or the OS reserve leaves nothing for models). \
                 Refusing rather than risk overcommitting."
            ));
        }
        let budget = self.budget_bytes as u64;
        let needed = req.weights_bytes.unwrap_or(0);
        if needed == 0 {
            return Err(format!(
                "Cannot load '{name}': its size could not be measured (are the model files \
                 downloaded?). Refusing rather than admit it at zero cost."
            ));
        }
        let kv = req.kv.unwrap_or_else(|| {
            let nbytes = needed / KV_FALLBACK_DIVISOR;
            crate::engine::say(format!(
                "unified admission: KV shape of {model_id} unknown; reserving {} softly",
                gib(nbytes)
            ));
            KvReserve {
                nbytes,
                context: 0,
                firm: false,
            }
        });
        let firm = needed.saturating_add(if kv.firm { kv.nbytes } else { 0 });
        let used = self.used();
        if used.saturating_add(firm) > budget {
            return Err(self.refusal(name, firm, used, needed, &kv));
        }
        self.holdings.push(Holding {
            model_id: model_id.to_string(),
            firm,
            soft_want: if kv.firm { 0 } else { kv.nbytes },
            soft_held: 0,
            label: req.label.clone(),
        });
        self.share_soft_room();
        Ok(())
    }

    /// The firm bytes held.
    fn used(&self) -> u64 {
        self.holdings
            .iter()
            .fold(0u64, |sum, h| sum.saturating_add(h.firm))
    }

    /// Hands the room firm bytes leave to soft wants, first claimed first.
    fn share_soft_room(&mut self) {
        let mut free = (self.budget_bytes.max(0) as u64).saturating_sub(self.used());
        for h in &mut self.holdings {
            h.soft_held = h.soft_want.min(free);
            free -= h.soft_held;
        }
    }

    /// Names the occupants and the way out (`_refusal`).
    fn refusal(&self, name: &str, needed: u64, used: u64, weights: u64, kv: &KvReserve) -> String {
        let (occupied, mut remedy) = if self.holdings.is_empty() {
            (String::new(), "load a smaller model.".to_string())
        } else {
            let listed: Vec<String> = self
                .holdings
                .iter()
                .map(|h| {
                    let label = if h.label.is_empty() {
                        &h.model_id
                    } else {
                        &h.label
                    };
                    format!("'{label}' ({})", gib(h.firm))
                })
                .collect();
            (
                format!("; {} is already used by {}", gib(used), listed.join(", ")),
                "unload a model first, or load a smaller one.".to_string(),
            )
        };
        let needs = if kv.firm && kv.nbytes > 0 {
            remedy.pop();
            remedy.push_str(", or lower max_model_len.");
            format!(
                "{} ({} weights + {} KV cache for a {}-token context)",
                gib(needed),
                gib(weights),
                gib(kv.nbytes),
                kv.context
            )
        } else {
            gib(needed)
        };
        format!(
            "Not enough unified memory to load '{name}': it needs about {needs} of a {} model \
             budget{occupied} — {remedy}",
            gib(self.budget_bytes as u64)
        )
    }

    pub fn release(&mut self, model_id: &str) {
        self.holdings.retain(|h| h.model_id != model_id);
        self.share_soft_room();
    }

    pub fn resident(&self) -> BTreeMap<String, u64> {
        self.holdings
            .iter()
            .map(|h| (h.model_id.clone(), h.firm.saturating_add(h.soft_held)))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn conflict(g: &mut GpuOwnership, id: &str, gpus: &[u32], label: &str) -> String {
        g.claim(id, gpus, label).unwrap_err()
    }

    #[test]
    fn gib_formats_like_the_python_format_spec() {
        // Expected strings from `_gib` in unified_admission.py (round half to even on
        // the exact binary value, as Python's `:.1f`).
        for (n, want) in [
            (0, "0.0 GiB"),
            (1023, "0.0 GiB"),
            (GIB / 4, "0.2 GiB"),
            (3 * GIB / 4, "0.8 GiB"),
            (GIB * 5 / 4, "1.2 GiB"),
            (GIB * 7 / 4, "1.8 GiB"),
            (GIB / 20, "0.0 GiB"),
            (1536 * 1024 * 1024, "1.5 GiB"),
            (12713115648, "11.8 GiB"),
            (20 * GIB, "20.0 GiB"),
        ] {
            assert_eq!(gib(n), want, "gib({n})");
        }
    }

    // test_gpu_ownership.py::test_claim_grants_exclusive_ownership
    #[test]
    fn claim_grants_exclusive_ownership() {
        let mut g = GpuOwnership::new();
        g.claim("m1", &[0, 1], "").unwrap();
        assert_eq!(g.owner_of(0).as_deref(), Some("m1"));
        assert_eq!(g.owner_of(1).as_deref(), Some("m1"));
        assert_eq!(g.owner_of(2), None);
    }

    // test_gpu_ownership.py::test_claim_conflict_raises
    #[test]
    fn claim_conflict_is_refused_and_takes_nothing() {
        let mut g = GpuOwnership::new();
        g.claim("m1", &[0, 1], "").unwrap();
        let msg = conflict(&mut g, "m2", &[1, 2], "");
        assert!(msg.contains('1'));
        assert_eq!(g.owner_of(2), None);
    }

    // test_gpu_ownership.py::test_conflict_names_the_occupant_and_a_remedy
    #[test]
    fn conflict_names_the_occupant_and_a_remedy() {
        let mut g = GpuOwnership::new();
        g.claim("m1", &[0], "qwen2.5-1.5b").unwrap();
        let msg = conflict(&mut g, "m2", &[0], "qwen2.5-0.5b");
        assert!(msg.contains("GPU 0"));
        assert!(msg.contains("qwen2.5-1.5b"));
        assert!(msg.to_lowercase().contains("unload"));
        assert!(msg.contains("one loaded model per GPU"));
    }

    // test_gpu_ownership.py::test_conflict_falls_back_to_the_model_id_when_unlabelled
    #[test]
    fn conflict_falls_back_to_the_model_id_when_unlabelled() {
        let mut g = GpuOwnership::new();
        g.claim("m1", &[0], "").unwrap();
        assert!(conflict(&mut g, "m2", &[0], "").contains("m1"));
    }

    // test_gpu_ownership.py::test_conflict_across_several_gpus_names_each_occupant
    #[test]
    fn conflict_across_several_gpus_names_each_occupant() {
        let mut g = GpuOwnership::new();
        g.claim("m1", &[0], "alpha").unwrap();
        g.claim("m2", &[1], "beta").unwrap();
        let msg = conflict(&mut g, "m3", &[0, 1], "gamma");
        assert!(msg.contains("alpha") && msg.contains("beta"));
    }

    // test_gpu_ownership.py::test_release_forgets_the_label_too
    #[test]
    fn release_forgets_the_label_too() {
        let mut g = GpuOwnership::new();
        g.claim("m1", &[0], "gone").unwrap();
        g.release("m1");
        g.claim("m2", &[0], "").unwrap();
        assert!(!conflict(&mut g, "m3", &[0], "").contains("gone"));
    }

    // test_gpu_ownership.py::test_release_frees_gpus
    #[test]
    fn release_frees_gpus() {
        let mut g = GpuOwnership::new();
        g.claim("m1", &[0, 1], "").unwrap();
        g.release("m1");
        assert_eq!(g.owner_of(0), None);
        g.claim("m2", &[0, 1], "").unwrap();
        assert_eq!(g.owner_of(0).as_deref(), Some("m2"));
    }

    // test_gpu_ownership.py::test_release_unknown_is_noop
    #[test]
    fn release_unknown_is_noop() {
        let mut g = GpuOwnership::new();
        g.release("does-not-exist");
        assert!(g.all_claims().is_empty());
    }

    #[test]
    fn the_same_model_may_reclaim_its_gpus_and_keeps_its_label() {
        let mut g = GpuOwnership::new();
        g.claim("m1", &[0], "alpha").unwrap();
        g.claim("m1", &[0, 1], "").unwrap();
        assert_eq!(
            g.all_claims(),
            BTreeMap::from([(0, "m1".to_string()), (1, "m1".to_string())])
        );
        assert!(conflict(&mut g, "m2", &[1], "").contains("'alpha'"));
    }
}
