//! The GPU admission ledger through [`Admission`]: the cases of
//! `tests/unit/runtime/test_unified_admission.py` and `test_unified_admission_kv.py` that
//! do not measure files (the weights and KV estimates are inputs here), and every refusal
//! text, byte for byte as the Python f-strings produce it.

use std::collections::BTreeMap;

use lmw::engine::supervisor::{Admission, ClaimRequest, GpuOwnership, KvReserve, UnifiedAdmission};

const GIB: u64 = 1 << 30;
const IGIB: i64 = 1 << 30;

/// What Python sends when it has no KV to charge (an admission without a KV estimator).
const NO_KV: KvReserve = KvReserve {
    nbytes: 0,
    context: 0,
    firm: false,
};

fn unified(budget: i64) -> Admission {
    Admission::Unified(UnifiedAdmission::new(budget))
}

fn gpus() -> Admission {
    Admission::Gpus(GpuOwnership::new())
}

fn req(label: &str, weights: u64, kv: Option<KvReserve>) -> ClaimRequest {
    ClaimRequest {
        gpu_indices: vec![0],
        label: label.to_string(),
        weights_bytes: Some(weights),
        kv,
    }
}

/// A weights-only claim (test_unified_admission.py has no KV estimator), labelled as its id.
fn claim(adm: &mut Admission, id: &str, weights: u64) -> Result<(), String> {
    adm.claim(id, &req(id, weights, Some(NO_KV)))
}

fn claim_kv(
    adm: &mut Admission,
    id: &str,
    weights: u64,
    kv: Option<KvReserve>,
) -> Result<(), String> {
    adm.claim(id, &req(id, weights, kv))
}

fn kv(gib: u64, context: u64, firm: bool) -> Option<KvReserve> {
    Some(KvReserve {
        nbytes: gib * GIB,
        context,
        firm,
    })
}

fn resident(pairs: &[(&str, u64)]) -> BTreeMap<String, u64> {
    pairs.iter().map(|(m, b)| (m.to_string(), *b)).collect()
}

// --- the refusal texts -------------------------------------------------------------------

/// Every `GpuConflict` shape, the expected strings copied from what the Python produces.
#[test]
fn gpu_conflict_texts() {
    // GpuOwnership, one GPU, labelled occupant.
    let mut g = gpus();
    g.claim(
        "m1",
        &ClaimRequest {
            gpu_indices: vec![0],
            label: "qwen2.5-1.5b".into(),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        g.claim("m2", &ClaimRequest { gpu_indices: vec![0], label: "x".into(), ..Default::default() })
            .unwrap_err(),
        "GPU 0 is already serving 'qwen2.5-1.5b' — unload it first, or load this model on a free GPU. LM Warden runs one loaded model per GPU."
    );

    // One GPU, unlabelled occupant: the model id.
    let mut g = gpus();
    g.claim(
        "m1",
        &ClaimRequest {
            gpu_indices: vec![0],
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        g.claim("m2", &ClaimRequest { gpu_indices: vec![0], ..Default::default() }).unwrap_err(),
        "GPU 0 is already serving 'm1' — unload it first, or load this model on a free GPU. LM Warden runs one loaded model per GPU."
    );

    // Several GPUs: listed in the order the claim asked for them, free ones left out.
    let mut g = gpus();
    g.claim(
        "m1",
        &ClaimRequest {
            gpu_indices: vec![0],
            label: "alpha".into(),
            ..Default::default()
        },
    )
    .unwrap();
    g.claim(
        "m2",
        &ClaimRequest {
            gpu_indices: vec![1],
            label: "beta".into(),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        g.claim("m3", &ClaimRequest { gpu_indices: vec![2, 0, 1], label: "gamma".into(), ..Default::default() })
            .unwrap_err(),
        "GPUs 0 ('alpha'), 1 ('beta') are already serving other models — unload it first, or load this model on a free GPU. LM Warden runs one loaded model per GPU."
    );
    assert_eq!(g.owner_of(2), None, "a refusal takes nothing");
}

#[test]
fn unified_refusal_budget_unknown() {
    let mut a = unified(0);
    assert_eq!(
        a.claim("a", &req("Llama-A", 1, Some(NO_KV))).unwrap_err(),
        "Cannot load 'Llama-A': the unified-memory budget could not be determined (machine memory unreadable, or the OS reserve leaves nothing for models). Refusing rather than risk overcommitting."
    );
}

#[test]
fn unified_refusal_size_unknown_names_the_id_when_unlabelled() {
    let mut a = unified(20 * IGIB);
    let unlabelled = ClaimRequest {
        gpu_indices: vec![0],
        label: String::new(),
        weights_bytes: Some(0),
        kv: None,
    };
    assert_eq!(
        a.claim("a", &unlabelled).unwrap_err(),
        "Cannot load 'a': its size could not be measured (are the model files downloaded?). Refusing rather than admit it at zero cost."
    );
}

#[test]
fn unified_refusal_over_budget_with_occupants() {
    let mut a = unified(20 * IGIB);
    a.claim("a", &req("Llama-A", 8 * GIB, Some(NO_KV))).unwrap();
    a.claim("b", &req("Qwen-B", 8 * GIB, Some(NO_KV))).unwrap();
    assert_eq!(
        a.claim("c", &req("Big-C", 5 * GIB, Some(NO_KV))).unwrap_err(),
        "Not enough unified memory to load 'Big-C': it needs about 5.0 GiB of a 20.0 GiB model budget; 16.0 GiB is already used by 'Llama-A' (8.0 GiB), 'Qwen-B' (8.0 GiB) — unload a model first, or load a smaller one."
    );
}

#[test]
fn unified_refusal_over_budget_empty() {
    let mut a = unified(9 * IGIB);
    assert_eq!(
        a.claim("a", &req("A", 10 * GIB, Some(NO_KV))).unwrap_err(),
        "Not enough unified memory to load 'A': it needs about 10.0 GiB of a 9.0 GiB model budget — load a smaller model."
    );
}

#[test]
fn unified_refusal_over_budget_empty_firm_kv() {
    let mut a = unified(9 * IGIB);
    assert_eq!(
        claim_kv(&mut a, "a", 6 * GIB, kv(4, 32768, true)).unwrap_err(),
        "Not enough unified memory to load 'a': it needs about 10.0 GiB (6.0 GiB weights + 4.0 GiB KV cache for a 32768-token context) of a 9.0 GiB model budget — load a smaller model, or lower max_model_len."
    );
}

#[test]
fn unified_refusal_over_budget_occupied_firm_kv() {
    let mut a = unified(10 * IGIB);
    claim_kv(&mut a, "a", 6 * GIB, kv(16, 131072, false)).unwrap();
    assert_eq!(
        claim_kv(&mut a, "b", 5 * GIB, kv(1, 8192, true)).unwrap_err(),
        "Not enough unified memory to load 'b': it needs about 6.0 GiB (5.0 GiB weights + 1.0 GiB KV cache for a 8192-token context) of a 10.0 GiB model budget; 6.0 GiB is already used by 'a' (6.0 GiB) — unload a model first, or load a smaller one, or lower max_model_len."
    );
}

// --- test_unified_admission.py -----------------------------------------------------------

#[test]
fn two_models_that_fit_both_load_on_gpu_0() {
    let mut a = unified(20 * IGIB);
    claim(&mut a, "a", 8 * GIB).unwrap();
    claim(&mut a, "b", 8 * GIB).unwrap();
    assert_eq!(a.resident(), resident(&[("a", 8 * GIB), ("b", 8 * GIB)]));
}

#[test]
fn load_that_would_exceed_budget_is_refused_and_names_occupants() {
    let mut a = unified(20 * IGIB);
    a.claim("a", &req("Llama-A", 8 * GIB, Some(NO_KV))).unwrap();
    a.claim("b", &req("Qwen-B", 8 * GIB, Some(NO_KV))).unwrap();
    let msg = a
        .claim("c", &req("Big-C", 5 * GIB, Some(NO_KV)))
        .unwrap_err();
    assert!(msg.contains("Big-C") && msg.contains("Llama-A") && msg.contains("Qwen-B"));
    assert!(msg.to_lowercase().contains("unload"));
    assert!(!a.resident().contains_key("c"), "a refusal admits nothing");
}

#[test]
fn exactly_at_budget_is_admitted() {
    let mut a = unified(16 * IGIB);
    claim(&mut a, "a", 8 * GIB).unwrap();
    claim(&mut a, "b", 8 * GIB).unwrap();
    assert_eq!(a.resident().values().sum::<u64>(), 16 * GIB);
}

#[test]
fn unreadable_or_negative_budget_fails_closed() {
    for budget in [0, -3 * IGIB] {
        let mut a = unified(budget);
        let msg = claim(&mut a, "a", 1).unwrap_err();
        assert!(msg.to_lowercase().contains("budget"), "{budget}: {msg}");
        assert!(a.resident().is_empty());
    }
}

/// Python's `0`, `-1` and a raising estimator all reach lmw as `0` or no estimate.
#[test]
fn unknown_estimate_fails_closed() {
    for weights in [Some(0), None] {
        let mut a = unified(20 * IGIB);
        let r = ClaimRequest {
            gpu_indices: vec![0],
            label: "a".into(),
            weights_bytes: weights,
            kv: Some(NO_KV),
        };
        assert!(a.claim("a", &r).is_err(), "{weights:?}");
        assert!(a.resident().is_empty());
    }
}

#[test]
fn release_frees_the_bytes() {
    let mut a = unified(10 * IGIB);
    claim(&mut a, "a", 8 * GIB).unwrap();
    assert!(claim(&mut a, "b", 8 * GIB).is_err());
    a.release("a");
    claim(&mut a, "b", 8 * GIB).unwrap();
    assert_eq!(a.resident(), resident(&[("b", 8 * GIB)]));
    a.release("never-claimed"); // idempotent, like GpuOwnership.release
}

#[test]
fn reclaim_by_the_same_model_is_not_double_counted() {
    let mut a = unified(10 * IGIB);
    claim(&mut a, "a", 8 * GIB).unwrap();
    claim(&mut a, "a", 8 * GIB).unwrap();
    assert_eq!(a.resident(), resident(&[("a", 8 * GIB)]));
}

#[test]
fn gpu_ownership_still_refuses_a_second_model_on_gpu_0() {
    // test_supervisor_with_default_admission_still_refuses_second_on_gpu_0, at the ledger.
    let mut g = gpus();
    claim(&mut g, "a", 8 * GIB).unwrap();
    assert!(claim(&mut g, "b", 8 * GIB).is_err());
    assert_eq!(g.all_claims(), BTreeMap::from([(0, "a".to_string())]));
    assert!(
        g.resident().is_empty(),
        "GPU ownership keeps no byte ledger"
    );
}

#[test]
fn unified_owns_no_gpu() {
    let mut a = unified(20 * IGIB);
    claim(&mut a, "a", 8 * GIB).unwrap();
    assert_eq!(a.owner_of(0), None);
    assert!(a.all_claims().is_empty());
}

// --- test_unified_admission_kv.py: the admission -----------------------------------------

#[test]
fn firm_kv_that_does_not_fit_is_refused_and_says_kv() {
    let mut a = unified(9 * IGIB);
    let msg = claim_kv(&mut a, "a", 6 * GIB, kv(4, 32768, true)).unwrap_err();
    assert!(msg.contains("10.0 GiB (6.0 GiB weights + 4.0 GiB KV cache for a 32768-token context)"));
    assert!(msg.contains("lower max_model_len"));
    assert!(a.resident().is_empty());
}

#[test]
fn release_frees_the_kv_part_and_unblocks_the_next_load() {
    let mut a = unified(10 * IGIB);
    claim_kv(&mut a, "a", 6 * GIB, kv(16, 131072, false)).unwrap(); // soft: holds the headroom
    assert!(claim_kv(&mut a, "b", 6 * GIB, kv(4, 8192, true)).is_err());
    a.release("a");
    assert!(a.resident().is_empty());
    claim_kv(&mut a, "b", 6 * GIB, kv(4, 8192, true)).unwrap(); // firm 6 + 4 fits exactly
    assert_eq!(a.resident(), resident(&[("b", 10 * GIB)]));
    a.release("b");
    claim_kv(&mut a, "c", 6 * GIB, kv(4, 8192, true)).unwrap();
    assert_eq!(a.resident(), resident(&[("c", 10 * GIB)]));
}

#[test]
fn firm_kv_is_charged_to_the_ledger() {
    let mut a = unified(10 * IGIB);
    claim_kv(&mut a, "a", 6 * GIB, kv(4, 32768, true)).unwrap();
    assert_eq!(a.resident(), resident(&[("a", 10 * GIB)]));
}

#[test]
fn soft_kv_never_refuses_and_holds_only_free_room() {
    let mut a = unified(10 * IGIB);
    claim_kv(&mut a, "a", 6 * GIB, kv(16, 131072, false)).unwrap();
    assert_eq!(a.resident(), resident(&[("a", 10 * GIB)]));
}

#[test]
fn a_soft_hold_never_blocks_a_later_load_that_weights_admit() {
    let mut a = unified(10 * IGIB);
    claim_kv(&mut a, "a", 6 * GIB, kv(16, 131072, false)).unwrap();
    claim_kv(&mut a, "b", 2 * GIB, kv(1, 8192, true)).unwrap();
    assert_eq!(a.resident(), resident(&[("a", 7 * GIB), ("b", 3 * GIB)]));
    assert!(claim_kv(&mut a, "c", GIB, kv(1, 8192, true)).is_err()); // 6 + 3 + 2 > 10
    a.release("b");
    assert_eq!(a.resident(), resident(&[("a", 10 * GIB)])); // a's hold grows back
}

#[test]
fn release_hands_a_soft_hold_to_the_next_soft_holder() {
    let mut a = unified(10 * IGIB);
    claim_kv(&mut a, "a", 2 * GIB, kv(16, 131072, false)).unwrap();
    claim_kv(&mut a, "b", 2 * GIB, kv(16, 131072, false)).unwrap();
    assert_eq!(a.resident(), resident(&[("a", 8 * GIB), ("b", 2 * GIB)]));
    a.release("a");
    assert_eq!(a.resident(), resident(&[("b", 10 * GIB)]));
}

#[test]
fn refusal_names_occupants_by_their_firm_bytes_not_the_soft_hold() {
    let mut a = unified(10 * IGIB);
    claim_kv(&mut a, "a", 6 * GIB, kv(16, 131072, false)).unwrap();
    assert_eq!(a.resident(), resident(&[("a", 10 * GIB)]));
    let msg = claim_kv(&mut a, "b", 5 * GIB, kv(1, 8192, true)).unwrap_err();
    assert!(
        msg.contains("6.0 GiB is already used by 'a' (6.0 GiB)"),
        "{msg}"
    );
}

#[test]
fn soft_holds_are_shared_first_come_and_never_exceed_the_budget() {
    let mut a = unified(10 * IGIB);
    claim_kv(&mut a, "a", 4 * GIB, kv(4, 131072, false)).unwrap();
    claim_kv(&mut a, "b", 4 * GIB, kv(4, 131072, false)).unwrap();
    assert_eq!(a.resident(), resident(&[("a", 6 * GIB), ("b", 4 * GIB)]));
    assert!(a.resident().values().sum::<u64>() <= 10 * GIB);
}

/// First come is claim order, not id order: "z" claimed first takes the soft room.
#[test]
fn soft_room_goes_in_claim_order_not_id_order() {
    let mut a = unified(10 * IGIB);
    claim_kv(&mut a, "z", 4 * GIB, kv(4, 131072, false)).unwrap();
    claim_kv(&mut a, "a", 4 * GIB, kv(4, 131072, false)).unwrap();
    assert_eq!(a.resident(), resident(&[("z", 6 * GIB), ("a", 4 * GIB)]));
    // ... and a refusal lists the occupants in claim order too.
    let msg = a.claim("c", &req("c", 3 * GIB, Some(NO_KV))).unwrap_err();
    assert!(msg.contains("'z' (4.0 GiB), 'a' (4.0 GiB)"), "{msg}");
}

#[test]
fn unknown_kv_falls_back_to_a_quarter_of_the_weights_softly() {
    let mut a = unified(20 * IGIB);
    claim_kv(&mut a, "a", 8 * GIB, None).unwrap();
    assert_eq!(a.resident(), resident(&[("a", 10 * GIB)]));
}

#[test]
fn unknown_kv_never_refuses_what_weights_only_admits() {
    let mut a = unified(9 * IGIB);
    claim_kv(&mut a, "a", 8 * GIB, None).unwrap();
    assert_eq!(a.resident(), resident(&[("a", 9 * GIB)]));
    claim_kv(&mut a, "b", GIB, None).unwrap(); // weights-only admits 8 + 1; the hold yields
    assert_eq!(a.resident(), resident(&[("a", 8 * GIB), ("b", GIB)]));
}

#[test]
fn gpu_ownership_ignores_the_sizes() {
    // test_gpu_ownership_accepts_and_ignores_overrides
    let mut g = gpus();
    g.claim("m1", &req("x", 0, kv(1, 1, true))).unwrap();
    assert!(g
        .claim(
            "m2",
            &ClaimRequest {
                gpu_indices: vec![0],
                ..Default::default()
            }
        )
        .is_err());
}
