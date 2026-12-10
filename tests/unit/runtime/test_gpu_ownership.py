"""``conflict_message``: the refusal of a load whose GPUs other models hold. lmw
admits by GPU ownership (lmw/tests/supervisor_admission.rs::gpu_conflict_texts);
the supervisor and the stand-in ``FakeLmw`` say it with these words."""

from app.runtime.lmw_supervisor import conflict_message


def _labels(owners: dict[int, str]):
    return lambda gpu: owners[gpu]


def test_conflict_names_the_occupant_and_a_remedy():
    """The old message was `GPUs [1] already claimed` -- it named neither the
    model in the way nor anything to do about it, and it goes straight into
    the row's ``last_error`` where an operator reads it. Worse, it reads as a
    capacity problem, so people go and tune ``gpu_memory_utilization``, which
    cannot possibly help: the claim is refused before the engine is spawned.
    """
    msg = conflict_message([0], _labels({0: "qwen2.5-1.5b"}))
    assert "GPU 0" in msg
    assert "qwen2.5-1.5b" in msg  # who is in the way
    assert "unload" in msg.lower()  # what to do about it
    assert "one loaded model per GPU" in msg  # why, so it isn't read as a bug


def test_conflict_falls_back_to_the_model_id_when_unlabelled():
    """``label`` is optional -- an unlabelled claim must still name something:
    the caller's ``occupant`` answers the model id."""
    msg = conflict_message([0], _labels({0: "m1"}))
    assert "m1" in msg


def test_conflict_across_several_gpus_names_each_occupant():
    msg = conflict_message([0, 1], _labels({0: "alpha", 1: "beta"}))
    assert "alpha" in msg
    assert "beta" in msg
