import json
from dataclasses import asdict

import bcrypt
from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel

from app.auth.passwords import new_password_problem
from app.db.database import open_db
from app.db.repos.setup import SetupRepo
from app.setup.bootstrap import close_setup, code_required, require_setup_code
from app.setup.state_machine import next_step
from app.system import gpu as gpu_mod
from app.system import hf as hf_mod
from app.system import lmw_internal


def _hash_password(plaintext: str) -> str:
    return bcrypt.hashpw(plaintext.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


router = APIRouter(prefix="/api/setup")
#: Every setup route but GET /state needs the one-time setup code (or comes from
#: the macOS app's own window). See app/setup/bootstrap.py; the inventory in
#: tests/unit/setup/test_setup_route_inventory.py fails on an unclassified route.
_LOCKED = [Depends(require_setup_code)]


@router.get("/state")
async def get_state(request: Request):
    # Unauthenticated entry-gate probe; GET is a safe method. A fresh install
    # reports {"step": "welcome", "done": false, ...}; the frontend uses this
    # to funnel first-run visitors to /setup/welcome instead of the sign-in
    # form. code_required says whether the wizard must ask for the setup code,
    # code_source where the operator finds it ("env": LM_SETUP_CODE, "os-console":
    # LM_SETUP_CODE shown on LM Warden OS's console, "file": <data dir>/setup-code
    # and the log).
    settings = request.app.state.settings
    async with open_db(settings.db_path) as db:
        repo = SetupRepo(db)
        state = await repo.get()
    done = state.step == "done"
    required = not done and code_required(request)
    lock = getattr(request.app.state, "setup_lock", None)
    return {
        "step": state.step,
        "done": done,
        "code_required": required,
        "code_source": lock.source if required and lock is not None else None,
    }


@router.post("/welcome", dependencies=_LOCKED)
async def post_welcome(request: Request):
    settings = request.app.state.settings
    async with open_db(settings.db_path) as db:
        repo = SetupRepo(db)
        state = await repo.get()
        if state.step == "welcome":
            await repo.set_step(next_step("welcome"))
            return {"step": "gpus"}
    # Idempotent re-entry: browser Back / a reload can land a mid-wizard
    # visitor on the welcome page again (the client routes by URL, not by
    # server state). The welcome step collects no data, so re-posting it is
    # harmless — report the real current step so the client can resume
    # there, instead of erroring the wizard into an unrecoverable state.
    return {"step": state.step}


class GpusBody(BaseModel):
    allowed_gpu_indices: list[int]


class GpuInfoOut(BaseModel):
    index: int
    name: str
    memory_total_mib: int
    memory_used_mib: int
    utilization_pct: int


GPU_DETECTION_UNAVAILABLE = "GPU detection is not available yet; try again in a moment."


async def _detected_gpus() -> list[gpu_mod.GpuInfo]:
    """The GPUs lmw reports, or 503 when it does not answer. A probe that did
    not answer is never "no GPUs": the empty allow-list recorded then could not
    be changed later (#371)."""
    try:
        return await gpu_mod.detect_gpus()
    except lmw_internal.Unavailable as e:
        raise HTTPException(503, GPU_DETECTION_UNAVAILABLE) from e


@router.get("/gpus", response_model=list[GpuInfoOut], dependencies=_LOCKED)
async def get_gpus(request: Request):
    # The GPU inventory is for whoever holds the setup code: before setup,
    # anyone on the network can reach this route. Hidden once setup is
    # complete (404), so a finished install does not report its hardware.
    settings = request.app.state.settings
    async with open_db(settings.db_path) as db:
        repo = SetupRepo(db)
        state = await repo.get()
        if state.step == "done":
            raise HTTPException(404, "setup complete")
    gpus = await _detected_gpus()
    return [asdict(g) for g in gpus]


@router.post("/gpus", dependencies=_LOCKED)
async def post_gpus(body: GpusBody, request: Request):
    settings = request.app.state.settings
    detected = await _detected_gpus()
    valid_indices = {g.index for g in detected}
    # A host with no GPU finishes setup with an empty allow-list (#371): it can
    # still serve cloud routers and connectors, which need none. Where GPUs
    # exist, the operator must pick at least one. An empty list is "nothing
    # allowed" downstream (app/system/routes_gpus.py::_allowed_gpu_indices),
    # the same record the bootstrap-admin path writes on a GPU-less box.
    if not body.allowed_gpu_indices and valid_indices:
        raise HTTPException(400, "must select at least one GPU")
    requested = set(body.allowed_gpu_indices)
    if not requested.issubset(valid_indices):
        bad = sorted(requested - valid_indices)
        raise HTTPException(
            400, f"GPU indices {bad} not present in container (have: {sorted(valid_indices)})"
        )
    async with open_db(settings.db_path) as db:
        repo = SetupRepo(db)
        state = await repo.get()
        if state.step != "gpus":
            raise HTTPException(400, f"not at gpus step (current: {state.step})")
        await repo.merge_draft(allowed_gpu_indices=sorted(requested))
        await repo.set_step(next_step("gpus"))
    return {"step": "hf_token"}


class HfTokenBody(BaseModel):
    hf_token: str | None


@router.post("/hf_token", dependencies=_LOCKED)
async def post_hf_token(body: HfTokenBody, request: Request):
    settings = request.app.state.settings
    whoami_dict = None
    if body.hf_token:
        try:
            whoami = await hf_mod.validate_hf_token(body.hf_token)
            whoami_dict = {"username": whoami.username, "account_type": whoami.account_type}
        except ValueError as e:
            raise HTTPException(400, f"HuggingFace token rejected: {e}") from e
    async with open_db(settings.db_path) as db:
        repo = SetupRepo(db)
        state = await repo.get()
        if state.step != "hf_token":
            raise HTTPException(400, f"not at hf_token step (current: {state.step})")
        if body.hf_token:
            await repo.merge_draft(hf_token=body.hf_token)
        await repo.set_step(next_step("hf_token"))
    return {"step": "admin", "whoami": whoami_dict}


class AdminBody(BaseModel):
    username: str
    password: str


@router.post("/admin", dependencies=_LOCKED)
async def post_admin(body: AdminBody, request: Request):
    # >= 12 characters, <= 72 bytes (bcrypt's limit; refused, not truncated).
    # See app/auth/passwords.py.
    problem = new_password_problem(body.password)
    if problem is not None:
        raise HTTPException(400, problem)
    if not body.username or not body.username.strip():
        raise HTTPException(400, "username required")

    settings = request.app.state.settings
    pw_hash = _hash_password(body.password)
    async with open_db(settings.db_path) as db:
        # One write transaction from the check to the commit (verified finding #1): a second,
        # simultaneous submit waits here, then sees the admin and is refused. The wizard never
        # adds an admin to a database that already has one.
        await db.execute("BEGIN IMMEDIATE")
        try:
            repo = SetupRepo(db)
            state = await repo.get()
            if state.step != "admin":
                raise HTTPException(400, f"not at admin step (current: {state.step})")
            cur = await db.execute("SELECT COUNT(*) FROM users")
            existing = await cur.fetchone()
            if existing and existing[0]:
                raise HTTPException(409, "an admin already exists; sign in instead")
            await db.execute(
                "INSERT INTO users(username, password_hash) VALUES (?, ?)",
                (body.username, pw_hash),
            )
        except BaseException:
            await db.rollback()
            raise

        # Replace plaintext token in draft with a flag
        draft = state.draft.copy()
        had_token = "hf_token" in draft
        token_value = draft.pop("hf_token", None)
        if had_token:
            draft["hf_token_present"] = True
            # Persist hf_token plaintext to a sealed file under data_dir for vLLM subprocess
            hf_token_file = settings.data_dir / "hf-token"
            hf_token_file.write_text(token_value)
            hf_token_file.chmod(0o600)

        await db.execute(
            "UPDATE setup_state SET step = 'done', draft = ?, updated_at = datetime('now') "
            "WHERE id = 1",
            (json.dumps(draft),),
        )
        await db.commit()
    close_setup(request)
    return {"step": "done"}
