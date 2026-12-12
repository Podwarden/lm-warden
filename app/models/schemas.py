import re
from datetime import datetime
from typing import Annotated, Any, Literal

from pydantic import (
    AfterValidator,
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    ValidationInfo,
    field_validator,
    model_validator,
)

from app.models.model_id_flags import long_flag_in
from app.models.parallelism import PARALLEL_FLAGS_REFUSAL, parallel_flag_values
from app.proxy.reasoning_budget import EffortName, ReasoningBudgetMode
from app.proxy.thinking_policy import ThinkingPolicy
from app.runtime.backends import registry

#: KV-cache tiers (lmw_kv, migration 0058). ``off`` leaves the engine untouched.
KvStore = Literal["off", "ram", "ram+nvme", "nvme"]
CacheTier = Literal["auto", "on", "off"]

#: Engine flags the ``kv_store`` setting owns; a second source would conflict with
#: the connector it wires in. Each maps to the shortest abbreviation vLLM's parser
#: still resolves to it (``--kv-o`` is ambiguous in vLLM, so refusing it costs nothing).
_KV_FLAGS = {
    "--kv-transfer-config": "--kv-t",
    "--kv-offloading-backend": "--kv-o",
    "--kv-offloading-size": "--kv-o",
}
KV_FLAGS_REFUSAL = (
    "extra_args must not set --kv-transfer-config / --kv-offloading-backend / "
    "--kv-offloading-size while kv_store is on: use the kv_store setting, or set it to off"
)

SLUG_RE = re.compile(r"^[a-zA-Z0-9._-]+$")

#: A Hugging Face ``owner/name`` repo id. One constant, because four columns
#: use it (``hf_repo``, ``hf_config_repo``, ``tokenizer_repo``) and so does
#: ``TemplateCreate`` -- a template is a register-time prefill, so a repo id it
#: accepts is a repo id that lands on a row.
HF_REPO_PATTERN = r"^[\w.-]+/[\w.-]+$"

# The shared constrained types. They exist so ``ModelSpec`` and
# ``TemplateCreate`` cannot hold the same column to different rules: the
# template schema drifted from the model schema once already (#261's
# ``extra_env`` gap), and a duplicated `Field(gt=0)` is exactly how that starts.
# ``tests/unit/models/test_template_shares_model_spec_rules.py`` pins the pairing.
HfRepoId = Annotated[str, Field(pattern=HF_REPO_PATTERN)]
#: A weights / projector file name inside the repo.
RepoFilename = Annotated[str, Field(min_length=1, max_length=512)]
MaxModelLen = Annotated[int, Field(gt=0)]
GpuMemoryUtilisation = Annotated[float, Field(gt=0, le=1.0)]
#: A reasoning budget in tokens (#348); strict, so ``true`` and ``"5"`` are refused.
ReasoningTokens = Annotated[StrictInt, Field(ge=1)]


def _safe_revision(v: str) -> str:
    if v.startswith("/") or ".." in v:
        raise ValueError("a revision is a branch, tag or commit, not a path")
    return v


#: A branch, tag or commit: never an absolute path or ``..`` (verified finding #13).
HfRevision = Annotated[
    str,
    Field(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9._/-]+$"),
    AfterValidator(_safe_revision),
]


def validate_extra_env_for_backend(extra_env: dict[str, str], backend: str | None) -> None:
    """Raise ``ValueError`` if any ``extra_env`` key is hard-locked, or not on
    the given backend's allowlist.

    Every way the API can write ``extra_env`` shares this one check, because
    #261 found the PATCH validating nothing at all -- a hard-locked key like
    ``LD_PRELOAD`` or ``HF_TOKEN`` was a 200 there and a 422 on register. There
    are **four** such doors, the same shape #256 had to close for
    ``trust_remote_code`` (see ``app/models/routes_api.py``'s module comment):

    * ``ModelCreate._extra_env_allowlist`` -- the body key on ``POST
      /api/models``;
    * ``create_model``'s merged value -- a ``template_id`` prefills
      ``extra_env`` whenever the body does not set it, so the body check alone
      was a one-request bypass;
    * ``TemplateCreate._extra_env_allowlist`` -- ``POST
      /api/models/templates``, so a refused payload cannot be left lying
      around as a stored instruction for a later register to trip over;
    * ``patch_model_settings`` -- ``PATCH /api/models/{id}/settings``
      (``app/settings/routes_api.py``).

    ``registry.get`` resolves ``None``/``""`` to the default backend, so
    callers may pass the model's current/effective backend verbatim. A template
    has no backend axis at all and uses
    :func:`validate_extra_env_for_any_backend` instead.
    """
    caps = registry.get(backend).capabilities
    _check(
        extra_env,
        prefixes=caps.env_prefixes,
        exact=caps.env_exact,
        allowlist=f"backend '{caps.name}'",
    )


def validate_extra_env_for_any_backend(extra_env: dict[str, str]) -> None:
    """Like :func:`validate_extra_env_for_backend`, against the union of every
    registered backend's allowlist.

    For templates, which have no backend axis: the backend is chosen at
    register time, by the body, so at template-create time there is no per-
    backend answer to give. Checking against the default backend instead was
    wrong in a way that cost a feature -- the two allowlists are disjoint
    (vLLM's ``VLLM_``/``TRITON_``/``NCCL_``/... vs llama.cpp's ``GGML_``), so
    it made llama.cpp's documented ``extra_env`` allowlist unreachable through
    templates, #170's "save the working combo" flow included.

    The security property is unchanged: ``HARD_LOCKED_ENV_KEYS`` is global and
    is refused here exactly as everywhere else. What the union gives up is only
    the *per-backend* rule, and ``create_model`` still enforces that on the
    merged value -- at the one point where the backend is actually known.
    """
    prefixes: tuple[str, ...] = ()
    exact: frozenset[str] = frozenset()
    for name in registry.available():
        caps = registry.get(name).capabilities
        prefixes += caps.env_prefixes
        exact |= caps.env_exact
    _check(extra_env, prefixes=prefixes, exact=exact, allowlist="any backend")


def _check(
    extra_env: dict[str, str],
    *,
    prefixes: tuple[str, ...],
    exact: frozenset[str],
    allowlist: str,
) -> None:
    from app.runtime.backends.vllm.env import (
        HARD_LOCKED_ENV_KEYS,
        denied_env_message,
        env_entry_problem,
        is_denied_env_key,
    )

    for key, value in extra_env.items():
        # First: a name that is not a plain environment variable name could carry its
        # own "=" or line break into the engine's environment.
        problem = env_entry_problem(key, value)
        if problem is not None:
            raise ValueError(problem)
        if key in HARD_LOCKED_ENV_KEYS:
            raise ValueError(f"extra_env key '{key}' is hard-locked and cannot be set via API")
        # Before the allowlist: a denied key is refused even under an allowed prefix.
        if is_denied_env_key(key):
            raise ValueError(denied_env_message(key))
        if not (any(key.startswith(p) for p in prefixes) or key in exact):
            raise ValueError(
                f"extra_env key '{key}' is not in the allowlist for {allowlist} "
                f"(prefix one of {sorted(set(prefixes))} "
                f"or exact match in {sorted(exact)})"
            )


def coerce_tristate_storage(field: str, v: Any) -> int | None:
    """Normalise a capability flag to its stored form: ``1`` / ``0`` / ``None``.

    Accepts what a row can hold (``1`` / ``0`` / NULL, straight off
    ``ModelRow``) as well as what a client sends (a JSON boolean, or its
    case-insensitive string spelling for form-encoded clients and ``curl``
    recipes). Anything else raises, because ``int(bool(v))`` reads the string
    ``"no"`` -- a perfectly plausible thing for a shell script to send -- as an
    explicit YES.

    Deliberately WIDER than the settings PATCH's wire coercer
    (``app/models/writer.py::_coerce_tristate_wire``, which refuses a bare
    ``1``): this one also has to accept the integer the DATABASE holds, because
    ``ModelSpec`` validates merged rows. The wire coercer answers "what may a
    client send", this answers "what may a row hold", and the two are not the
    same question.
    """
    if v is None:
        return None
    if isinstance(v, bool):  # must precede the int check -- bool IS an int
        return int(v)
    if isinstance(v, int) and v in (0, 1):
        return v
    if isinstance(v, str) and v.strip().lower() in ("true", "false"):
        return int(v.strip().lower() == "true")
    raise ValueError(f"{field} must be true, false, or null (got {v!r})")


#: Columns a template module's plan never reads (it gets the four reserved settings, the
#: paths and ``engine_settings``). A non-default value would be accepted and ignored, so it is
#: refused on a module model.
_MODULE_IGNORED_FIELDS = (
    "engine_image",
    "dtype",
    "max_batch_size",
    "n_gpu_layers",
    "mmproj_filename",
    "parallelism_strategy",
    "cache_tier",
    "cache_min_tokens",
    "cache_max_gb",
)


class ModelSpec(BaseModel):
    """Every operator-writable ``ModelRow`` column, with the rules a row must
    satisfy.

    Validated as a WHOLE ROW. This is the half of the write path that the
    per-column policy table (``app/models/policy.py``) does not cover: the table
    says *who* may write a column, this says *what* may be on it. Both are
    complete by construction -- the table fails at import if a ``ModelRow``
    column is unclassified, and
    ``tests/unit/models/test_model_spec.py::test_model_spec_covers_exactly_the_operator_fields``
    fails if an operator-writable column has no rule here. Between them, a
    migration cannot add a column that is writable-by-default *or*
    unvalidated-by-default.

    Why a row shape rather than a request shape (#262): the runtime trusts the
    row. ``backend.plan(row)`` builds argv and env from it, ``Supervisor.
    _resolve_engine_image(row)`` picks the container image, and the watchdog
    re-reads it and restarts it with nobody at the keyboard. Attaching the rules
    to ``ModelCreate`` meant every other producer of a row re-derived them from
    memory: the settings PATCH kept a hand-written subset (which skipped every
    bound below), ``TemplateCreate`` kept a thinner copy, and ``try_stack`` and
    stress-apply kept none. ``app/models/writer.py::apply_model_change`` merges
    a change into the current row and validates the RESULT here, so the
    cross-field checks run on an update as well as on a register.

    Only ``app.models.writer`` should validate merged rows with this; routes
    keep taking their own request models (``ModelCreate`` below), which is where
    a wire shape belongs.
    """

    # -- identity and source -------------------------------------------------
    served_model_name: str = Field(..., min_length=1, max_length=100)
    hf_repo: HfRepoId
    hf_revision: HfRevision = "main"
    # ``filename`` narrows the pull to one weights file + tokenizer/config;
    # unset (None) preserves the legacy "pull the whole repo" path (#85).
    filename: RepoFilename | None = None
    # #106 — see migration 0015. ``hf_config_repo`` populates the vLLM
    # ``--hf-config-path`` flag (required when a GGUF repo omits config.json,
    # e.g. unsloth republishes). ``tokenizer_repo`` populates ``--tokenizer``
    # for the same upstream-vs-quant split. Both optional; the wizard defaults
    # them from a single "Base repo" Input, and empty strings normalise to None
    # so a cleared field round-trips correctly.
    hf_config_repo: HfRepoId | None = None
    tokenizer_repo: HfRepoId | None = None
    # Migration 0028 (sub-project C) -- llama.cpp only. ``mmproj_filename`` is
    # the multimodal projector GGUF that sits beside the weights in the same
    # repo; llama.cpp takes it as a separate --mmproj file because, unlike vLLM,
    # its vision tower is not inside the checkpoint.
    mmproj_filename: RepoFilename | None = None

    # -- sizing and placement ------------------------------------------------
    gpu_indices: list[int] = Field(..., min_length=1)
    tensor_parallel_size: int | None = None
    # #286 -- number of identical replicas. ``tensor_parallel_size`` is the GPUs
    # PER replica, so the invariant is tp * dp == len(gpu_indices). The two
    # ``dp_*`` fields are proxy-side routing knobs (migration 0038).
    data_parallel_size: int = Field(1, ge=1)
    dp_affinity_enabled: bool = True
    dp_spill_threshold: int | None = Field(None, ge=1)
    # Proxy-side knob (migration 0051): "off" forces thinking off for this model.
    thinking_policy: ThinkingPolicy = "client"
    # Migration 0071 (#363): False turns optional prompt shaping off for this model.
    prompt_shaping: bool = True
    # Migration 0058: KV-cache tiers; adds --kv-transfer-config at load (reload-only).
    kv_store: KvStore = "off"
    # Migration 0060: the model's part of each KV tier under the fair eviction policy (the
    # store's owner weight). Sent to the daemon at once, so it is editable while loaded.
    kv_store_weight: int = Field(1, ge=1, le=100)
    # Migration 0068 (#348), proxy-side knobs: the model's cap on thinking tokens (null = none),
    # what happens at the cap, and what each reasoning_effort level means in tokens here.
    reasoning_budget: ReasoningTokens | None = None
    reasoning_budget_mode: ReasoningBudgetMode = "force_answer"
    reasoning_effort_budgets: dict[EffortName, ReasoningTokens] | None = None
    # Migrations 0069/0070, the unified cache manager (app/tiering). Today only llama.cpp acts
    # on them (no effect on other backends): keep long sessions' slot state on disk through
    # upstream slot save/restore. On by default; adds --slot-save-path at load (reload-only).
    # The old names (slot_disk_*) are accepted for one release.
    cache_tier: CacheTier = Field(
        "auto", validation_alias=AliasChoices("cache_tier", "slot_disk_tier")
    )
    cache_min_tokens: int = Field(
        32768,
        ge=1024,
        le=4_000_000,
        validation_alias=AliasChoices("cache_min_tokens", "slot_disk_min_tokens"),
    )
    cache_max_gb: int = Field(
        60, ge=1, le=100_000, validation_alias=AliasChoices("cache_max_gb", "slot_disk_max_gb")
    )
    # ``parallelism_strategy`` records the operator's choice; ``auto`` is the
    # safe default — single GPU is no-parallelism, multi-GPU defaults to TP.
    parallelism_strategy: Literal["tp", "pp", "auto"] = "auto"
    # ``max_batch_size`` feeds the KV-reserve math (app/models/fit.py). 1 =
    # single-request, the wizard's default; 64 is a sane upper bound that
    # already overruns most consumer cards' KV budget.
    max_batch_size: int = Field(default=1, ge=1, le=64)
    max_model_len: MaxModelLen | None = None
    gpu_memory_utilization: GpuMemoryUtilisation = 0.9
    dtype: str | None = None
    # ``n_gpu_layers`` = None means "omit the flag" and let llama.cpp's own
    # auto/--fit sizing choose. An explicit value is a deliberate PARTIAL
    # offload -- spilling layers to CPU RAM to fit a model that does not fit the
    # card. 0 is legal and means "everything on the CPU"; the upper bound is
    # loose because it is a sanity check, not a model fact.
    n_gpu_layers: int | None = Field(None, ge=0, le=999)

    # -- engine axis ---------------------------------------------------------
    # NULL is the D6 default (``_decode_row`` resolves it to the registry's
    # default) and is how an operator puts a row back on the default without
    # naming it, so a ROW may hold None. ``ModelCreate`` narrows this to a
    # required-style default, because a register always states a backend. The
    # value is a plain engine id: ``_backend_is_installed`` checks it against
    # the registry (built-ins plus installed template modules), so the set of
    # accepted names is the install's, not a fixed Literal.
    backend: str | None = None
    engine_channel: str | None = None
    engine_vllm_version: str | None = None
    # Deliberately unvalidated beyond being a string: `POST /api/models` already
    # accepts any image from an admin token, so constraining it here would move
    # that power one route over rather than remove it. See
    # ``app/models/policy.py``'s ``why=`` for this column, and API.md's "treat an
    # admin token as equivalent to code execution in the warden container".
    engine_image: str | None = None
    # The values for the engine module's own settings (migration 0074). Only a model on an
    # installed template engine module may carry any; the writer has the module check them
    # (lmw) before they are stored. None = the module's defaults.
    engine_settings: dict[str, Any] | None = None
    # The engine module version this model runs (migration 0075), for example "0.5.0" or a
    # nightly "0.6.0-nightly.20261207". None = the module's newest release; a prerelease is
    # used only when pinned here. Only a model on a template engine module may carry one; the
    # writer refuses a version that is not installed.
    engine_module_version: str | None = None

    # -- free-form engine start-up inputs ------------------------------------
    # ``list[str]`` is the load-bearing part (#262): the settings PATCH used to
    # ``json.dumps`` whatever arrived, and a plain string round-tripped as a
    # string, which ``args += extra_args`` then appended one CHARACTER at a time.
    extra_args: list[str] = Field(default_factory=list)
    extra_env: dict[str, str] = Field(default_factory=dict)

    # -- the one column a token may clear but not set ------------------------
    # Who may write this is the policy table's business (``SESSION_TO_SET``),
    # enforced by the writer; the type is this file's.
    trust_remote_code: bool = False

    # -- inert capability metadata -------------------------------------------
    # TRI-state (1 / 0 / NULL) and the third state is load-bearing:
    # app/chat2/catalog.py only auto-detects vision from the on-disk HF config
    # and reasoning from the chat template while the column is NULL. Kept as the
    # raw integer rather than a bool, so "the operator said no" stays
    # distinguishable from "nobody said".
    supports_tools: int | None = None
    supports_vision: int | None = None
    supports_reasoning: int | None = None

    @field_validator("served_model_name")
    @classmethod
    def _slug(cls, v: str) -> str:
        if not SLUG_RE.match(v):
            raise ValueError("served_model_name must be alphanumeric/dot/dash/underscore")
        return v

    @field_validator("hf_config_repo", "tokenizer_repo", mode="before")
    @classmethod
    def _empty_string_to_none(cls, v: str | None) -> str | None:
        """Treat empty strings as unset (#106).

        The wizard's "Base repo" Input ships an empty string when the operator
        clears the field — without this the ``pattern=`` regex would reject
        it. Normalising here means the API surface accepts both ``""`` (UI)
        and ``null`` (programmatic) for "no override".
        """
        if isinstance(v, str) and v.strip() == "":
            return None
        return v

    @field_validator("supports_tools", "supports_vision", "supports_reasoning", mode="before")
    @classmethod
    def _tristate(cls, v: Any, info: Any) -> int | None:
        return coerce_tristate_storage(str(info.field_name), v)

    @field_validator("gpu_indices")
    @classmethod
    def _unique_gpus(cls, v: list[int]) -> list[int]:
        if len(set(v)) != len(v):
            raise ValueError("gpu_indices must be unique")
        if any(i < 0 for i in v):
            raise ValueError("gpu_indices must be >= 0")
        # Canonical order, so every write path produces the same list. Register
        # sorted in the route; the rule belongs to the row.
        return sorted(v)

    @field_validator("backend", mode="before")
    @classmethod
    def _backend_is_installed(cls, v: Any) -> Any:
        """The engine is one this install has: a built-in or an installed template module.
        The id is checked against the id pattern first, so nothing odd reaches the lookup."""
        if v is None:
            return v
        if not isinstance(v, str):
            raise ValueError("backend must be a string")
        from app.runtime.backends.module_backend import valid_module_id

        if not valid_module_id(v):
            raise ValueError(f"invalid engine id {v!r}")
        if v not in registry.available():
            if registry.modules_unavailable() and v not in registry.BUILTIN_BACKEND_NAMES:
                # Not a bad value: the modules could not be read. An HTTPException is not
                # wrapped by pydantic, so the request answers 503, never a misleading 422.
                from fastapi import HTTPException

                raise HTTPException(503, registry.MODULES_UNAVAILABLE_REASON)
            raise ValueError(f"unknown engine '{v}'")
        return v

    @model_validator(mode="after")
    def _engine_settings_and_pins_fit_the_engine(self) -> "ModelSpec":
        """A value that is accepted must take effect.

        A built-in engine takes no ``engine_settings``. A template module takes no vLLM
        version pin and no free-form ``extra_args`` / ``extra_env`` (its argv and env come
        from its manifest and ``engine_settings``). The module itself checks the values
        of ``engine_settings`` (the writer calls lmw)."""
        name = self.backend or registry.DEFAULT_BACKEND
        if registry.is_builtin(name):
            if self.engine_settings:
                raise ValueError(f"{name} takes no engine_settings")
            self.engine_settings = None  # {} means none: store NULL
            if self.engine_module_version is not None:
                raise ValueError(
                    f"{name} takes no engine_module_version (a vLLM version is pinned with "
                    f"engine_vllm_version)"
                )
            return self
        if self.engine_module_version is not None:
            from app.runtime.backends.module_backend import MODULE_REF_MAX, valid_module_version

            version = self.engine_module_version
            if not valid_module_version(version) or len(f"{name}-{version}") > MODULE_REF_MAX:
                raise ValueError(
                    f"invalid engine_module_version {version!r}: a SemVer version in lower "
                    f"case, without build metadata, such as 0.5.0 or 0.6.0-nightly.20261207"
                )
        for field_name in ("engine_vllm_version", "engine_channel"):
            if getattr(self, field_name):
                raise ValueError(f"{field_name} applies to vllm only")
        for field_name in _MODULE_IGNORED_FIELDS:
            if getattr(self, field_name) != type(self).model_fields[field_name].default:
                raise ValueError(
                    f"{field_name} does not apply to engine module '{name}'; use engine_settings"
                )
        if self.extra_args:
            raise ValueError(f"engine module '{name}' takes engine_settings, not extra_args")
        if self.extra_env:
            raise ValueError(f"engine module '{name}' takes engine_settings, not extra_env")
        return self

    @model_validator(mode="after")
    def _layout_consistent(self) -> "ModelSpec":
        """``tensor_parallel_size x data_parallel_size == len(gpu_indices)``.

        ``tensor_parallel_size=None`` derives the per-replica width from the GPU
        count and refuses when the replica count does not divide it (#286).
        """
        n = len(self.gpu_indices)
        dp = self.data_parallel_size
        # A module's capabilities are per version: ask the pinned one.
        caps = registry.get(self.backend, self.engine_module_version).capabilities
        if dp > 1 and not caps.supports_data_parallel:
            raise ValueError("data_parallel_size > 1 requires the vllm backend")
        if self.tensor_parallel_size is None:
            if n % dp != 0:
                raise ValueError(f"data_parallel_size={dp} must divide len(gpu_indices)={n}")
            object.__setattr__(self, "tensor_parallel_size", n // dp)
        elif self.tensor_parallel_size * dp != n:
            raise ValueError(
                f"tensor_parallel_size={self.tensor_parallel_size} × "
                f"data_parallel_size={dp} must equal len(gpu_indices)={n}"
            )
        return self

    @model_validator(mode="after")
    def _no_parallel_flags_in_extra_args(self, info: ValidationInfo) -> "ModelSpec":
        """The layout lives in the columns; ``extra_args`` may not restate it.

        A second ``--tensor-parallel-size`` appended after the column's flag
        would silently win in argparse (#286). The writer validates the MERGED
        row, so a legacy row still carrying such a flag would otherwise be
        uneditable for every other field; it passes
        ``context={"extra_args_written": False}`` when ``extra_args`` is not part
        of the change, and the boot reconcile (not this check) owns cleaning
        the stored value. Direct construction (no context) stays strict.
        """
        ctx = info.context or {}
        if ctx.get("extra_args_written", True) and parallel_flag_values(self.extra_args):
            raise ValueError(PARALLEL_FLAGS_REFUSAL)
        return self

    @model_validator(mode="after")
    def _no_kv_flags_in_extra_args(self, info: ValidationInfo) -> "ModelSpec":
        """While ``kv_store`` is on it owns the engine's KV transfer flags.

        With ``kv_store`` off the flags are the operator's (vLLM's own offloading, for
        example). With it on, ``extra_args`` may not restate them, whichever field the
        change writes: turning ``kv_store`` on over such flags is refused too, since the
        load would pass two conflicting sources. No row can hold both (``kv_store`` is
        new), so no legacy row is made uneditable.
        """
        if self.kv_store != "off" and long_flag_in("vllm", self.extra_args, _KV_FLAGS):
            raise ValueError(KV_FLAGS_REFUSAL)
        return self

    @model_validator(mode="after")
    def _kv_store_needs_vllm(self) -> "ModelSpec":
        if self.kv_store != "off" and (self.backend or registry.DEFAULT_BACKEND) != "vllm":
            raise ValueError("kv_store other than 'off' requires the vllm backend")
        return self

    @model_validator(mode="after")
    def _no_model_id_flag_in_extra_args(self, info: ValidationInfo) -> "ModelSpec":
        """The served name lives in the column; ``extra_args`` may not override it.

        An engine model-id flag in ``extra_args`` (vLLM ``--served-model-name``,
        llama.cpp ``--alias`` / ``-a``, MLX ``--model``) would serve an id the
        proxy never asks for -- it routes and forwards by ``served_model_name``
        (OVERSEER model-id decision, planner iter 32). The write-time twin of the
        load-time ``model_id_flag_in`` guards, with the same ``extra_args_written``
        context as :meth:`_no_parallel_flags_in_extra_args`: the writer validates
        the MERGED row, so a legacy row still carrying the flag stays editable for
        fields that do not touch ``extra_args``. ``self.backend`` is ``None`` on a
        default-backend row, so resolve it the way the other per-backend checks
        do -- a NULL-backend row is checked against the engine it will actually
        run under. Direct construction (no context) stays strict. The flag is
        per backend, so a write that changes ``backend`` alone
        (``backend_written``) re-checks the stored ``extra_args`` against the
        NEW engine.
        """
        ctx = info.context or {}
        if ctx.get("extra_args_written", True) or ctx.get("backend_written", False):
            from app.models.model_id_flags import model_id_flag_in, model_id_refusal

            b = self.backend or registry.DEFAULT_BACKEND
            if not registry.is_builtin(b):
                return self  # a module takes no extra_args at all (checked above)
            if tok := model_id_flag_in(b, self.extra_args):
                raise ValueError(model_id_refusal(b, tok))
        return self

    @model_validator(mode="after")
    def _no_prompt_logging_in_extra_args(self, info: ValidationInfo) -> "ModelSpec":
        """Under memory-only, no setting may turn the engine's request logging on.

        The engine log is on disk, and memory-only keeps prompt text off disk
        (``app/runtime/backends/prompt_logging.py``). The same context rules as
        :meth:`_no_model_id_flag_in_extra_args`: ``extra_args`` is checked when it is
        written or the backend is, ``extra_env`` when it is written or the backend is,
        so a row stored before the upgrade stays editable for every other field (its
        load is refused until the entry goes). Nothing is checked under ``stored``.
        """
        from app.runtime.backends.prompt_logging import memory_only, prompt_logging_refusal

        if not memory_only():
            return self
        ctx = info.context or {}
        backend_written = ctx.get("backend_written", False)
        args_checked = ctx.get("extra_args_written", True) or backend_written
        env_checked = ctx.get("extra_env_written", True) or backend_written
        if not (args_checked or env_checked):
            return self
        b = self.backend or registry.DEFAULT_BACKEND
        if not registry.is_builtin(b):
            return self  # a module takes no extra_args or extra_env (checked above)
        why = prompt_logging_refusal(
            b,
            self.extra_args if args_checked else [],
            self.extra_env if env_checked else {},
        )
        if why is not None:
            raise ValueError(why)
        return self

    @model_validator(mode="after")
    def _engine_vllm_version_valid(self) -> "ModelSpec":
        """A bare ``engine_vllm_version`` names a bundled install (see
        ``engines.bundled_pin``): it must be a safe version id, never a path,
        so it can never reach a filesystem path.

        Only when the row carries no ``engine_channel``: that is the
        docker-driver image path, where the version is an upstream tag and
        no bundled install is consulted.
        """
        if self.engine_vllm_version and not self.engine_channel:
            from app.runtime.backends.vllm.engines import validate_version_id

            validate_version_id(self.engine_vllm_version)
        return self

    @model_validator(mode="after")
    def _extra_env_allowlist(self) -> "ModelSpec":
        """Enforce the same allowlist that runs at subprocess-spawn time.

        Defense-in-depth: at load time filter_extra_env raises on hard-locked
        keys and silently drops unknown ones. Enforcing here means the API
        rejects bad extra_env synchronously at write time, so operators get an
        immediate, descriptive error instead of mysteriously-missing env.

        A model_validator rather than a field_validator because the allowlist
        is per-backend and ``self.backend`` must already be resolved.
        HARD_LOCKED_ENV_KEYS stays global -- every key in it is locked for
        reasons unrelated to which server runs. ``registry.get`` resolves
        None/"" to the default backend, so a NULL-backend row is checked
        against the allowlist it will actually run under.

        Because this runs on the MERGED row, the four doors #261 had to close
        one at a time (the register body key, register's template prefill, the
        template create, the settings PATCH) are one check at one place. See
        ``validate_extra_env_for_backend`` above for that history.
        """
        validate_extra_env_for_backend(self.extra_env, self.backend)
        return self


def _backend_enum() -> list[str]:
    """The engines this install has, at request time: the built-ins in their long-standing
    order, then the installed modules by id."""
    have = registry.available()
    builtin = [b for b in registry.BUILTIN_BACKEND_NAMES if b in have]
    return builtin + [b for b in have if b not in builtin]


class ModelCreate(ModelSpec):
    """``POST /api/models``'s body: a ``ModelSpec`` plus the request-shaped
    parts.

    Same wire contract as before ``ModelSpec`` was extracted, plus the three
    ``supports_*`` capability flags, which are ``ModelRow`` columns an operator
    may write and were previously settable only by a follow-up PATCH.
    """

    # #162 — ``hf_repo`` is optional when a template supplies it. The route
    # enforces presence after merging template + body (explicit body wins), and
    # ``ModelSpec`` requires it on the merged row.
    # A pydantic field override, so mypy's Liskov check does not apply: the
    # request may omit the repo, the merged ROW may not, and ``ModelSpec`` is
    # never asked to validate a ``ModelCreate`` instance -- the writer validates
    # the merged dict.
    hf_repo: HfRepoId | None = None  # type: ignore[assignment]
    # Which engine serves this model: a built-in (vllm, llamacpp, mlx) or an installed
    # template engine module. Defaulted to the registry's profile default, so a client that
    # never sends it behaves as before: 'vllm' on linux, 'mlx' on apple. ``ModelSpec``
    # refuses a name this install does not have ("unknown engine 'x'"). The PUBLISHED enum
    # is built from the registry when the schema is asked for: the running profile's
    # built-ins in their long-standing order, then the installed modules.
    backend: str = Field(
        default=registry.DEFAULT_BACKEND,
        json_schema_extra=lambda schema: schema.update({"enum": list(_backend_enum())}),
    )
    # #162 — engine templates. ``template_id`` selects a builtin/user template
    # whose fields prefill the model; the ``engine_*`` trio (on ``ModelSpec``)
    # overrides the template's engine axis.
    template_id: str | None = None


class EngineSpecBody(BaseModel):
    channel: str
    vllm_version: str
    image: str | None = None


class TemplateCreate(BaseModel):
    """``POST /api/models/templates``'s body.

    A template is not a row -- it has an ``id``, a ``label``, an ``engine`` and
    no GPU axis at all -- so it keeps its own wire shape rather than inheriting
    ``ModelSpec``. What it must NOT keep is its own *rules*: a template is a
    register-time prefill, so every value it stores is a value that lands on a
    row, and the one time the two schemas were allowed to drift, a template
    could store an ``extra_env`` key register refused (#261).

    The columns it shares with ``ModelSpec`` therefore use the same constrained
    types (``HfRepoId``, ``MaxModelLen``, ``GpuMemoryUtilisation``), and
    ``tests/unit/models/test_template_shares_model_spec_rules.py`` fails if a
    shared column is held to different rules on the two schemas. Defaults still
    differ on purpose: a template states a value, a row may leave one unset.
    """

    # ``model_id`` (below) sits in pydantic's reserved ``model_`` namespace;
    # opt out of the protection so the field name stays meaningful and no
    # spurious UserWarning is emitted at import.
    model_config = ConfigDict(protected_namespaces=())

    id: str = Field(..., min_length=1, max_length=64, pattern=r"^[a-zA-Z0-9._-]+$")
    label: str = Field(..., min_length=1, max_length=200)
    hf_repo: HfRepoId
    hf_revision: HfRevision = "main"
    dtype: str = "auto"
    # Defaults let a try-stack "save working combo" POST omit these — that flow
    # only captures the engine axis + repo. The UI sends the model's actual
    # values when known; these fallbacks apply when the model left them unset.
    max_model_len: MaxModelLen = 8192
    tensor_parallel_size: int = Field(1, ge=1)
    # #286 -- replicas (tensor_parallel_size stays GPUs per replica). When the
    # body omits it and ``model_id`` names a live row, the row's value is used.
    data_parallel_size: int = Field(1, ge=1)
    gpu_memory_utilization: GpuMemoryUtilisation = 0.9
    trust_remote_code: bool = False
    extra_args: list[str] = Field(default_factory=list)
    extra_env: dict[str, str] = Field(default_factory=dict)
    engine: EngineSpecBody | None = None
    # #170 — the try-stack "save working combo" flow references the live model
    # whose combo was just validated. When set, the route sources the model's
    # ACTUAL ``extra_args`` + ``gpu_memory_utilization`` (and other tuning) from
    # the live model row, so a saved AWQ template keeps e.g. --enforce-eager +
    # gpu_memory_utilization=0.92 instead of silently falling back to defaults.
    # Explicit body fields still win over the live row.
    model_id: str | None = None

    @model_validator(mode="after")
    def _extra_env_allowlist(self) -> "TemplateCreate":
        """Hold a template's ``extra_env`` to the same allowlist as a model's.

        A template is a register-time prefill, so an unvalidated one is a stored
        instruction to write ``extra_env`` onto every model made from it:
        ``POST /api/models/templates`` followed by ``POST /api/models
        {template_id}`` persisted a hard-locked ``LD_PRELOAD`` in two
        authenticated calls -- a payload ``POST /api/models`` refuses outright,
        and one that then fails the model closed at launch
        (``filter_extra_env``), so the row cannot be loaded again until an
        operator hand-edits it. Refusing here keeps the instruction from being
        stored at all; ``create_model`` refuses the merged value as well, the
        same belt and braces #256 needed for ``trust_remote_code``.

        Templates have no backend axis, so the check is against the union of
        every backend's allowlist: which one a template ends up serving is
        decided by the register body, and holding a template to the *default*
        backend's list would make a llama.cpp-only key unsavable. The
        per-backend rule is still enforced on the merged value at register,
        where the backend is known. Hard-locked keys are global and refused
        here either way -- which is the key this door exists to stop.
        """
        validate_extra_env_for_any_backend(self.extra_env)
        return self


class TryStackRequest(BaseModel):
    channel: str = Field(..., min_length=1)
    vllm_version: str = Field(..., min_length=1)
    image: str | None = None


class TryStackResult(BaseModel):
    result: Literal["ok", "failed"]
    error: str | None = None


class ModelEngine(BaseModel):
    """The pinned engine; ``null`` on a model until a channel is pinned."""

    channel: str
    vllm_version: str | None
    image: str | None


class LayoutNotice(BaseModel):
    """What the boot-time parallel-layout reconcile did to (or could not do for) a row (#286)."""

    level: Literal["info", "warning"]
    message: str


class TokenCountingOut(BaseModel):
    """How a model's tokens are counted (#369). Admin-only; never on a key-holder view."""

    mode: Literal["tokenizer", "engine", "estimate"]
    reason: str
    # ``<kind>:<ref>``: ``repo:<id>@<rev>``, ``path:<dir>`` or ``engine:<dialect>``; null for estimate.
    source: str | None = None


class ModelOut(BaseModel):
    """One model as GET /api/models and GET /api/models/{id} return it.

    Mirrors app/models/serialisation.py::_serialise field for field
    (tests/unit/models/test_model_serialisation.py compares the two), so the
    OpenAPI spec types what clients actually receive. ``extra="allow"`` keeps
    a column that _serialise publishes before it is declared here in the
    response instead of silently dropping it -- the drift that module exists
    to prevent.
    """

    model_config = ConfigDict(extra="allow")

    id: str
    served_model_name: str
    hf_repo: str
    hf_revision: str
    gpu_indices: list[int]
    tensor_parallel_size: int | None
    dtype: str | None
    max_model_len: int | None
    gpu_memory_utilization: float
    trust_remote_code: bool
    extra_args: list[str]
    status: str
    pulled_bytes: int
    pulled_total: int | None
    last_error: str | None
    extra_env: dict[str, str]
    filename: str | None
    parallelism_strategy: str
    max_batch_size: int
    hf_config_repo: str | None
    tokenizer_repo: str | None
    supports_tools: bool | None
    supports_vision: bool | None
    supports_reasoning: bool | None
    backend: str
    mmproj_filename: str | None
    n_gpu_layers: int | None
    data_parallel_size: int
    dp_affinity_enabled: bool
    dp_spill_threshold: int | None
    thinking_policy: ThinkingPolicy
    prompt_shaping: bool
    kv_store: KvStore
    kv_store_weight: int
    reasoning_budget: int | None
    reasoning_budget_mode: ReasoningBudgetMode
    reasoning_effort_budgets: dict[str, int] | None
    cache_tier: CacheTier
    cache_min_tokens: int
    cache_max_gb: int
    # Whether the chat template branches on enable_thinking; None = template unreadable.
    thinking_policy_supported: bool | None
    layout_notice: LayoutNotice | None
    engine: ModelEngine | None
    # The bare ``engine_vllm_version`` column: a bundled install id when the model has
    # no ``engine_channel`` (``engine`` is null then), else the pinned upstream tag.
    engine_vllm_version: str | None
    # The values for the engine module's own settings; null for a built-in engine.
    engine_settings: dict[str, Any] | None
    # #369: null until the model's first count since it was loaded.
    token_counting: TokenCountingOut | None = None
    # The engine module version this model is pinned to; null = the module's newest release
    # (and always null for a built-in engine).
    engine_module_version: str | None
    # Non-null when the model's engine is not installed ("engine module 'x' not installed"):
    # the row stays readable, and a load of it is refused.
    engine_error: str | None
    # Computed from the backend: "isolated" when an isolated key may use the model,
    # "unsupported" when its engine cannot isolate its cache and such a key is refused.
    cache_isolation: Literal["isolated", "unsupported"]


class ModelList(BaseModel):
    models: list[ModelOut]


# ---------------------------------------------------------------------------
# Load-progress (Task 6)
# ---------------------------------------------------------------------------
#
# ``GET /api/models/{model_id}/load-progress`` and ``GET /api/models/
# load-progress`` serialise lmw's load-progress snapshots (its load runner's
# tracker and stall verdict, lmw/src/engine/load/) into the pydantic response
# models below.  The UI polls these every ~2 s to draw the
# step checklist with progress bars and vital signs while a model loads.


class StepOut(BaseModel):
    """One step in the load-progress checklist.

    ``status`` is ``done`` when the tracker says the step ended; ``running``
    for the first not-done step that has started (or the first not-done step
    if none started) while the load is progressing; ``stalled`` for that same
    step when the verdict is not progressing; ``pending`` for the rest;
    ``skipped`` for a step the engine never reports (e.g. TUNE on a model
    with no AutoTuner) once a later step has started.
    ``duration_s`` is set when the step has ended; ``elapsed_s`` when it is
    running.  ``count`` / ``total`` come from the step's counter progress
    (WEIGHTS shards, GRAPHS, TUNE AutoTuner).  ``usual_s`` is the historical
    per-step duration from Task 7's history, or ``None`` when no history
    exists yet.  ``detail`` carries step-specific extra text (e.g.
    "trtllm_fp4_block_scale_moe · op 2" for TUNE).
    """

    key: str
    label: str
    status: Literal["done", "running", "pending", "stalled", "skipped"]
    duration_s: float | None = None
    elapsed_s: float | None = None
    count: int | None = None
    total: int | None = None
    usual_s: float | None = None
    detail: str | None = None


class VitalsPointOut(BaseModel):
    """One point of the vitals time series.

    ``t_s`` is seconds since load start.  ``cpu_cores`` is the cores busy since
    the previous sample (``None`` for the first point or when a sample is
    missing).  ``gpu_mem_mib`` is the GPU memory used, ``None`` when the probe
    failed.
    """

    t_s: float
    cpu_cores: float | None = None
    gpu_mem_mib: int | None = None


class VitalsOut(BaseModel):
    """Vital signs for a load, as a time series of up to 120 points.

    ``series`` is one point per vitals sample (downsampled to ≤ 120 evenly
    spaced points plus the newest).  Each point has ``t_s`` (seconds since
    load start), ``cpu_cores`` (cores busy between consecutive samples,
    ``ΔCPU-s / Δt``; ``None`` for the first point or when a sample is
    missing), and ``gpu_mem_mib`` (GPU memory used, in MiB; ``None`` when the
    probe failed).  ``gpu_mem_total_mib`` is the summed capacity of the
    model's GPUs, or ``None`` when not known (e.g. the docker driver).
    ``log_quiet_normal`` is true when the log has been quiet for > 60 s
    while CPU or GPU memory still moved in the last minute — a "slow but
    alive" signal.
    """

    series: list[VitalsPointOut]
    last_log_age_s: float | None = None
    last_log_line: str | None = None
    log_quiet_normal: bool
    gpu_mem_total_mib: int | None = None
    #: False only when the engine driver cannot attribute GPU memory (docker).
    gpu_mem_supported: bool = True


class LoadProgressOut(BaseModel):
    """The load-progress snapshot for one active model load.

    ``state`` is ``progressing`` when no verdict has evaluated yet (verdict is
    ``None``) or the policy says progressing; ``stalled`` / ``give_up`` come
    from the verdict.  ``give_up_at`` is the wall-clock datetime the load will
    be given up at if nothing moves.  ``ready_eta`` is only set when
    ``usual_total_s`` is known (Task 7's history); otherwise ``None``.
    """

    model_id: str
    backend: str
    layout: str | None = None
    elapsed_s: float
    state: Literal["progressing", "stalled", "give_up"]
    stalled_for_s: float
    give_up_at: datetime | None = None
    reason: str | None = None
    hint: str | None = None
    usual_total_s: float | None = None
    ready_eta: datetime | None = None
    current_step: str
    steps: list[StepOut]
    vitals: VitalsOut
