"""What Prompt Lens may do with request text: the ``LMW_LENS_POLICY`` the app starts with.

``lmw`` sets the variable for the app it starts (lmw/src/edition_context.rs, ``LensPolicy``):

* unset, empty or ``stored``: text is stored, and an admin sees it. Today's behaviour, and what
  the app does when it runs without ``lmw`` (unit tests, the python contract target);
* ``holder-memory:<seconds>``, an integer from 1 to 86400: memory-only. Text is held in memory
  for that window after the request, only its key holder sees it, and nothing writes it to
  disk: the kept-capture writer, debug capture and the content log are off.

Any other value stops the app at start-up. It never falls back to ``stored``: a policy the app
does not understand must not quietly store text.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

ENV = "LMW_LENS_POLICY"
#: The longest memory-only window, in seconds: a day.
MAX_WINDOW_S = 86_400

PARSE_ERROR = (
    "LMW_LENS_POLICY={raw!r} is not understood: "
    "expected 'stored' or 'holder-memory:<seconds>' (1 to 86400)"
)
KEEP_REFUSED = (
    "keep_captures is not available in this edition: Prompt Lens text is kept in memory only"
)
CAPTURE_REFUSED = (
    "debug capture is not available in this edition: request text is not written to disk"
)
CONTENT_LOG_IGNORED = (
    "VW_CONTENT_LOG_ENABLED is ignored: this edition does not write request text to disk"
)
ADMIN_TEXT_REFUSED = "Prompt Lens text is shown only to the key's holder in this edition"
#: The admin's Settings note under memory-only (``GET /api/admin/prompt-lens/status``).
ADMIN_MEMORY_NOTE = "This edition keeps Prompt Lens in memory only."
#: The key holder's capture note under memory-only (``holder_note``); ``{window}`` is the
#: policy's window in minutes.
HOLDER_NOTE = (
    "Prompt Lens keeps this key's requests in server memory for {window} only. Nothing is "
    "written to disk, and the platform's admins do not see the text. You only ever see "
    "captures of requests made with your key."
)

#: ASCII digits only, no sign, space or leading zero: the form lmw writes.
_MEMORY = re.compile(r"holder-memory:([1-9][0-9]*)", re.ASCII)


@dataclass(frozen=True)
class LensPolicy:
    memory_only: bool
    #: The memory-only window in seconds; None when stored.
    window_s: float | None
    admin_sees_text: bool


STORED = LensPolicy(memory_only=False, window_s=None, admin_sees_text=True)


def parse(raw: str | None) -> LensPolicy:
    """The policy ``raw`` names. Raises ValueError(PARSE_ERROR) for anything else."""
    if raw is None or raw == "" or raw == "stored":
        return STORED
    m = _MEMORY.fullmatch(raw)
    if m is not None:
        secs = int(m.group(1))
        if secs <= MAX_WINDOW_S:
            return LensPolicy(memory_only=True, window_s=float(secs), admin_sees_text=False)
    raise ValueError(PARSE_ERROR.format(raw=raw))


def from_env(env: Mapping[str, str] | None = None) -> LensPolicy:
    """The policy in ``env`` (``os.environ`` by default)."""
    return parse((os.environ if env is None else env).get(ENV))


def policy_of(app: Any) -> LensPolicy:
    """The policy the app started with (``app.state.lens_policy``). When it was not set (a
    partial test app, a sub-app, a reset ``app.state``), the process env's policy
    (:func:`from_env`, as ``prompt_logging.memory_only`` reads it): STORED when
    ``LMW_LENS_POLICY`` is unset, never a laxer policy than the process runs under."""
    policy = getattr(getattr(app, "state", None), "lens_policy", None)
    return policy if isinstance(policy, LensPolicy) else from_env()


def window_minutes(window_s: float) -> str:
    """``window_s`` in minutes for a reader: "15 minutes", "1 minute", "1.5 minutes"."""
    minutes = round(window_s / 60, 2)
    return f"{minutes:g} minute" + ("" if minutes == 1 else "s")


def holder_note(policy: LensPolicy) -> str | None:
    """The key holder's capture note under memory-only; None when stored (the caller keeps
    its own note)."""
    if not policy.memory_only or policy.window_s is None:
        return None
    return HOLDER_NOTE.format(window=window_minutes(policy.window_s))
