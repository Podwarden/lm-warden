"""The api reads the KV daemon's stdout/stderr into its own log, and never lets the pipe fill."""

from __future__ import annotations

import asyncio
import logging
import sys

import pytest

from app.runtime.kv_store import _daemon_level, forward_daemon_output


def test_levels_come_from_the_daemon_line() -> None:
    assert _daemon_level("2026-11-30 01:02:03,456 WARNING lmw_kv.timing slow x") == logging.WARNING
    assert _daemon_level("2026-11-30 01:02:03,456 ERROR lmw_kv.store boom") == logging.ERROR
    assert _daemon_level("2026-11-30 01:02:03,456 INFO lmw_kv.daemon up") == logging.INFO
    assert _daemon_level("Traceback (most recent call last):") == logging.INFO
    assert _daemon_level("") == logging.INFO


async def _run(code: str, log: logging.Logger) -> int:
    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        code,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
        limit=1 << 20,
    )
    drain = asyncio.create_task(forward_daemon_output(proc.stdout, log))
    rc = await asyncio.wait_for(proc.wait(), 30)
    await asyncio.wait_for(drain, 10)
    return rc


@pytest.mark.asyncio
async def test_daemon_lines_reach_the_api_log_prefixed(caplog: pytest.LogCaptureFixture) -> None:
    log = logging.getLogger("app.runtime.kv_store.test")
    caplog.set_level(logging.DEBUG, logger=log.name)
    code = (
        "import sys\n"
        "print('2026-11-30 01:00:00,000 INFO lmw_kv.daemon ready')\n"
        "print('2026-11-30 01:00:01,000 WARNING lmw_kv.timing slow begin_saves: ran 2.00s',"
        " file=sys.stderr)\n"
    )
    assert await _run(code, log) == 0
    got = [(r.levelno, r.getMessage()) for r in caplog.records if r.name == log.name]
    assert (logging.INFO, "lmw_kv.daemon: 2026-11-30 01:00:00,000 INFO lmw_kv.daemon ready") in got
    assert any(
        lv == logging.WARNING and "lmw_kv.daemon:" in m and "slow begin_saves" in m for lv, m in got
    )


@pytest.mark.asyncio
async def test_a_chatty_daemon_never_blocks_on_the_pipe(caplog: pytest.LogCaptureFixture) -> None:
    """Far more output than a pipe holds (64 KiB), incl. one line past the reader's limit:
    the child finishes, nothing is lost but the over-long line's tail, and the reader lives."""
    log = logging.getLogger("app.runtime.kv_store.test2")
    caplog.set_level(logging.DEBUG, logger=log.name)
    code = (
        "import sys\n"
        "for i in range(20000): print('2026-11-30 01:00:00,000 INFO lmw_kv.x line', i)\n"
        "print('x' * (3 << 20))\n"
        "print('2026-11-30 01:00:02,000 ERROR lmw_kv.x the last line')\n"
    )
    assert await _run(code, log) == 0
    msgs = [r.getMessage() for r in caplog.records if r.name == log.name]
    assert sum("INFO lmw_kv.x line" in m for m in msgs) == 20000
    assert any("ERROR lmw_kv.x the last line" in m for m in msgs)


@pytest.mark.asyncio
async def test_no_stream_is_a_no_op() -> None:
    await forward_daemon_output(None, logging.getLogger("x"))
