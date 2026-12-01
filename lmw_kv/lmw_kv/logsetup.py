"""The daemon's logging: never blocks the daemon, and leaves a file behind.

On d5 the daemon's stdout and stderr were pipes into the api process and nothing read
them into the container log, so its warnings (slow ops, failed promotions, NVMe errors)
were invisible. Two changes: every log record goes through a bounded queue to a listener
thread (a full pipe, or a slow disk, stalls that thread and drops records, never a daemon
op), and the listener writes both to stderr (the api forwards it) and to a size-capped
rotating file in the NVMe directory.
"""

from __future__ import annotations

import logging
import logging.handlers
import queue
from pathlib import Path

FILE_NAME = "lmw-kv-daemon.log"
FILE_BYTES = 20 * 1024 * 1024
FILE_BACKUPS = 3
QUEUE_MAX = 10_000
FORMAT = "%(asctime)s %(levelname)s %(name)s %(message)s"


class DropQueueHandler(logging.handlers.QueueHandler):
    """A ``QueueHandler`` whose ``emit`` never blocks: a full queue drops the record."""

    def __init__(self, q: queue.Queue[logging.LogRecord]) -> None:
        super().__init__(q)
        self.dropped = 0

    def enqueue(self, record: logging.LogRecord) -> None:
        try:
            self.queue.put_nowait(record)
        except queue.Full:
            self.dropped += 1


def stop(listener: logging.handlers.QueueListener) -> None:
    """Stop the listener; with the queue full (output stuck) it just lets the thread go."""
    try:
        listener.stop()
    except queue.Full:
        pass


def setup(
    nvme_dir: Path | None, *, level: int = logging.INFO, stream: logging.Handler | None = None
) -> logging.handlers.QueueListener:
    """Route the root logger through a non-blocking queue; returns the started listener.

    ``nvme_dir`` (None: no file) gets ``FILE_NAME``, rotated at ``FILE_BYTES`` keeping
    ``FILE_BACKUPS`` old files; an unwritable directory only loses the file."""
    fmt = logging.Formatter(FORMAT)
    out = stream if stream is not None else logging.StreamHandler()
    out.setFormatter(fmt)
    handlers: list[logging.Handler] = [out]
    if nvme_dir is not None:
        try:
            fh = logging.handlers.RotatingFileHandler(
                Path(nvme_dir) / FILE_NAME, maxBytes=FILE_BYTES, backupCount=FILE_BACKUPS
            )
            fh.setFormatter(fmt)
            handlers.append(fh)
        except OSError:
            pass
    q: queue.Queue[logging.LogRecord] = queue.Queue(QUEUE_MAX)
    root = logging.getLogger()
    for h in list(root.handlers):
        root.removeHandler(h)
    root.addHandler(DropQueueHandler(q))
    root.setLevel(level)
    listener = logging.handlers.QueueListener(q, *handlers, respect_handler_level=False)
    listener.start()
    return listener
