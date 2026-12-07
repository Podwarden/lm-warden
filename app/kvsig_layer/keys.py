"""The LM Warden network key: 32 random bytes persisted next to the database.

Every content id is an HMAC under this key, so regenerating it would change
every id. A missing file is created; an empty or corrupt one is an error.

The file is ``kvsig_network_key`` in the ``v1:<hex>`` format. The KV-tier
daemon (``lmw_kv``) reads the same file for its block keys and isolation
scopes, so re-keying it would drop every stored KV block.

Installs from before the kvsig naming have the same secret under
``LEGACY_KEY_FILENAME``. On first start the new name is created as a hard link
to it (one file, two names, the same secret), and the old name is left in
place so a release that still reads it finds the same key and KV blocks. That
covers the key only: migrations go forward only (0072 renames columns), so a
rollback also needs the database as it was before the upgrade. Where hard links
are not available the bytes are copied instead.

The kvsig *epoch* is separate from the file format: the same secret is the
kvsig key at ``KEY_EPOCH``, and ids carry that epoch as their first byte.
"""

from __future__ import annotations

import errno
import os
import secrets
import tempfile
import time
from pathlib import Path

from kvsig import Key, KeyRing

#: Name on disk.
KEY_FILENAME = "kvsig_network_key"
#: The name releases before the kvsig naming used for the same file. Read only
#: to adopt its secret (see the module docstring); never written.
LEGACY_KEY_FILENAME = "cobs2_network_key"
#: The kvsig key epoch. Epoch 1 was the earlier in-tree implementation, whose
#: ids are not comparable with the kvsig package's; every id minted from here on
#: starts with byte 0x02 (hex "02..."), so old and new rows are told apart at a
#: glance.
KEY_EPOCH = 2

#: The type the layer passes around for "the network key".
NetworkKey = Key
_LINK_UNSUPPORTED = {
    errno.EPERM,
    errno.EACCES,
    errno.ENOTSUP,
    errno.EOPNOTSUPP,
    errno.ENOSYS,
    errno.EMLINK,
    errno.EXDEV,
}


def _parse(path: Path) -> Key:
    bad = RuntimeError(
        f"network key file {path} is empty or corrupt; restore it from backup "
        "(deleting it changes every conversation id)"
    )
    try:
        lines = path.read_text(encoding="utf-8").strip().splitlines()
    except (UnicodeDecodeError, OSError):
        raise bad from None
    if not lines:
        raise bad
    version, sep, hexkey = lines[0].strip().partition(":")
    if version != "v1" or not sep:
        raise bad
    try:
        key = bytes.fromhex(hexkey)
    except ValueError:
        raise bad from None
    if len(key) != 32:
        raise bad
    return Key(KEY_EPOCH, key)


def _parse_retry(path: Path) -> Key:
    """Parse, retrying briefly: a racing starter may be mid-write."""
    for _ in range(20):
        try:
            return _parse(path)
        except RuntimeError:
            time.sleep(0.05)
    return _parse(path)


def network_key_path(db_path: Path) -> Path:
    """Where the network key lives: ``KEY_FILENAME`` next to the DB."""
    return db_path.parent / KEY_FILENAME


def _adopt_legacy(path: Path, legacy: Path) -> None:
    """Give the legacy file's secret the current name, keeping the legacy name.

    A hard link first (atomic: the new name appears complete or not at all);
    where links are unsupported, an exclusive create with the same bytes. A
    racing starter that got there first is fine: both hold the same secret."""
    _parse(legacy)  # refuse to adopt an empty or corrupt file under a new name
    try:
        os.link(legacy, path)
        return
    except FileExistsError:
        return
    except OSError as e:
        if e.errno not in _LINK_UNSUPPORTED:
            raise
    data = legacy.read_bytes()
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        return
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def load_or_create_network_key(db_path: Path) -> Key:
    path = network_key_path(db_path)
    if path.exists():
        return _parse_retry(path)
    legacy = db_path.parent / LEGACY_KEY_FILENAME
    if legacy.exists():
        _adopt_legacy(path, legacy)
        return _parse_retry(path)
    if not db_path.parent.exists():
        raise RuntimeError(f"cannot persist network key: data dir {db_path.parent} missing")
    key = secrets.token_bytes(32)
    fd, tmp_name = tempfile.mkstemp(dir=db_path.parent, prefix=f".{KEY_FILENAME}.")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w") as f:
            os.fchmod(f.fileno(), 0o600)
            f.write(f"v1:{key.hex()}\n")
            f.flush()
            os.fsync(f.fileno())
        try:
            os.link(tmp, path)
        except FileExistsError:
            return _parse_retry(path)  # another starter won the race: use its key
        except OSError as e:
            if e.errno not in _LINK_UNSUPPORTED:
                raise
            # no hard links on this filesystem: exclusive create + write instead
            try:
                efd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            except FileExistsError:
                return _parse_retry(path)
            try:
                with os.fdopen(efd, "w") as f:
                    f.write(f"v1:{key.hex()}\n")
                    f.flush()
                    os.fsync(f.fileno())
            except BaseException:
                path.unlink(missing_ok=True)
                raise
    finally:
        tmp.unlink(missing_ok=True)
    try:
        dfd = os.open(db_path.parent, os.O_RDONLY)
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)
    except OSError:
        pass
    return Key(KEY_EPOCH, key)


class FileKeyProvider:
    """kvsig's ``KeyProvider`` over the key file: one key, the current epoch.

    A rotation (or the HA cluster key) would add the older epochs to
    ``accepted`` here; nothing in LM Warden looks ids up across epochs yet,
    because the lineage is in memory and stored ids are only ever history."""

    def __init__(self, db_path: Path) -> None:
        self._ring = KeyRing(load_or_create_network_key(db_path))

    def ring(self) -> KeyRing:
        return self._ring
