"""Installs from before the kvsig naming keep their network key.

The secret lived under ``LEGACY_KEY_FILENAME``. The new name must carry the SAME
secret (every id and every stored KV block depends on it), and the old name
must stay so a rollback to a release that reads it finds the same key.
"""

import errno
import os

import pytest

from app.kvsig_layer import keys
from app.kvsig_layer.keys import (
    KEY_FILENAME,
    LEGACY_KEY_FILENAME,
    load_or_create_network_key,
    network_key_path,
)

SECRET = "ab" * 32


def _db(tmp_path):
    return tmp_path / "vllm-warden.db"


def test_legacy_file_is_adopted_under_the_new_name_and_kept(tmp_path):
    legacy = tmp_path / LEGACY_KEY_FILENAME
    legacy.write_text(f"v1:{SECRET}\n")
    os.chmod(legacy, 0o600)

    key = load_or_create_network_key(_db(tmp_path))

    new = network_key_path(_db(tmp_path))
    assert new.name == KEY_FILENAME
    assert key.secret == bytes.fromhex(SECRET)
    assert legacy.exists(), "the legacy name stays for rollbacks"
    assert os.path.samefile(new, legacy), "one file, two names"
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted([KEY_FILENAME, LEGACY_KEY_FILENAME])


def test_new_name_wins_when_both_exist(tmp_path):
    (tmp_path / LEGACY_KEY_FILENAME).write_text(f"v1:{'cd' * 32}\n")
    (tmp_path / KEY_FILENAME).write_text(f"v1:{SECRET}\n")
    assert load_or_create_network_key(_db(tmp_path)).secret == bytes.fromhex(SECRET)


def test_a_corrupt_legacy_file_is_refused_not_adopted(tmp_path):
    (tmp_path / LEGACY_KEY_FILENAME).write_text("garbage\n")
    with pytest.raises(RuntimeError, match=LEGACY_KEY_FILENAME):
        load_or_create_network_key(_db(tmp_path))
    assert not (tmp_path / KEY_FILENAME).exists()


def test_without_hard_links_the_bytes_are_copied(tmp_path, monkeypatch):
    legacy = tmp_path / LEGACY_KEY_FILENAME
    legacy.write_text(f"v1:{SECRET}\n")

    def no_links(src, dst):
        raise OSError(errno.EPERM, "links not supported")

    monkeypatch.setattr(keys.os, "link", no_links)
    key = load_or_create_network_key(_db(tmp_path))

    new = tmp_path / KEY_FILENAME
    assert key.secret == bytes.fromhex(SECRET)
    assert new.read_text() == legacy.read_text()
    assert oct(new.stat().st_mode & 0o777) == "0o600"
    assert legacy.exists()


def test_a_fresh_install_creates_only_the_new_name(tmp_path):
    load_or_create_network_key(_db(tmp_path))
    assert [p.name for p in tmp_path.iterdir()] == [KEY_FILENAME]
