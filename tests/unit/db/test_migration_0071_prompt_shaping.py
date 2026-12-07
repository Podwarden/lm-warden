"""Migration 0071: the prompt-shaping opt-out columns and the history record (#363)."""

import sqlite3

from app.db.database import open_db
from app.db.migrations import apply_migrations


async def test_defaults_read_back(tmp_data_dir):
    path = tmp_data_dir / "vllm-warden.db"
    async with open_db(path) as db:
        await apply_migrations(db)
    with sqlite3.connect(path) as c:
        c.execute(
            "INSERT INTO api_tokens(id, name, prefix, hash, scope) VALUES ('t','t','vw_a','h','inference')"
        )
        c.execute(
            "INSERT INTO models(id, served_model_name, hf_repo, hf_revision, gpu_indices, "
            "tensor_parallel_size, dtype, max_model_len, gpu_memory_utilization, trust_remote_code, "
            "extra_args, status, pulled_bytes, extra_env) VALUES "
            "('m','m','a/b','main','[0]',1,'auto',2048,0.9,0,'[]','registered',0,'{}')"
        )
        assert c.execute(
            "SELECT prompt_shaping_admin_off, prompt_shaping_holder_off FROM api_tokens"
        ).fetchone() == (0, 0)
        assert c.execute("SELECT prompt_shaping FROM models").fetchone() == (1,)
        info = {r[1]: r for r in c.execute("PRAGMA table_info(request_history)")}
        assert info["shape"][2] == "TEXT" and info["shape"][3] == 0 and info["shape"][4] is None
