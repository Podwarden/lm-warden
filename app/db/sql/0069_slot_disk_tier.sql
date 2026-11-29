-- 0069_slot_disk_tier.sql
--
-- EXPERIMENTAL llama.cpp slot disk tier: keep a long session's KV state on disk through
-- llama-server's upstream slot save/restore API, so another client taking the slots does not
-- cost the session a full prefill. ON by default for llama.cpp models (existing rows too; it
-- takes effect at each model's next load), per-model opt-out; no effect on other backends.
--
-- models.slot_disk_tier        'on' | 'off'; adds --slot-save-path to the engine argv (reload-only)
-- models.slot_disk_min_tokens  a session's prefix is saved only when the prompt has at least this many tokens
-- models.slot_disk_max_gb      cap on the saved states of this model, oldest deleted first
--
-- Rollback: SQLite >= 3.35 ALTER TABLE ... DROP COLUMN on each of the three columns.
ALTER TABLE models ADD COLUMN slot_disk_tier TEXT NOT NULL DEFAULT 'on';
ALTER TABLE models ADD COLUMN slot_disk_min_tokens INTEGER NOT NULL DEFAULT 32768;
ALTER TABLE models ADD COLUMN slot_disk_max_gb INTEGER NOT NULL DEFAULT 60;
