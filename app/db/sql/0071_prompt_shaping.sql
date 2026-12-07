-- 0071_prompt_shaping.sql
--
-- The prompt shaping stage (app/proxy/shaping.py, #363) can be turned off per key, per model
-- and for the install, and its record is kept on the history row.
--
-- api_tokens.prompt_shaping_admin_off   1 = the admin switched optional shaping off for this key
-- api_tokens.prompt_shaping_holder_off  1 = the key's holder switched it off (their own switch)
-- models.prompt_shaping                 0 = optional shaping off for this model (default on)
-- request_history.shape                 JSON {"rules": [...], "cache_rules": [...], "skipped": [...]},
--                                       NULL when no rule applied and none was skipped
--
-- Defaults change nothing for an existing install. The install-wide switch is the runtime
-- setting `prompt_shaping` (settings KV, absent = on), so it needs no column.
-- Rollback: ALTER TABLE ... DROP COLUMN for each of the four.
ALTER TABLE api_tokens ADD COLUMN prompt_shaping_admin_off INTEGER NOT NULL DEFAULT 0;
ALTER TABLE api_tokens ADD COLUMN prompt_shaping_holder_off INTEGER NOT NULL DEFAULT 0;
ALTER TABLE models ADD COLUMN prompt_shaping INTEGER NOT NULL DEFAULT 1;
ALTER TABLE request_history ADD COLUMN shape TEXT;
