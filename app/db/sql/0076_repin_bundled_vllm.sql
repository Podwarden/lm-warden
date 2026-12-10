-- 0076_repin_bundled_vllm.sql
--
-- v2026.12.04.1 replaced the bundled vLLM build 0.34.0rc1.dev1202-pr69165 with
-- 0.34.1rc1.dev248-g8c102bebd (the plain upstream wheel of the same support). A model still
-- pinned to the removed id was refused at load ("bundled vLLM engine ... is not in this image")
-- until an operator re-pinned it by hand. Move those pins to the replacement.
--
-- Other pins and unpinned rows are untouched.
-- Rollback: none needed; the old id names an engine no image carries any more.
UPDATE models
   SET engine_vllm_version = '0.34.1rc1.dev248-g8c102bebd'
 WHERE engine_vllm_version = '0.34.0rc1.dev1202-pr69165';
