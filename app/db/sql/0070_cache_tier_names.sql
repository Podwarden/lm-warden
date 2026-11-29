-- 0070_cache_tier_names.sql
--
-- The slot disk tier's settings take their engine-neutral names (unified cache manager,
-- app/tiering): the same three settings will serve every engine's tier.
--
-- models.slot_disk_tier        -> models.cache_tier        'on' | 'auto' | 'off' (on == auto)
-- models.slot_disk_min_tokens  -> models.cache_min_tokens
-- models.slot_disk_max_gb      -> models.cache_max_gb
--
-- The old names stay accepted by the API for one release. Values are unchanged.
-- Rollback: ALTER TABLE ... RENAME COLUMN back.
ALTER TABLE models RENAME COLUMN slot_disk_tier TO cache_tier;
ALTER TABLE models RENAME COLUMN slot_disk_min_tokens TO cache_min_tokens;
ALTER TABLE models RENAME COLUMN slot_disk_max_gb TO cache_max_gb;
