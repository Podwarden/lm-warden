-- 0074_model_engine_settings.sql
--
-- models.engine_settings  the model's values for an engine module's own settings, as a JSON
--                         object (NULL = none given: the module's defaults apply). Only a model
--                         whose backend is an installed template engine module may carry one;
--                         the writer checks it with the module before it is stored.
--
-- Existing rows keep NULL and nothing changes for them.
-- Rollback: ALTER TABLE models DROP COLUMN engine_settings.
ALTER TABLE models ADD COLUMN engine_settings TEXT;
