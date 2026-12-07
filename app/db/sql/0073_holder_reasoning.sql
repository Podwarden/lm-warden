-- 0073_holder_reasoning.sql
--
-- The key holder's own reasoning settings, under the admin's cap (0068).
--
-- api_tokens.holder_reasoning_budget  the holder's own thinking budget, in tokens; NULL = none.
--                                     The holder cannot save one above api_tokens.reasoning_budget
--                                     (the admin's cap); the admin can, and a cap lowered later
--                                     can leave one above it. The proxy takes min() of the two.
-- api_tokens.holder_reasoning_effort  the reasoning level a request on this key gets when it
--                                     names none ('minimal' | 'low' | 'medium' | 'high'); NULL = none.
--
-- The admin may set both too. Rollback: ALTER TABLE api_tokens DROP COLUMN on each.
ALTER TABLE api_tokens ADD COLUMN holder_reasoning_budget INTEGER;
ALTER TABLE api_tokens ADD COLUMN holder_reasoning_effort TEXT;
