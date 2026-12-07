-- The conversation-identity layer is named kvsig. Its request_history columns, its toolset table and
-- the session index created by 0052 and 0053 under the earlier name take the kvsig name. Renames only:
-- every value is kept, and SQLite rewrites the indexes that cover a renamed column by itself.
ALTER TABLE request_history RENAME COLUMN cobs2_head TO kvsig_head;
ALTER TABLE request_history RENAME COLUMN cobs2_node TO kvsig_node;
ALTER TABLE request_history RENAME COLUMN cobs2_parent_node TO kvsig_parent_node;
ALTER TABLE request_history RENAME COLUMN cobs2_edge TO kvsig_edge;
ALTER TABLE request_history RENAME COLUMN cobs2_reply_msg TO kvsig_reply_msg;
ALTER TABLE request_history RENAME COLUMN cobs2_compaction_request TO kvsig_compaction_request;
ALTER TABLE request_history RENAME COLUMN cobs2_divergence_cause TO kvsig_divergence_cause;
ALTER TABLE request_history RENAME COLUMN cobs2_divergence_cause_own TO kvsig_divergence_cause_own;
ALTER TABLE request_history RENAME COLUMN cobs2_session TO kvsig_session;
ALTER TABLE request_history RENAME COLUMN cobs2_conv TO kvsig_conv;
ALTER TABLE request_history RENAME COLUMN cobs2_shape TO kvsig_shape;
ALTER TABLE request_history RENAME COLUMN cobs2_parent_req TO kvsig_parent_req;
ALTER TABLE request_history RENAME COLUMN cobs2_sess_ref TO kvsig_sess_ref;
ALTER TABLE request_history RENAME COLUMN cobs2_toolset TO kvsig_toolset;

-- SQLite has no RENAME INDEX: drop and recreate under the new name, same definition.
DROP INDEX idx_request_history_cobs2_session;
CREATE INDEX idx_request_history_kvsig_session ON request_history(token_id, kvsig_session, finished_at);

ALTER TABLE cobs2_toolsets RENAME TO kvsig_toolsets;
