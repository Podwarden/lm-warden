//! Admin tokens and sign-in sessions, read from the database the Python app writes
//! (`app/db/repos/tokens.py`, `app/auth/sessions.py`).
//!
//! An `api_tokens` row is found by the SHA-256 hex of the secret (`hash_token`). Its
//! refusal ladder is `app/auth/deps.py::token_refusal`, at SQLite's `datetime('now')`
//! (the `YYYY-MM-DD HH:MM:SS` UTC string the app compares with): expired
//! (`expires_at <= now`) 401, revoked (`revoked_at <= now`; a FUTURE `revoked_at` is a
//! refresh's grace window and still works) 401, paused 403 -- the dead states first.
//!
//! Read only: Python stamps `last_used_at` on a successful use
//! (`TokenRepo.touch_last_used`); the verifier never does, so a token used only on Rust
//! routes shows the last time it was used on a Python route.

use rusqlite::{Connection, OptionalExtension};
use sha2::{Digest, Sha256};

/// The columns of an `api_tokens` row that the refusal ladder reads.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokenRow {
    pub id: String,
    pub scope: String,
    pub created_by: Option<String>,
    pub expires_at: Option<String>,
    pub revoked_at: Option<String>,
    pub paused: bool,
}

/// `hash_token`: the stored form of a secret.
pub fn hash_token(plaintext: &str) -> String {
    super::hex(&Sha256::digest(plaintext.as_bytes()))
}

/// `find_by_plaintext`, with the database's `now` for the ladder.
pub fn find_by_plaintext(
    conn: &Connection,
    plaintext: &str,
) -> rusqlite::Result<Option<(TokenRow, String)>> {
    conn.query_row(
        "SELECT id, scope, created_by, expires_at, revoked_at, paused_at IS NOT NULL, \
         datetime('now') FROM api_tokens WHERE hash = ?1",
        [hash_token(plaintext)],
        |r| {
            Ok((
                TokenRow {
                    id: r.get(0)?,
                    scope: r.get(1)?,
                    created_by: r.get(2)?,
                    expires_at: r.get(3)?,
                    revoked_at: r.get(4)?,
                    paused: r.get(5)?,
                },
                r.get(6)?,
            ))
        },
    )
    .optional()
}

/// `token_refusal`: why `row` may not be used at `now`, as (status, detail).
pub fn refusal(row: &TokenRow, now: &str) -> Option<(u16, &'static str)> {
    if row.expires_at.as_deref().is_some_and(|e| e <= now) {
        return Some((401, "token expired"));
    }
    if row.revoked_at.as_deref().is_some_and(|r| r <= now) {
        return Some((401, "token revoked"));
    }
    if row.paused {
        return Some((403, "token paused"));
    }
    None
}

/// `AuthSessions.is_active(sid, kind="admin", subject=...)`: an admin sign-in that has not
/// ended. Python answers from memory, loaded from and written through to this table; the
/// row is the same fact.
pub fn session_active(conn: &Connection, sid: &str, subject: &str) -> rusqlite::Result<bool> {
    conn.query_row(
        "SELECT 1 FROM auth_sessions WHERE sid = ?1 AND kind = 'admin' AND subject = ?2 \
         AND revoked_at IS NULL",
        [sid, subject],
        |_| Ok(()),
    )
    .optional()
    .map(|r| r.is_some())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row() -> TokenRow {
        TokenRow {
            id: "t1".into(),
            scope: "admin".into(),
            created_by: Some("admin".into()),
            expires_at: None,
            revoked_at: None,
            paused: false,
        }
    }

    #[test]
    fn hash_is_sha256_hex() {
        // hashlib.sha256(b"vwa_x").hexdigest()
        assert_eq!(
            hash_token("vwa_x"),
            "5e5deb0258bc45535e3f0912de8a6906278306d5c6e4c269e167ab41eb5f1e40"
        );
    }

    #[test]
    fn the_ladder_dead_states_first() {
        let now = "2026-12-07 12:00:00";
        assert_eq!(refusal(&row(), now), None);
        let mut r = row();
        r.expires_at = Some(now.into());
        r.paused = true;
        assert_eq!(refusal(&r, now), Some((401, "token expired")));
        let mut r = row();
        r.revoked_at = Some(now.into());
        assert_eq!(
            refusal(&r, now),
            Some((401, "token revoked")),
            "<= is load-bearing"
        );
        r.revoked_at = Some("2026-12-07 12:00:01".into());
        assert_eq!(
            refusal(&r, now),
            None,
            "a future revoked_at is the grace window"
        );
        r.paused = true;
        assert_eq!(refusal(&r, now), Some((403, "token paused")));
    }

    #[test]
    fn rows_and_sessions_from_the_tables() {
        let conn = Connection::open_in_memory().unwrap();
        conn.execute_batch(
            "CREATE TABLE api_tokens (id TEXT, hash TEXT, scope TEXT, created_by TEXT, \
             expires_at TEXT, revoked_at TEXT, paused_at TEXT);
             CREATE TABLE auth_sessions (sid TEXT PRIMARY KEY, kind TEXT NOT NULL, \
             subject TEXT NOT NULL, created_at REAL NOT NULL, revoked_at REAL);
             INSERT INTO auth_sessions VALUES ('s1', 'admin', 'admin', 0, NULL), \
             ('s2', 'admin', 'admin', 0, 5), ('s3', 'key', 'admin', 0, NULL);",
        )
        .unwrap();
        conn.execute(
            "INSERT INTO api_tokens VALUES ('t1', ?1, 'admin', 'admin', NULL, NULL, '2026-01-01')",
            [hash_token("vwa_secret")],
        )
        .unwrap();
        let (r, now) = find_by_plaintext(&conn, "vwa_secret").unwrap().unwrap();
        assert_eq!(r.id, "t1");
        assert!(r.paused);
        assert_eq!(now.len(), 19);
        assert!(find_by_plaintext(&conn, "vwa_other").unwrap().is_none());
        assert!(session_active(&conn, "s1", "admin").unwrap());
        assert!(!session_active(&conn, "s1", "someone").unwrap());
        assert!(!session_active(&conn, "s2", "admin").unwrap(), "ended");
        assert!(
            !session_active(&conn, "s3", "admin").unwrap(),
            "a key holder's"
        );
        assert!(!session_active(&conn, "nope", "admin").unwrap());
    }
}
