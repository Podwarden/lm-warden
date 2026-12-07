//! Forward-only SQLite schema migrations: a port of app/db/migrations.py.
//!
//! Every `*.sql` file in the SQL directory is applied exactly once, in
//! lexicographic filename order, and recorded by filename in
//! `schema_migrations`. Each file's statements and its `schema_migrations` row
//! commit together inside one `BEGIN IMMEDIATE` transaction (#231), so an
//! interruption leaves the file wholly applied or not applied at all.
//!
//! Both runners must leave a database in exactly the same state, so every rule
//! here follows the Python one, including the parts that look incidental: the
//! file is read the way `Path.read_text` reads it (universal newlines), it is
//! split with SQLite's own `sqlite3_complete`, each chunk runs the way
//! `sqlite3.Connection.execute` runs it (prepared, stepped once, a chunk with
//! no SQL is a no-op), and `temp.migration_context.fresh` says whether
//! `schema_migrations` was empty before the call (0057 reads it).

use std::collections::HashSet;
use std::fmt;
use std::fs;
use std::path::Path;

use rusqlite::types::Value;
use rusqlite::{params, Connection};

use crate::db::execute_once;

/// Statements that must never appear in a migration file, because they would
/// break the per-file transaction (see `_TRANSACTION_HOSTILE` in migrations.py).
const TRANSACTION_HOSTILE: [&str; 8] = [
    "pragma", "vacuum", "begin", "commit", "end", "rollback", "attach", "detach",
];

#[derive(Debug)]
pub enum MigrateError {
    /// `file` contains a statement starting with `keyword` (lowercase), which
    /// cannot run inside the per-migration transaction.
    Hostile {
        file: String,
        keyword: String,
    },
    /// A statement failed. `file` is empty when the failure came before any
    /// migration file, while preparing `schema_migrations` and the context table.
    Sql {
        file: String,
        source: rusqlite::Error,
    },
    Io(std::io::Error),
}

impl fmt::Display for MigrateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Hostile { file, keyword } => write!(
                f,
                "migration {file} contains a '{}' statement, which cannot run inside the \
                 per-migration transaction that makes migrations atomic (#231). Rewrite the \
                 migration without it, or handle it deliberately outside apply_migrations()",
                keyword.to_uppercase()
            ),
            Self::Sql { file, source } if file.is_empty() => {
                write!(f, "preparing schema_migrations: {source}")
            }
            Self::Sql { file, source } => write!(f, "migration {file}: {source}"),
            Self::Io(e) => write!(f, "reading migrations: {e}"),
        }
    }
}

impl std::error::Error for MigrateError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Hostile { .. } => None,
            Self::Sql { source, .. } => Some(source),
            Self::Io(e) => Some(e),
        }
    }
}

impl From<std::io::Error> for MigrateError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

/// Python's `str.isspace`: Unicode White_Space plus the four ASCII separators
/// U+001C..U+001F, which Python counts as space and Rust does not.
fn py_isspace(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

/// Python's `str.isalpha` (categories L*). Rust's Alphabetic also takes in
/// letter numbers (Nl), which `is_numeric` excludes again; the remaining gap is
/// Other_Alphabetic, a few non-ASCII marks and symbols that no SQL keyword uses.
fn py_isalpha(c: char) -> bool {
    c.is_alphabetic() && !c.is_numeric()
}

/// First real SQL keyword of `statement`, lowercased; "" for a chunk that is
/// only whitespace and comments. Mirrors `_leading_keyword`.
pub fn leading_keyword(stmt: &str) -> String {
    // Byte offsets are safe to step over: every delimiter searched for is ASCII,
    // and an ASCII byte never occurs inside a multi-byte UTF-8 sequence.
    let n = stmt.len();
    let mut i = 0;
    while i < n {
        let rest = &stmt[i..];
        let c = rest
            .chars()
            .next()
            .expect("i is on a char boundary below n");
        if py_isspace(c) {
            i += c.len_utf8();
        } else if rest.starts_with("--") {
            i = match rest.find('\n') {
                Some(nl) => i + nl + 1,
                None => n,
            };
        } else if let Some(body) = rest.strip_prefix("/*") {
            i = match body.find("*/") {
                Some(end) => i + 2 + end + 2,
                None => n,
            };
        } else {
            break;
        }
    }
    stmt[i..]
        .chars()
        .take_while(|&c| py_isalpha(c) || c == '_')
        .collect::<String>()
        .to_lowercase()
}

/// `sqlite3_complete` over `buf`, which must hold no NUL.
fn complete(buf: &str) -> bool {
    let mut cbuf = Vec::with_capacity(buf.len() + 1);
    cbuf.extend_from_slice(buf.as_bytes());
    cbuf.push(0);
    // SAFETY: `cbuf` ends in the NUL just pushed and holds no other (the caller
    // checks), so it is a valid C string that outlives the call, and
    // sqlite3_complete only reads it.
    let rc = unsafe { rusqlite::ffi::sqlite3_complete(cbuf.as_ptr().cast()) };
    rc != 0
}

/// Splits a migration file into individually executable statements, cutting at
/// each `;` where SQLite's own `sqlite3_complete` says the statement is whole
/// (comment-, literal- and trigger-body-aware). Mirrors `_split_statements`.
///
/// Text with a NUL byte in it cannot be handed to SQLite; Python's
/// `complete_statement` raises on it, and `apply_migrations` refuses such a
/// file before it gets here. Here a buffer holding a NUL never counts as complete.
pub fn split_statements(sql: &str) -> Vec<String> {
    let mut statements = Vec::new();
    let mut buf = String::new();
    let mut has_nul = false;
    for ch in sql.chars() {
        buf.push(ch);
        has_nul |= ch == '\0';
        if ch == ';' && !has_nul && complete(&buf) {
            statements.push(std::mem::take(&mut buf));
        }
    }
    // Trailing text after the final semicolon is kept only if it is an actual
    // statement (one that forgot its semicolon), so it fails as SQL rather than
    // being dropped silently.
    if !leading_keyword(&buf).is_empty() {
        statements.push(buf);
    }
    statements
}

/// The file as `Path.read_text(encoding="utf-8")` returns it: strict UTF-8 and
/// universal newlines (`\r\n` and a lone `\r` both become `\n`).
fn read_text(path: &Path) -> std::io::Result<String> {
    let raw = fs::read_to_string(path)?;
    if !raw.contains('\r') {
        return Ok(raw);
    }
    Ok(raw.replace("\r\n", "\n").replace('\r', "\n"))
}

/// The `*.sql` names in `sql_dir`, sorted as Python sorts them (by code point,
/// which is UTF-8 byte order). Like `Path.glob`, a dotfile counts.
fn migration_files(sql_dir: &Path) -> std::io::Result<Vec<String>> {
    let mut names = Vec::new();
    for entry in fs::read_dir(sql_dir)? {
        let name = entry?.file_name().into_string().map_err(|raw| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("migration file name is not UTF-8: {raw:?}"),
            )
        })?;
        if name.ends_with(".sql") {
            names.push(name);
        }
    }
    names.sort();
    Ok(names)
}

fn setup(conn: &Connection) -> rusqlite::Result<HashSet<String>> {
    // Byte for byte the text migrations.py sends: SQLite stores it verbatim in
    // sqlite_master, so a fresh database records it as written here.
    execute_once(
        conn,
        concat!(
            "CREATE TABLE IF NOT EXISTS schema_migrations (",
            "  filename TEXT PRIMARY KEY,",
            "  applied_at TEXT NOT NULL DEFAULT (datetime('now'))",
            ")"
        ),
    )?;
    // Every row counts towards "not fresh", whatever its type, as it does in
    // Python; only a text filename can match a file.
    let rows = {
        let mut stmt = conn.prepare("SELECT filename FROM schema_migrations")?;
        let rows = stmt.query_map([], |r| r.get::<_, Value>(0))?;
        rows.collect::<rusqlite::Result<Vec<Value>>>()?
    };
    let fresh = rows.is_empty();
    let applied: HashSet<String> = rows
        .into_iter()
        .filter_map(|v| match v {
            Value::Text(name) => Some(name),
            _ => None,
        })
        .collect();
    // Whether this is a brand-new database: no row was recorded before this
    // call. Files may read temp.migration_context.fresh (0057 does).
    execute_once(conn, "DROP TABLE IF EXISTS temp.migration_context")?;
    execute_once(
        conn,
        "CREATE TEMP TABLE migration_context (fresh INTEGER NOT NULL)",
    )?;
    conn.execute(
        "INSERT INTO temp.migration_context(fresh) VALUES (?)",
        params![if fresh { 1 } else { 0 }],
    )?;
    Ok(applied)
}

fn apply_file(conn: &Connection, name: &str, statements: &[String]) -> rusqlite::Result<()> {
    // IMMEDIATE takes the write lock up front, so a busy database fails on
    // busy_timeout rather than halfway through the DDL.
    execute_once(conn, "BEGIN IMMEDIATE")?;
    let result = (|| {
        for stmt in statements {
            execute_once(conn, stmt)?;
        }
        conn.execute(
            "INSERT INTO schema_migrations(filename) VALUES (?)",
            params![name],
        )?;
        execute_once(conn, "COMMIT")
    })();
    if result.is_err() && !conn.is_autocommit() {
        // The error being returned is the one that matters; a failed rollback
        // still ends with SQLite discarding the transaction when the
        // connection closes.
        let _ = execute_once(conn, "ROLLBACK");
    }
    result
}

/// Applies every unapplied `*.sql` file in `sql_dir`, in order, and returns the
/// names of the files it applied. Stops at the first file that fails, with
/// everything before it committed and nothing of it.
pub fn apply_migrations(
    conn: &mut Connection,
    sql_dir: &Path,
) -> Result<Vec<String>, MigrateError> {
    let conn: &Connection = conn;
    let applied = setup(conn).map_err(|source| MigrateError::Sql {
        file: String::new(),
        source,
    })?;

    let mut done = Vec::new();
    for name in migration_files(sql_dir)? {
        if applied.contains(&name) {
            continue;
        }
        let text = read_text(&sql_dir.join(&name))?;
        if text.contains('\0') {
            return Err(MigrateError::Io(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("migration {name} contains a NUL character"),
            )));
        }
        let statements = split_statements(&text);
        for stmt in &statements {
            let keyword = leading_keyword(stmt);
            if TRANSACTION_HOSTILE.contains(&keyword.as_str()) {
                return Err(MigrateError::Hostile {
                    file: name,
                    keyword,
                });
            }
        }
        apply_file(conn, &name, &statements).map_err(|source| MigrateError::Sql {
            file: name.clone(),
            source,
        })?;
        done.push(name);
    }
    Ok(done)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::db::open_db;
    use std::fs;
    use std::path::{Path, PathBuf};

    fn sql_dir() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../app/db/sql")
    }

    fn read_sql(name: &str) -> String {
        fs::read_to_string(sql_dir().join(name)).unwrap()
    }

    fn keywords(sql: &str) -> Vec<String> {
        split_statements(sql)
            .iter()
            .map(|s| leading_keyword(s))
            .collect()
    }

    fn recorded(conn: &Connection) -> Vec<String> {
        let mut stmt = conn
            .prepare("SELECT filename FROM schema_migrations ORDER BY filename")
            .unwrap();
        let rows = stmt.query_map([], |r| r.get::<_, String>(0)).unwrap();
        rows.map(Result::unwrap).collect()
    }

    fn fresh_flag(conn: &Connection) -> i64 {
        conn.query_row("SELECT fresh FROM temp.migration_context", [], |r| r.get(0))
            .unwrap()
    }

    fn sql_files() -> Vec<String> {
        let mut names: Vec<String> = fs::read_dir(sql_dir())
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .filter(|n| n.ends_with(".sql"))
            .collect();
        names.sort();
        names
    }

    #[test]
    fn splits_trigger_bodies_as_one() {
        let statements = split_statements(&read_sql("0018_tokens_rate_priority.sql"));
        let first_code_line = |s: &str| -> String {
            s.lines()
                .find(|l| !l.trim().is_empty() && !l.trim_start().starts_with("--"))
                .unwrap_or("")
                .to_string()
        };
        let triggers: Vec<&String> = statements
            .iter()
            .filter(|s| first_code_line(s).starts_with("CREATE TRIGGER"))
            .collect();
        assert_eq!(triggers.len(), 4, "{statements:#?}");
        for t in triggers {
            assert!(t.trim_end().ends_with("END;"), "{t}");
            assert_eq!(t.matches("RAISE(ABORT").count(), 1, "{t}");
        }
    }

    #[test]
    fn skips_commented_begin_commit() {
        assert_eq!(
            keywords(&read_sql("0018_tokens_rate_priority.sql")),
            ["alter", "alter", "create", "create", "create", "create", "create", "create"]
        );
        let k19 = keywords(&read_sql("0019_power_samples.sql"));
        assert!(!k19.is_empty());
        for k in &k19 {
            assert!(k == "create", "unexpected statement keyword {k:?} in 0019");
        }
    }

    #[test]
    fn keeps_semicolon_in_string_literal() {
        let statements = split_statements("INSERT INTO t VALUES ('a;b');\nSELECT 1;\n-- tail\n");
        assert_eq!(statements, ["INSERT INTO t VALUES ('a;b');", "\nSELECT 1;"]);
    }

    #[test]
    fn refuses_hostile_keyword() {
        let dir = tempfile::tempdir().unwrap();
        fs::write(dir.path().join("0001_x.sql"), "-- a pragma\nPRAGMA foo;\n").unwrap();
        let mut conn = open_db(&dir.path().join("t.db")).unwrap();
        match apply_migrations(&mut conn, dir.path()) {
            Err(MigrateError::Hostile { file, keyword }) => {
                assert_eq!(file, "0001_x.sql");
                assert_eq!(keyword, "pragma");
            }
            other => panic!("expected Hostile, got {other:?}"),
        }
        assert!(recorded(&conn).is_empty());
    }

    #[test]
    fn applies_all_files_on_fresh_db() {
        let dir = tempfile::tempdir().unwrap();
        let mut conn = open_db(&dir.path().join("t.db")).unwrap();
        let applied = apply_migrations(&mut conn, &sql_dir()).unwrap();
        assert_eq!(applied, sql_files());
        assert_eq!(recorded(&conn), sql_files());
        assert_eq!(fresh_flag(&conn), 1);
    }

    #[test]
    fn second_run_applies_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let mut conn = open_db(&dir.path().join("t.db")).unwrap();
        apply_migrations(&mut conn, &sql_dir()).unwrap();
        let applied = apply_migrations(&mut conn, &sql_dir()).unwrap();
        assert!(applied.is_empty(), "{applied:?}");
        assert_eq!(fresh_flag(&conn), 0);
        assert_eq!(recorded(&conn), sql_files());
    }

    #[test]
    fn failed_file_rolls_back() {
        let dir = tempfile::tempdir().unwrap();
        fs::write(dir.path().join("0001_a.sql"), "CREATE TABLE a(x);\n").unwrap();
        fs::write(
            dir.path().join("0002_b.sql"),
            "CREATE TABLE b(x);\nCREATE TABLEE oops(x);\n",
        )
        .unwrap();
        let mut conn = open_db(&dir.path().join("t.db")).unwrap();
        match apply_migrations(&mut conn, dir.path()) {
            Err(MigrateError::Sql { file, .. }) => assert_eq!(file, "0002_b.sql"),
            other => panic!("expected Sql, got {other:?}"),
        }
        assert_eq!(recorded(&conn), ["0001_a.sql"]);
        let b: i64 = conn
            .query_row(
                "SELECT count(*) FROM sqlite_master WHERE name = 'b'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(b, 0, "0002's first statement survived the rollback");
        assert!(conn.is_autocommit(), "the transaction was left open");
    }
}
