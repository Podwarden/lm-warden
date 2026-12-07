//! The one place lmw opens SQLite.
//!
//! Mirrors app/db/database.py: `busy_timeout` first, before the pragmas that can
//! themselves hit the lock (`journal_mode = WAL` needs an exclusive one), then
//! `foreign_keys`, then WAL.

use std::path::Path;

use rusqlite::Connection;

/// Runs one statement the way Python's `sqlite3` `Connection.execute` does:
/// prepare, check it has no parameters, step once, drop the statement. A chunk
/// with no SQL in it (empty, or only comments) is a no-op there, so it is one
/// here too.
pub(crate) fn execute_once(conn: &Connection, sql: &str) -> rusqlite::Result<()> {
    let mut stmt = match conn.prepare(sql) {
        Ok(stmt) => stmt,
        Err(rusqlite::Error::Empty) => return Ok(()),
        Err(e) => return Err(e),
    };
    // Python's execute(sql) binds no parameters and refuses a statement that has
    // some ("Incorrect number of bindings supplied") instead of running it with
    // NULLs, so this refuses it too.
    let needed = stmt.parameter_count();
    if needed != 0 {
        return Err(rusqlite::Error::InvalidParameterCount(0, needed));
    }
    let mut rows = stmt.raw_query();
    rows.next()?;
    Ok(())
}

/// Opens (creating if absent) the database at `path` with the app's pragmas.
pub fn open_db(path: &Path) -> rusqlite::Result<Connection> {
    let conn = Connection::open(path)?;
    execute_once(&conn, "PRAGMA busy_timeout = 30000")?;
    execute_once(&conn, "PRAGMA foreign_keys = ON")?;
    execute_once(&conn, "PRAGMA journal_mode = WAL")?;
    Ok(conn)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn execute_once_refuses_unbound_parameters() {
        let conn = Connection::open_in_memory().unwrap();
        execute_once(&conn, "CREATE TABLE t(x)").unwrap();
        // Python's execute(sql) with no parameters refuses a statement that has some
        // ("Incorrect number of bindings supplied"); it must not run with NULLs bound.
        match execute_once(&conn, "INSERT INTO t VALUES (?)") {
            Err(rusqlite::Error::InvalidParameterCount(0, 1)) => {}
            other => panic!("expected InvalidParameterCount(0, 1), got {other:?}"),
        }
        let n: i64 = conn
            .query_row("SELECT count(*) FROM t", [], |r| r.get(0))
            .unwrap();
        assert_eq!(n, 0);
    }

    #[test]
    fn execute_once_treats_comment_only_sql_as_a_no_op() {
        let conn = Connection::open_in_memory().unwrap();
        execute_once(&conn, "-- nothing\n;").unwrap();
        execute_once(&conn, "/* nothing */").unwrap();
    }
}
