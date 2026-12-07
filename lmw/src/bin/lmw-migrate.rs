//! `lmw-migrate <db path> <sql dir>`: applies the migrations the way lmw does
//! and prints the name of each file it applied. Exits 0, or 1 with the error.
//!
//! `lmw-migrate --sqlite-info`: prints the linked SQLite's `sqlite_version()`,
//! then each `PRAGMA compile_options` entry, one per line.
//!
//! The parity test (tests/contract/test_migrations_parity.py) drives both.

use std::path::Path;
use std::process::ExitCode;

use lmw::db::open_db;
use lmw::migrate::apply_migrations;
use rusqlite::Connection;

fn sqlite_info() -> rusqlite::Result<Vec<String>> {
    let conn = Connection::open_in_memory()?;
    let mut lines = vec![conn.query_row("SELECT sqlite_version()", [], |r| r.get(0))?];
    let mut stmt = conn.prepare("PRAGMA compile_options")?;
    let options = stmt.query_map([], |r| r.get::<_, String>(0))?;
    for option in options {
        lines.push(option?);
    }
    Ok(lines)
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    if let [_, flag] = args.as_slice() {
        if flag == "--sqlite-info" {
            return match sqlite_info() {
                Ok(lines) => {
                    for line in lines {
                        println!("{line}");
                    }
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("lmw-migrate: {e}");
                    ExitCode::FAILURE
                }
            };
        }
    }
    let [_, db_path, sql_dir] = args.as_slice() else {
        eprintln!("usage: lmw-migrate <db path> <sql dir> | lmw-migrate --sqlite-info");
        return ExitCode::FAILURE;
    };
    let mut conn = match open_db(Path::new(db_path)) {
        Ok(conn) => conn,
        Err(e) => {
            eprintln!("lmw-migrate: opening {db_path}: {e}");
            return ExitCode::FAILURE;
        }
    };
    match apply_migrations(&mut conn, Path::new(sql_dir)) {
        Ok(applied) => {
            for name in applied {
                println!("{name}");
            }
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("lmw-migrate: {e}");
            ExitCode::FAILURE
        }
    }
}
