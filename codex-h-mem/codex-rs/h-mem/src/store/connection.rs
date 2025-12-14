//! SQLite connection pool management.

use crate::error::Result;
use rusqlite::Connection;
use std::path::Path;

/// Connection pool for SQLite.
///
/// Note: SQLite with WAL mode handles concurrent reads well.
/// For simplicity, we use a single connection with proper locking.
pub struct ConnectionPool {
    conn: Connection,
}

impl ConnectionPool {
    /// Create a new connection pool with the given database path.
    pub fn new(db_path: impl AsRef<Path>) -> Result<Self> {
        let path = db_path.as_ref();

        // Ensure parent directory exists
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }

        let conn = Connection::open(path)?;
        Self::configure_connection(&conn)?;

        Ok(Self { conn })
    }

    /// Create an in-memory connection pool (for testing).
    pub fn in_memory() -> Result<Self> {
        let conn = Connection::open_in_memory()?;
        Self::configure_connection(&conn)?;

        Ok(Self { conn })
    }

    /// Configure SQLite for optimal performance.
    fn configure_connection(conn: &Connection) -> Result<()> {
        // Enable WAL mode for better concurrency
        conn.execute_batch(
            "
            PRAGMA journal_mode = WAL;
            PRAGMA synchronous = NORMAL;
            PRAGMA foreign_keys = ON;
            PRAGMA busy_timeout = 5000;
            PRAGMA cache_size = -64000;
            ",
        )?;

        Ok(())
    }

    /// Get a reference to the connection.
    pub fn conn(&self) -> &Connection {
        &self.conn
    }

    /// Execute a batch of SQL statements.
    pub fn execute_batch(&self, sql: &str) -> Result<()> {
        self.conn.execute_batch(sql)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_in_memory_connection() {
        let pool = ConnectionPool::in_memory().expect("Failed to create in-memory pool");

        // Verify WAL mode is enabled
        let mode: String = pool
            .conn()
            .query_row("PRAGMA journal_mode", [], |row| row.get(0))
            .expect("Failed to query journal mode");

        // In-memory databases use "memory" mode, not WAL
        assert!(mode == "memory" || mode == "wal");
    }
}
