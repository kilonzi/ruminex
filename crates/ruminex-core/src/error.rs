use thiserror::Error;

pub type Result<T> = std::result::Result<T, RuminexError>;

#[derive(Debug, Error)]
pub enum RuminexError {
    #[error("not found: {0}")]
    NotFound(String),

    #[error("invalid input: {0}")]
    InvalidInput(String),

    #[error("corrupt data: {0}")]
    CorruptData(String),

    #[error("store not initialized at {0}")]
    StoreNotInitialized(String),

    #[error("store already exists at {0}")]
    StoreAlreadyExists(String),

    #[error("io error: {0}")]
    Io(#[from] std::io::Error),

    #[error("serialization error: {0}")]
    Serde(#[from] serde_json::Error),

    #[error("database error: {0}")]
    Database(String),

    #[error("index error: {0}")]
    Index(String),

    #[error("internal error: {0}")]
    Internal(String),
}

impl From<redb::Error> for RuminexError {
    fn from(err: redb::Error) -> Self {
        RuminexError::Database(err.to_string())
    }
}

impl From<redb::DatabaseError> for RuminexError {
    fn from(err: redb::DatabaseError) -> Self {
        RuminexError::Database(err.to_string())
    }
}

impl From<redb::TransactionError> for RuminexError {
    fn from(err: redb::TransactionError) -> Self {
        RuminexError::Database(err.to_string())
    }
}

impl From<redb::TableError> for RuminexError {
    fn from(err: redb::TableError) -> Self {
        RuminexError::Database(err.to_string())
    }
}

impl From<redb::StorageError> for RuminexError {
    fn from(err: redb::StorageError) -> Self {
        RuminexError::Database(err.to_string())
    }
}

impl From<redb::CommitError> for RuminexError {
    fn from(err: redb::CommitError) -> Self {
        RuminexError::Database(err.to_string())
    }
}

impl From<tantivy::TantivyError> for RuminexError {
    fn from(err: tantivy::TantivyError) -> Self {
        RuminexError::Index(err.to_string())
    }
}

impl From<tantivy::query::QueryParserError> for RuminexError {
    fn from(err: tantivy::query::QueryParserError) -> Self {
        RuminexError::InvalidInput(format!("invalid query syntax: {err}"))
    }
}
