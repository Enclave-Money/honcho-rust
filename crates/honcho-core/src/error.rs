use thiserror::Error;

#[derive(Debug, Error)]
pub enum HonchoError {
    #[error("{0} not found")]
    NotFound(String),
    #[error("invalid request: {0}")]
    Invalid(String),
    /// Python `ObserverException` (HTTP 400 string detail, not pydantic 422).
    #[error("{0}")]
    BadRequest(String),
    #[error("conflict: {0}")]
    Conflict(String),
    #[error("storage error: {0}")]
    Storage(String),
    #[error("unauthorized: {0}")]
    Unauthorized(String),
}

impl HonchoError {
    pub fn not_found(entity: impl Into<String>) -> Self {
        Self::NotFound(entity.into())
    }

    pub fn invalid(msg: impl Into<String>) -> Self {
        Self::Invalid(msg.into())
    }

    pub fn bad_request(msg: impl Into<String>) -> Self {
        Self::BadRequest(msg.into())
    }

    /// Python `ResourceNotFoundException(f"Session {name} not found in workspace {ws}")`.
    pub fn session_not_found(session_id: &str, workspace_id: &str) -> Self {
        Self::NotFound(format!(
            "Session {session_id} not found in workspace {workspace_id}"
        ))
    }
}

impl From<rusqlite::Error> for HonchoError {
    fn from(value: rusqlite::Error) -> Self {
        Self::Storage(value.to_string())
    }
}

impl From<serde_json::Error> for HonchoError {
    fn from(value: serde_json::Error) -> Self {
        Self::Invalid(value.to_string())
    }
}

impl From<sqlx::Error> for HonchoError {
    fn from(value: sqlx::Error) -> Self {
        Self::Storage(value.to_string())
    }
}

pub type Result<T> = std::result::Result<T, HonchoError>;
