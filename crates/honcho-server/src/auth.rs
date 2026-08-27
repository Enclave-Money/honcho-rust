//! JWT resource graph matching Python `src.security.require_auth`.
//!
//! Claims: t / exp / ad / w / p / s. Hierarchy workspace > peer > session.
//! Peer/session tokens MUST include workspace. Expired `exp` is rejected.

use axum::http::{Method, StatusCode};
use chrono::{DateTime, Utc};
use serde_json::{json, Value};

use crate::{ApiError, AppState};

#[derive(Debug, Clone, Default)]
pub struct JwtParams {
    pub t: String,
    pub exp: Option<String>,
    pub ad: bool,
    pub w: Option<String>,
    pub p: Option<String>,
    pub s: Option<String>,
}

impl JwtParams {
    pub fn admin() -> Self {
        Self {
            t: String::new(),
            ad: true,
            ..Default::default()
        }
    }
}

#[derive(Debug, Clone)]
pub enum AuthTarget {
    Open,
    Admin,
    /// Valid JWT only; handler compares claims to the body.
    SelfAuthorize,
    Workspace { workspace: String },
    Peer { workspace: String, peer: String },
    Session {
        workspace: String,
        session: String,
        allow_member_read: bool,
    },
}

fn b64url_decode(s: &str) -> Option<Vec<u8>> {
    use base64::Engine;
    let padded = match s.len() % 4 {
        2 => format!("{s}=="),
        3 => format!("{s}="),
        _ => s.to_string(),
    };
    base64::engine::general_purpose::URL_SAFE
        .decode(&padded)
        .ok()
        .or_else(|| {
            base64::engine::general_purpose::URL_SAFE_NO_PAD
                .decode(s)
                .ok()
        })
}

fn nonempty(s: Option<&str>) -> Option<String> {
    s.map(str::trim)
        .filter(|v| !v.is_empty())
        .map(|v| v.to_string())
}

fn parse_exp(v: &Value) -> Option<DateTime<Utc>> {
    if let Some(s) = v.as_str() {
        let s = s.trim();
        if s.is_empty() {
            return None;
        }
        let normalized = if s.ends_with('Z') {
            format!("{}+00:00", s.trim_end_matches('Z'))
        } else {
            s.to_string()
        };
        if let Ok(dt) = DateTime::parse_from_rfc3339(&normalized) {
            return Some(dt.with_timezone(&Utc));
        }
        if let Ok(dt) = DateTime::parse_from_rfc3339(s) {
            return Some(dt.with_timezone(&Utc));
        }
        // Python format_datetime_utc: no subseconds
        if let Ok(dt) = chrono::NaiveDateTime::parse_from_str(s, "%Y-%m-%dT%H:%M:%S") {
            return Some(dt.and_utc());
        }
        return None;
    }
    if let Some(n) = v.as_i64() {
        return DateTime::from_timestamp(n, 0);
    }
    if let Some(n) = v.as_f64() {
        return DateTime::from_timestamp(n as i64, 0);
    }
    None
}

pub fn scope_requires_workspace(peer: Option<&str>, session: Option<&str>, workspace: Option<&str>) -> bool {
    (peer.is_some() || session.is_some()) && workspace.is_none()
}

pub fn issue_hs256_jwt(secret: &str, payload: &Value) -> String {
    fn b64url(data: &[u8]) -> String {
        use base64::Engine;
        base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(data)
    }
    let header = json!({"alg":"HS256","typ":"JWT"});
    let h = b64url(header.to_string().as_bytes());
    let p = b64url(payload.to_string().as_bytes());
    let input = format!("{h}.{p}");
    let sig = hs256_sign(secret, input.as_bytes());
    format!("{input}.{sig}")
}

fn hs256_sign(secret: &str, msg: &[u8]) -> String {
    use base64::Engine;
    let key = ring::hmac::Key::new(ring::hmac::HMAC_SHA256, secret.as_bytes());
    let tag = ring::hmac::sign(&key, msg);
    base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(tag.as_ref())
}

fn signature_ok(token: &str, secret: &str) -> bool {
    let mut it = token.split('.');
    let (Some(h), Some(p), Some(s)) = (it.next(), it.next(), it.next()) else {
        return false;
    };
    if it.next().is_some() || h.is_empty() || p.is_empty() || s.is_empty() {
        return false;
    }
    let input = format!("{h}.{p}");
    let expected = hs256_sign(secret, input.as_bytes());
    expected == s
}

pub fn auth_error(detail: &str) -> ApiError {
    ApiError::new(StatusCode::UNAUTHORIZED, detail.to_string())
}

/// Verify HS256 JWT and return claims. The signing secret itself is NOT a
/// bearer password — Python `verify_jwt` only `jwt.decode`s HS256.
pub fn verify_jwt(token: &str, secret: &str) -> Result<JwtParams, ApiError> {
    if !signature_ok(token, secret) {
        return Err(auth_error("Invalid JWT"));
    }
    let payload_b64 = token.split('.').nth(1).unwrap_or("");
    let raw = b64url_decode(payload_b64).ok_or_else(|| auth_error("Invalid JWT"))?;
    let decoded: Value =
        serde_json::from_slice(&raw).map_err(|_| auth_error("Invalid JWT"))?;

    let mut params = JwtParams::default();
    if let Some(t) = decoded.get("t").and_then(|v| v.as_str()) {
        params.t = t.to_string();
    }
    if let Some(exp_v) = decoded.get("exp") {
        if let Some(s) = exp_v.as_str() {
            params.exp = nonempty(Some(s));
        } else if !exp_v.is_null() {
            params.exp = Some(exp_v.to_string());
        }
        if params.exp.is_some() {
            let Some(exp_time) = parse_exp(exp_v) else {
                return Err(auth_error("Invalid JWT"));
            };
            if exp_time < Utc::now() {
                return Err(auth_error("JWT expired"));
            }
        }
    }
    if let Some(ad) = decoded.get("ad").and_then(|v| v.as_bool()) {
        params.ad = ad;
    }
    params.w = nonempty(decoded.get("w").and_then(|v| v.as_str()));
    params.p = nonempty(decoded.get("p").and_then(|v| v.as_str()));
    params.s = nonempty(decoded.get("s").and_then(|v| v.as_str()));
    if scope_requires_workspace(
        params.p.as_deref(),
        params.s.as_deref(),
        params.w.as_deref(),
    ) {
        return Err(auth_error(
            "Invalid JWT scope: peer/session token missing workspace",
        ));
    }
    Ok(params)
}

fn is_member_read(method: &Method, parts: &[&str]) -> bool {
    // Python allow_member_read on session read routes (GET + POST list/search).
    // Writes (POST messages, upload, PUT, DELETE) stay denied for peer keys.
    if parts.len() < 5 {
        return false;
    }
    // /v3/workspaces/{ws}/sessions/{sid}/...
    let rest = &parts[5..];
    match (method, rest) {
        (_, []) => false, // PUT/DELETE session itself is a write
        (&Method::GET, _) => true,
        (&Method::POST, ["search"]) => true,
        (&Method::POST, ["messages", "list"]) => true,
        (&Method::POST, ["context"]) => true,
        _ => false,
    }
}

pub fn auth_target(method: &Method, path: &str) -> AuthTarget {
    let path = path.split('?').next().unwrap_or(path);
    let parts: Vec<&str> = path.split('/').filter(|s| !s.is_empty()).collect();
    if parts.is_empty() {
        return AuthTarget::Open;
    }
    if parts == ["health"]
        || parts == ["metrics"]
        || parts == ["openapi.json"]
        || parts == ["docs"]
        || parts == ["redoc"]
    {
        return AuthTarget::Open;
    }
    if parts == ["v3", "keys"] {
        return AuthTarget::Admin;
    }
    if parts.len() >= 2 && parts[0] == "v3" && parts[1] == "workspaces" {
        if parts.len() == 2 {
            // POST /v3/workspaces — self-authorize against body
            return AuthTarget::SelfAuthorize;
        }
        if parts.len() == 3 && parts[2] == "list" {
            return AuthTarget::Admin;
        }
        if parts.len() >= 3 {
            let ws = parts[2].to_string();
            if parts.len() == 3 {
                return AuthTarget::Workspace { workspace: ws };
            }
            // POST get-or-create peer/session: Python require_auth() with no names
            if parts.len() == 4 && (parts[3] == "peers" || parts[3] == "sessions") {
                return AuthTarget::SelfAuthorize;
            }
            if parts.len() >= 5 && parts[3] == "peers" && parts[4] != "list" {
                return AuthTarget::Peer {
                    workspace: ws,
                    peer: parts[4].to_string(),
                };
            }
            if parts.len() >= 5 && parts[3] == "sessions" && parts[4] != "list" {
                return AuthTarget::Session {
                    workspace: ws,
                    session: parts[4].to_string(),
                    allow_member_read: is_member_read(method, &parts),
                };
            }
            return AuthTarget::Workspace { workspace: ws };
        }
    }
    AuthTarget::SelfAuthorize
}

/// Python `auth()` after JWT verification.
pub fn authorize(
    jwt: &JwtParams,
    target: &AuthTarget,
    state: &AppState,
) -> Result<(), ApiError> {
    match target {
        AuthTarget::Open => Ok(()),
        AuthTarget::Admin => {
            if jwt.ad {
                Ok(())
            } else {
                Err(auth_error("Resource requires admin privileges"))
            }
        }
        AuthTarget::SelfAuthorize => Ok(()),
        AuthTarget::Workspace { workspace } => authorize_resource(
            jwt,
            Some(workspace.as_str()),
            None,
            None,
            false,
            state,
        ),
        AuthTarget::Peer { workspace, peer } => authorize_resource(
            jwt,
            Some(workspace.as_str()),
            Some(peer.as_str()),
            None,
            false,
            state,
        ),
        AuthTarget::Session {
            workspace,
            session,
            allow_member_read,
        } => authorize_resource(
            jwt,
            Some(workspace.as_str()),
            None,
            Some(session.as_str()),
            *allow_member_read,
            state,
        ),
    }
}

fn authorize_resource(
    jwt: &JwtParams,
    workspace_name: Option<&str>,
    peer_name: Option<&str>,
    session_name: Option<&str>,
    allow_member_read: bool,
    state: &AppState,
) -> Result<(), ApiError> {
    if jwt.ad {
        return Ok(());
    }
    if workspace_name.is_none() && peer_name.is_none() && session_name.is_none() {
        return Ok(());
    }
    if let Some(ws) = workspace_name {
        if jwt.w.as_deref() != Some(ws) {
            return Err(auth_error("JWT not permissioned for this resource"));
        }
    }
    if jwt.s.is_some() {
        if session_name.is_none() || jwt.s.as_deref() != session_name {
            return Err(auth_error("JWT not permissioned for this resource"));
        }
        return Ok(());
    }
    if jwt.p.is_some() {
        if peer_name.is_some() && jwt.p.as_deref() == peer_name {
            return Ok(());
        }
        if allow_member_read {
            if let (Some(session), Some(workspace), Some(peer)) =
                (session_name, workspace_name, jwt.p.as_deref())
            {
                if is_peer_in_session(state, workspace, session, peer) {
                    return Ok(());
                }
            }
        }
        return Err(auth_error("JWT not permissioned for this resource"));
    }
    if jwt.w.is_some() {
        return Ok(());
    }
    Err(auth_error("JWT not permissioned for this resource"))
}

fn is_peer_in_session(state: &AppState, workspace: &str, session: &str, peer: &str) -> bool {
        state
        .store
        .session_peer_ids(workspace, session)
        .ok()
        .map(|ids| ids.iter().any(|id| id == peer))
        .unwrap_or(false)
}

/// Handler-level check for get-or-create workspace (body `id`).
pub fn check_workspace_create(jwt: &JwtParams, workspace_id: &str) -> Result<(), ApiError> {
    if jwt.ad {
        return Ok(());
    }
    if jwt.w.as_deref() != Some(workspace_id) {
        return Err(auth_error("Unauthorized access to resource"));
    }
    Ok(())
}

/// Handler-level check for get-or-create peer.
pub fn check_peer_create(jwt: &JwtParams, workspace_id: &str, peer_id: &str) -> Result<(), ApiError> {
    if jwt.ad {
        return Ok(());
    }
    if jwt.w.is_some() && jwt.w.as_deref() != Some(workspace_id) {
        return Err(auth_error("Unauthorized access to resource"));
    }
    if jwt.p.is_some() && jwt.p.as_deref() != Some(peer_id) {
        return Err(auth_error("Unauthorized access to resource"));
    }
    Ok(())
}

/// Handler-level check for get-or-create session.
pub fn check_session_create(
    jwt: &JwtParams,
    workspace_id: &str,
    session_id: &str,
) -> Result<(), ApiError> {
    if jwt.ad {
        return Ok(());
    }
    if jwt.w.is_some() && jwt.w.as_deref() != Some(workspace_id) {
        return Err(auth_error("Unauthorized access to resource"));
    }
    if jwt.s.is_some() && jwt.s.as_deref() != Some(session_id) {
        return Err(auth_error("Unauthorized access to resource"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expired_token_rejected() {
        let secret = "s";
        let token = issue_hs256_jwt(
            secret,
            &json!({"ad": true, "exp": "2020-01-01T00:00:00Z"}),
        );
        let err = verify_jwt(&token, secret).unwrap_err();
        assert_eq!(err.detail(), "JWT expired");
    }

    #[test]
    fn missing_workspace_on_peer_token() {
        let secret = "s";
        let token = issue_hs256_jwt(secret, &json!({"p": "alice"}));
        let err = verify_jwt(&token, secret).unwrap_err();
        assert!(
            err.detail().contains("missing workspace"),
            "{}",
            err.detail()
        );
    }

    #[test]
    fn forged_token_rejected() {
        let err = verify_jwt(
            "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhZCI6dHJ1ZX0.notasignature",
            "s",
        )
        .unwrap_err();
        assert_eq!(err.detail(), "Invalid JWT");
    }

    #[test]
    fn raw_secret_is_not_admin() {
        let err = verify_jwt("s", "s").unwrap_err();
        assert_eq!(err.detail(), "Invalid JWT");
    }

    #[test]
    fn openapi_docs_redoc_are_open() {
        for path in [
            "/openapi.json",
            "/docs",
            "/redoc",
            "/openapi.json/",
            "/docs/",
            "/redoc/",
        ] {
            assert!(
                matches!(auth_target(&Method::GET, path), AuthTarget::Open),
                "{path}"
            );
        }
    }
}
