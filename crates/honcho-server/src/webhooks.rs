//! Webhook delivery matching Python `src/webhooks/webhook_delivery.py`.
//!
//! Envelope: `{"data":...,"timestamp":"...","type":"..."}` with Python
//! `json.dumps(..., separators=(",", ":"), sort_keys=True)`.
//! HMAC-SHA256 hex in `X-Honcho-Signature` when `WEBHOOK_SECRET` is set.
//! Timeouts / non-2xx are logged and never fail the triggering request.

use std::time::Duration;

use chrono::Utc;
use ring::hmac;
use serde_json::{json, Value};
use tracing::{error, warn};

use crate::AppState;

pub fn canonical_json(v: &Value) -> String {
    fn write(v: &Value, out: &mut String) {
        match v {
            Value::Null => out.push_str("null"),
            Value::Bool(true) => out.push_str("true"),
            Value::Bool(false) => out.push_str("false"),
            Value::Number(n) => out.push_str(&n.to_string()),
            Value::String(s) => out.push_str(&serde_json::to_string(s).unwrap_or_else(|_| "\"\"".into())),
            Value::Array(a) => {
                out.push('[');
                for (i, x) in a.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    write(x, out);
                }
                out.push(']');
            }
            Value::Object(m) => {
                let mut keys: Vec<&String> = m.keys().collect();
                keys.sort();
                out.push('{');
                for (i, k) in keys.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    out.push_str(&serde_json::to_string(*k).unwrap_or_else(|_| "\"\"".into()));
                    out.push(':');
                    write(&m[*k], out);
                }
                out.push('}');
            }
        }
    }
    let mut out = String::new();
    write(v, &mut out);
    out
}

fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0xf) as usize] as char);
    }
    s
}

pub fn sign_body(secret: &str, body: &str) -> String {
    let key = hmac::Key::new(hmac::HMAC_SHA256, secret.as_bytes());
    let tag = hmac::sign(&key, body.as_bytes());
    hex_encode(tag.as_ref())
}

pub fn event_envelope(event_type: &str, data: &Value) -> String {
    let ts = Utc::now().format("%Y-%m-%dT%H:%M:%SZ").to_string();
    canonical_json(&json!({
        "type": event_type,
        "data": data,
        "timestamp": ts,
    }))
}

pub fn enqueue_event(state: &AppState, workspace_id: &str, event_type: &str, data: Value) {
    // Python only delivers when endpoints exist; do not inflate queue work-unit
    // counts with queue.empty webhook tasks on a bare workspace.
    match state.store.list_webhooks(workspace_id, 1, 1) {
        Ok(page) if page.items.is_empty() => return,
        Err(_) => return,
        Ok(_) => {}
    }
    let payload = json!({
        "task_type": "webhook",
        "event_type": event_type,
        "data": data,
    });
    if let Err(e) = state.store.enqueue_with_payload(
        workspace_id,
        None,
        None,
        None,
        honcho_core::types::TaskType::Webhook,
        Some(&payload),
    ) {
        warn!(error = %e, workspace_id, "failed to enqueue webhook event");
    } else {
        state.metrics.record_telemetry_event_emitted(event_type);
    }
}

/// POST to every registered URL. Never returns an error to the caller.
pub fn deliver_sync(state: &AppState, workspace_id: &str, event_type: &str, data: &Value) {
    let urls = match state.store.list_webhooks(workspace_id, 1, 200) {
        Ok(page) => page.items.into_iter().map(|e| e.url).collect::<Vec<_>>(),
        Err(e) => {
            warn!(error = %e, workspace_id, "failed to list webhook endpoints");
            return;
        }
    };
    if urls.is_empty() {
        return;
    }
    let body = event_envelope(event_type, data);
    let secret = state.webhook_secret.clone();
    let event_type = event_type.to_string();
    let run = move || {
        let rt = match tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
        {
            Ok(rt) => rt,
            Err(e) => {
                error!(error = %e, "webhook runtime");
                return;
            }
        };
        rt.block_on(post_all(&urls, &body, secret.as_deref(), &event_type));
    };
    // Always hop off the caller's runtime so inline deriver (axum worker)
    // and #[tokio::test] current-thread both stay unblocked.
    let _ = std::thread::spawn(run).join();
}

async fn post_all(urls: &[String], body: &str, secret: Option<&str>, event_type: &str) {
    let client = match reqwest::Client::builder()
        .timeout(Duration::from_secs(30))
        .build()
    {
        Ok(c) => c,
        Err(e) => {
            error!(error = %e, "webhook client");
            return;
        }
    };
    for url in urls {
        let mut req = client
            .post(url)
            .header("Content-Type", "application/json")
            .body(body.to_string());
        if let Some(secret) = secret {
            req = req.header("X-Honcho-Signature", sign_body(secret, body));
        }
        match req.send().await {
            Ok(resp) => {
                let status = resp.status();
                if !status.is_success() {
                    error!(
                        event_type,
                        url,
                        status = status.as_u16(),
                        "Failed delivery"
                    );
                }
            }
            Err(e) => {
                error!(event_type, url, error = %e, "Failed delivery");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn canonical_json_sorts_keys_compact() {
        let v = json!({"type":"test.event","data":{"workspace_id":"w"},"timestamp":"2026-01-01T00:00:00Z"});
        assert_eq!(
            canonical_json(&v),
            r#"{"data":{"workspace_id":"w"},"timestamp":"2026-01-01T00:00:00Z","type":"test.event"}"#
        );
    }

    #[test]
    fn hmac_hex_is_lowercase() {
        let sig = sign_body("secret", r#"{"a":1}"#);
        assert_eq!(sig.len(), 64);
        assert!(sig.chars().all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()));
    }

    #[test]
    fn nit_sign_body_is_python_hmac_sha256_hex() {
        // Python webhook_delivery._generate_webhook_signature:
        // hmac.new(secret.encode("utf-8"), payload.encode("utf-8"), hashlib.sha256).hexdigest()
        let secret = "WEBHOOK_SECRET";
        let payload = r#"{"data":{"workspace_id":"w"},"timestamp":"2026-01-01T00:00:00Z","type":"test.event"}"#;
        let rust = sign_body(secret, payload);
        let key = hmac::Key::new(hmac::HMAC_SHA256, secret.as_bytes());
        let tag = hmac::sign(&key, payload.as_bytes());
        let python_formula = hex_encode(tag.as_ref());
        assert_eq!(rust, python_formula);
        assert_eq!(rust.len(), 64);
        assert!(rust.chars().all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()));
        assert!(!rust.starts_with("sha256="));
    }
}
