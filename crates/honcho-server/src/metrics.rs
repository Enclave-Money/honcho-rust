//! In-process Prometheus text registry matching Python series names.
//!
//! `prometheus_client` appends `_total` on counters. Namespace is a LABEL
//! (default `honcho`). No metric-name prefix. No `_created` series. No `honcho_up`.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

/// Python `api_request_duration_seconds` buckets.
pub const DURATION_BUCKETS: &[f64] = &[
    0.05, 0.1, 0.25, 0.5, 0.75, 1.0, 2.0, 5.0, 10.0, 20.0, 30.0, 60.0, 120.0,
];

#[derive(Clone, Default)]
struct Hist {
    /// Inclusive counts for each DURATION_BUCKETS entry, then +Inf.
    buckets: Vec<u64>,
    sum: f64,
    count: u64,
}

impl Hist {
    fn new() -> Self {
        Self {
            buckets: vec![0; DURATION_BUCKETS.len() + 1],
            sum: 0.0,
            count: 0,
        }
    }

    fn observe(&mut self, seconds: f64) {
        let v = if seconds.is_finite() && seconds >= 0.0 {
            seconds
        } else {
            0.0
        };
        for (i, bound) in DURATION_BUCKETS.iter().enumerate() {
            if v <= *bound {
                self.buckets[i] += 1;
            }
        }
        self.buckets[DURATION_BUCKETS.len()] += 1;
        self.sum += v;
        self.count += 1;
    }
}

#[derive(Clone, Default)]
pub struct Registry {
    namespace: String,
    api_requests: Arc<Mutex<HashMap<(String, String, String), u64>>>,
    api_request_duration: Arc<Mutex<HashMap<(String, String), Hist>>>,
    messages_created: Arc<Mutex<HashMap<String, u64>>>,
    dialectic_calls: Arc<Mutex<HashMap<(String, String), u64>>>,
    embed_now_tasks_shed: Arc<Mutex<u64>>,
    embed_now_tasks_in_flight: Arc<Mutex<Option<i64>>>,
    deriver_queue_items: Arc<Mutex<HashMap<(String, String), u64>>>,
    deriver_tokens: Arc<Mutex<HashMap<(String, String, String), u64>>>,
    dialectic_tokens: Arc<Mutex<HashMap<(String, String, String), u64>>>,
    dreamer_tokens: Arc<Mutex<HashMap<(String, String), u64>>>,
    telemetry_events_emitted: Arc<Mutex<HashMap<String, u64>>>,
    telemetry_events_sampled_out: Arc<Mutex<HashMap<String, u64>>>,
    telemetry_events_dropped: Arc<Mutex<HashMap<String, u64>>>,
    telemetry_buffer_size: Arc<Mutex<i64>>,
    message_embeddings_pending: Arc<Mutex<i64>>,
    db_queries_in_flight: Arc<Mutex<HashMap<String, i64>>>,
}

impl Registry {
    pub fn new(namespace: impl Into<String>) -> Self {
        Self {
            namespace: namespace.into(),
            ..Self::default()
        }
    }

    pub fn namespace(&self) -> &str {
        if self.namespace.is_empty() {
            "honcho"
        } else {
            &self.namespace
        }
    }

    pub fn record_api_request(
        &self,
        method: &str,
        endpoint: &str,
        status_code: u16,
        duration_seconds: f64,
    ) {
        let method = method.to_ascii_uppercase();
        let endpoint = endpoint.to_string();
        let key = (method.clone(), endpoint.clone(), status_code.to_string());
        if let Ok(mut m) = self.api_requests.lock() {
            *m.entry(key).or_insert(0) += 1;
        }
        if let Ok(mut h) = self.api_request_duration.lock() {
            h.entry((method, endpoint))
                .or_insert_with(Hist::new)
                .observe(duration_seconds);
        }
    }

    pub fn record_messages_created(&self, workspace_name: &str, count: u64) {
        if count == 0 {
            return;
        }
        if let Ok(mut m) = self.messages_created.lock() {
            *m.entry(workspace_name.to_string()).or_insert(0) += count;
        }
    }

    pub fn record_dialectic_call(&self, workspace_name: &str, reasoning_level: &str) {
        let key = (workspace_name.to_string(), reasoning_level.to_string());
        if let Ok(mut m) = self.dialectic_calls.lock() {
            *m.entry(key).or_insert(0) += 1;
        }
    }

    pub fn record_embed_now_task_shed(&self) {
        if let Ok(mut n) = self.embed_now_tasks_shed.lock() {
            *n += 1;
        }
    }

    pub fn set_embed_now_tasks_in_flight(&self, count: i64) {
        if let Ok(mut n) = self.embed_now_tasks_in_flight.lock() {
            *n = Some(count);
        }
    }

    pub fn record_deriver_queue_item(&self, workspace_name: &str, task_type: &str, count: u64) {
        if count == 0 {
            return;
        }
        let key = (workspace_name.to_string(), task_type.to_string());
        if let Ok(mut m) = self.deriver_queue_items.lock() {
            *m.entry(key).or_insert(0) += count;
        }
    }

    pub fn record_deriver_tokens(
        &self,
        task_type: &str,
        token_type: &str,
        component: &str,
        count: u64,
    ) {
        if count == 0 {
            return;
        }
        let key = (
            task_type.to_string(),
            token_type.to_string(),
            component.to_string(),
        );
        if let Ok(mut m) = self.deriver_tokens.lock() {
            *m.entry(key).or_insert(0) += count;
        }
    }

    pub fn record_dialectic_tokens(
        &self,
        token_type: &str,
        component: &str,
        reasoning_level: &str,
        count: u64,
    ) {
        if count == 0 {
            return;
        }
        let key = (
            token_type.to_string(),
            component.to_string(),
            reasoning_level.to_string(),
        );
        if let Ok(mut m) = self.dialectic_tokens.lock() {
            *m.entry(key).or_insert(0) += count;
        }
    }

    pub fn record_dreamer_tokens(&self, specialist_name: &str, token_type: &str, count: u64) {
        if count == 0 {
            return;
        }
        let key = (specialist_name.to_string(), token_type.to_string());
        if let Ok(mut m) = self.dreamer_tokens.lock() {
            *m.entry(key).or_insert(0) += count;
        }
    }

    pub fn record_telemetry_event_emitted(&self, event_type: &str) {
        if let Ok(mut m) = self.telemetry_events_emitted.lock() {
            *m.entry(event_type.to_string()).or_insert(0) += 1;
        }
    }

    pub fn record_telemetry_event_sampled_out(&self, event_type: &str) {
        if let Ok(mut m) = self.telemetry_events_sampled_out.lock() {
            *m.entry(event_type.to_string()).or_insert(0) += 1;
        }
    }

    pub fn record_telemetry_event_dropped(&self, reason: &str) {
        if let Ok(mut m) = self.telemetry_events_dropped.lock() {
            *m.entry(reason.to_string()).or_insert(0) += 1;
        }
    }

    pub fn set_telemetry_buffer_size(&self, size: i64) {
        if let Ok(mut n) = self.telemetry_buffer_size.lock() {
            *n = size;
        }
    }

    pub fn set_message_embeddings_pending(&self, count: i64) {
        if let Ok(mut n) = self.message_embeddings_pending.lock() {
            *n = count;
        }
    }

    pub fn set_db_queries_in_flight(&self, instance_type: &str, count: i64) {
        if let Ok(mut m) = self.db_queries_in_flight.lock() {
            m.insert(instance_type.to_string(), count);
        }
    }

    pub fn render(&self) -> String {
        let ns = self.namespace();
        let mut out = String::new();

        if let Ok(m) = self.api_requests.lock() {
            if !m.is_empty() {
                out.push_str(
                    "# HELP api_requests_total Total API requests\n# TYPE api_requests_total counter\n",
                );
                let mut keys: Vec<_> = m.keys().cloned().collect();
                keys.sort();
                for (method, endpoint, status) in keys {
                    let n = m[&(method.clone(), endpoint.clone(), status.clone())];
                    out.push_str(&format!(
                        "api_requests_total{{namespace=\"{}\",method=\"{}\",endpoint=\"{}\",status_code=\"{}\"}} {n}\n",
                        escape_label(ns),
                        escape_label(&method),
                        escape_label(&endpoint),
                        escape_label(&status),
                    ));
                }
            }
        }

        if let Ok(m) = self.api_request_duration.lock() {
            render_histogram(&mut out, ns, &m);
        }

        if let Ok(m) = self.messages_created.lock() {
            if !m.is_empty() {
                out.push_str(
                    "# HELP messages_created_total Total messages created\n# TYPE messages_created_total counter\n",
                );
                let mut keys: Vec<_> = m.keys().cloned().collect();
                keys.sort();
                for ws in keys {
                    let n = m[&ws];
                    out.push_str(&format!(
                        "messages_created_total{{namespace=\"{}\",workspace_name=\"{}\"}} {n}\n",
                        escape_label(ns),
                        escape_label(&ws),
                    ));
                }
            }
        }

        if let Ok(m) = self.dialectic_calls.lock() {
            if !m.is_empty() {
                out.push_str(
                    "# HELP dialectic_calls_total Total dialectic calls\n# TYPE dialectic_calls_total counter\n",
                );
                let mut keys: Vec<_> = m.keys().cloned().collect();
                keys.sort();
                for (ws, level) in keys {
                    let n = m[&(ws.clone(), level.clone())];
                    out.push_str(&format!(
                        "dialectic_calls_total{{namespace=\"{}\",workspace_name=\"{}\",reasoning_level=\"{}\"}} {n}\n",
                        escape_label(ns),
                        escape_label(&ws),
                        escape_label(&level),
                    ));
                }
            }
        }

        if let Ok(n) = self.embed_now_tasks_shed.lock() {
            if *n > 0 {
                out.push_str(
                    "# HELP embed_now_tasks_shed_total Immediate-embed background tasks skipped because MAX_PENDING_EMBED_TASKS was reached\n# TYPE embed_now_tasks_shed_total counter\n",
                );
                out.push_str(&format!(
                    "embed_now_tasks_shed_total{{namespace=\"{}\"}} {n}\n",
                    escape_label(ns),
                ));
            }
        }
        if let Ok(n) = self.embed_now_tasks_in_flight.lock() {
            if let Some(n) = *n {
                out.push_str(
                    "# HELP embed_now_tasks_in_flight Immediate-embed background tasks currently in flight for this process\n# TYPE embed_now_tasks_in_flight gauge\n",
                );
                out.push_str(&format!(
                    "embed_now_tasks_in_flight{{namespace=\"{}\"}} {n}\n",
                    escape_label(ns),
                ));
            }
        }

        if let Ok(m) = self.deriver_queue_items.lock() {
            if !m.is_empty() {
                out.push_str(
                    "# HELP deriver_queue_items_processed_total Total deriver queue items processed\n# TYPE deriver_queue_items_processed_total counter\n",
                );
                let mut keys: Vec<_> = m.keys().cloned().collect();
                keys.sort();
                for (ws, tt) in keys {
                    let n = m[&(ws.clone(), tt.clone())];
                    out.push_str(&format!(
                        "deriver_queue_items_processed_total{{namespace=\"{}\",workspace_name=\"{}\",task_type=\"{}\"}} {n}\n",
                        escape_label(ns),
                        escape_label(&ws),
                        escape_label(&tt),
                    ));
                }
            }
        }

        if let Ok(m) = self.deriver_tokens.lock() {
            if !m.is_empty() {
                out.push_str(
                    "# HELP deriver_tokens_processed_total Total tokens processed by the deriver\n# TYPE deriver_tokens_processed_total counter\n",
                );
                let mut keys: Vec<_> = m.keys().cloned().collect();
                keys.sort();
                for (tt, ty, comp) in keys {
                    let n = m[&(tt.clone(), ty.clone(), comp.clone())];
                    out.push_str(&format!(
                        "deriver_tokens_processed_total{{namespace=\"{}\",task_type=\"{}\",token_type=\"{}\",component=\"{}\"}} {n}\n",
                        escape_label(ns),
                        escape_label(&tt),
                        escape_label(&ty),
                        escape_label(&comp),
                    ));
                }
            }
        }

        if let Ok(m) = self.dialectic_tokens.lock() {
            if !m.is_empty() {
                out.push_str(
                    "# HELP dialectic_tokens_processed_total Total tokens processed by the dialectic\n# TYPE dialectic_tokens_processed_total counter\n",
                );
                let mut keys: Vec<_> = m.keys().cloned().collect();
                keys.sort();
                for (ty, comp, level) in keys {
                    let n = m[&(ty.clone(), comp.clone(), level.clone())];
                    out.push_str(&format!(
                        "dialectic_tokens_processed_total{{namespace=\"{}\",token_type=\"{}\",component=\"{}\",reasoning_level=\"{}\"}} {n}\n",
                        escape_label(ns),
                        escape_label(&ty),
                        escape_label(&comp),
                        escape_label(&level),
                    ));
                }
            }
        }

        if let Ok(m) = self.dreamer_tokens.lock() {
            if !m.is_empty() {
                out.push_str(
                    "# HELP dreamer_tokens_processed_total Total tokens processed by the dreamer\n# TYPE dreamer_tokens_processed_total counter\n",
                );
                let mut keys: Vec<_> = m.keys().cloned().collect();
                keys.sort();
                for (name, ty) in keys {
                    let n = m[&(name.clone(), ty.clone())];
                    out.push_str(&format!(
                        "dreamer_tokens_processed_total{{namespace=\"{}\",specialist_name=\"{}\",token_type=\"{}\"}} {n}\n",
                        escape_label(ns),
                        escape_label(&name),
                        escape_label(&ty),
                    ));
                }
            }
        }

        // CloudEvents / telemetry series: always emit HELP/TYPE + a 0 sample.
        let emitted = self
            .telemetry_events_emitted
            .lock()
            .ok()
            .map(|m| m.clone())
            .unwrap_or_default();
        render_labeled_counter(
            &mut out,
            "telemetry_events_emitted_total",
            "CloudEvents successfully placed on the emitter buffer",
            ns,
            "type",
            Some(&emitted),
            "unknown",
        );
        let sampled = self
            .telemetry_events_sampled_out
            .lock()
            .ok()
            .map(|m| m.clone())
            .unwrap_or_default();
        render_labeled_counter(
            &mut out,
            "telemetry_events_sampled_out_total",
            "CloudEvents intentionally dropped by HIGH_VOLUME_SAMPLE_RATE",
            ns,
            "type",
            Some(&sampled),
            "unknown",
        );
        let dropped = self
            .telemetry_events_dropped
            .lock()
            .ok()
            .map(|m| m.clone())
            .unwrap_or_default();
        render_dropped_counter(&mut out, ns, Some(&dropped));

        let buf = self
            .telemetry_buffer_size
            .lock()
            .ok()
            .map(|g| *g)
            .unwrap_or(0);
        out.push_str("# HELP telemetry_buffer_size Current size of the CloudEvents emitter buffer\n");
        out.push_str("# TYPE telemetry_buffer_size gauge\n");
        out.push_str(&format!(
            "telemetry_buffer_size{{namespace=\"{ns}\"}} {buf}\n",
            ns = escape_label(ns),
            buf = buf,
        ));

        let pending = self
            .message_embeddings_pending
            .lock()
            .ok()
            .map(|g| *g)
            .unwrap_or(0);
        out.push_str("# HELP message_embeddings_pending MessageEmbedding rows awaiting embedding (sync_state='pending'). Service-wide DB count, reported independently by every replica - aggregate with max() or avg(), never sum()\n");
        out.push_str("# TYPE message_embeddings_pending gauge\n");
        out.push_str(&format!(
            "message_embeddings_pending{{namespace=\"{ns}\"}} {pending}\n",
            ns = escape_label(ns),
            pending = pending,
        ));

        out.push_str("# HELP db_queries_in_flight DB statements currently executing on a connection for this instance\n");
        out.push_str("# TYPE db_queries_in_flight gauge\n");
        let mut db_keys: Vec<(String, i64)> = self
            .db_queries_in_flight
            .lock()
            .ok()
            .map(|m| m.iter().map(|(k, v)| (k.clone(), *v)).collect())
            .unwrap_or_default();
        if db_keys.is_empty() {
            db_keys.push(("api".into(), 0));
        }
        db_keys.sort_by(|a, b| a.0.cmp(&b.0));
        for (inst, n) in db_keys {
            out.push_str(&format!(
                "db_queries_in_flight{{namespace=\"{ns}\",instance_type=\"{inst}\"}} {n}\n",
                ns = escape_label(ns),
                inst = escape_label(&inst),
                n = n,
            ));
        }

        out
    }
}

fn render_labeled_counter(
    out: &mut String,
    name: &str,
    help: &str,
    ns: &str,
    extra_label: &str,
    map: Option<&HashMap<String, u64>>,
    empty_value: &str,
) {
    out.push_str(&format!("# HELP {name} {help}\n"));
    out.push_str(&format!("# TYPE {name} counter\n"));
    let mut keys: Vec<(String, u64)> = map
        .map(|m| m.iter().map(|(k, v)| (k.clone(), *v)).collect())
        .unwrap_or_default();
    if keys.is_empty() {
        keys.push((empty_value.to_string(), 0));
    }
    keys.sort_by(|a, b| a.0.cmp(&b.0));
    for (val, n) in keys {
        out.push_str(&format!(
            "{name}{{namespace=\"{ns}\",{extra_label}=\"{val}\"}} {n}\n",
            name = name,
            ns = escape_label(ns),
            extra_label = extra_label,
            val = escape_label(&val),
            n = n,
        ));
    }
}

fn render_dropped_counter(out: &mut String, ns: &str, map: Option<&HashMap<String, u64>>) {
    out.push_str("# HELP telemetry_events_dropped_total CloudEvents lost unintentionally (buffer_full or send_failed)\n");
    out.push_str("# TYPE telemetry_events_dropped_total counter\n");
    let mut counts: HashMap<String, u64> = HashMap::new();
    counts.insert("buffer_full".into(), 0);
    counts.insert("send_failed".into(), 0);
    if let Some(m) = map {
        for (k, v) in m {
            counts.insert(k.clone(), *v);
        }
    }
    let mut keys: Vec<_> = counts.keys().cloned().collect();
    keys.sort();
    for k in keys {
        let n = counts[&k];
        out.push_str(&format!(
            "telemetry_events_dropped_total{{namespace=\"{ns}\",reason=\"{reason}\"}} {n}\n",
            ns = escape_label(ns),
            reason = escape_label(&k),
            n = n,
        ));
    }
}

fn render_histogram(out: &mut String, ns: &str, map: &HashMap<(String, String), Hist>) {
    if map.is_empty() {
        return;
    }
    out.push_str(
        "# HELP api_request_duration_seconds API request latency in seconds\n# TYPE api_request_duration_seconds histogram\n",
    );
    let mut keys: Vec<_> = map.keys().cloned().collect();
    keys.sort();
    for (method, endpoint) in keys {
        let h = &map[&(method.clone(), endpoint.clone())];
        let base = format!(
            "namespace=\"{}\",method=\"{}\",endpoint=\"{}\"",
            escape_label(ns),
            escape_label(&method),
            escape_label(&endpoint),
        );
        for (i, bound) in DURATION_BUCKETS.iter().enumerate() {
            let le = format_le(*bound);
            out.push_str(&format!(
                "api_request_duration_seconds_bucket{{{base},le=\"{le}\"}} {}\n",
                h.buckets[i],
            ));
        }
        out.push_str(&format!(
            "api_request_duration_seconds_bucket{{{base},le=\"+Inf\"}} {}\n",
            h.buckets[DURATION_BUCKETS.len()],
        ));
        out.push_str(&format!(
            "api_request_duration_seconds_sum{{{base}}} {}\n",
            h.sum
        ));
        out.push_str(&format!(
            "api_request_duration_seconds_count{{{base}}} {}\n",
            h.count
        ));
    }
}

fn format_le(bound: f64) -> String {
    if (bound - bound.round()).abs() < 1e-12 {
        format!("{}", bound as i64)
    } else {
        let s = format!("{bound}");
        s
    }
}

fn escape_label(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"").replace('\n', "\\n")
}

/// Keep `/health` and `/metrics`. Collapse other dynamic segments to `{id}`.
pub fn normalize_endpoint(path: &str) -> String {
    let path = path.split('?').next().unwrap_or(path);
    if path == "/health" || path == "/metrics" || path == "/" {
        return path.to_string();
    }
    const KEEP: &[&str] = &[
        "v3",
        "keys",
        "workspaces",
        "list",
        "search",
        "queue",
        "status",
        "chat",
        "schedule_dream",
        "peers",
        "sessions",
        "representation",
        "card",
        "context",
        "clone",
        "summaries",
        "messages",
        "upload",
        "conclusions",
        "query",
        "scopes",
        "webhooks",
        "test",
        "config",
        "health",
        "metrics",
    ];
    let mut out = String::new();
    for seg in path.split('/') {
        if seg.is_empty() {
            continue;
        }
        out.push('/');
        if KEEP.contains(&seg) {
            out.push_str(seg);
        } else {
            out.push_str("{id}");
        }
    }
    if out.is_empty() {
        "/".into()
    } else {
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalize_keeps_health_and_collapses_ids() {
        assert_eq!(normalize_endpoint("/health"), "/health");
        assert_eq!(normalize_endpoint("/metrics"), "/metrics");
        assert_eq!(
            normalize_endpoint("/v3/workspaces/dropin-app/sessions/oat-milk/messages"),
            "/v3/workspaces/{id}/sessions/{id}/messages"
        );
    }

    #[test]
    fn nit_render_python_names_no_honcho_prefix_or_up() {
        let r = Registry::new("honcho");
        r.record_messages_created("ws", 2);
        r.record_dialectic_call("ws", "low");
        r.record_api_request("POST", "/v3/workspaces/{id}/chat", 200, 0.12);
        r.record_deriver_queue_item("ws", "ingestion", 1);
        r.record_deriver_tokens("ingestion", "input", "messages", 17);
        r.set_embed_now_tasks_in_flight(0);
        let body = r.render();
        assert!(!body.contains("honcho_up"), "{body}");
        assert!(!body.contains("honcho_api_requests"), "{body}");
        assert!(
            !body.contains("_created{") && !body.contains("_created\n"),
            "must not emit prometheus _created series: {body}"
        );
        assert!(body.contains("api_requests_total"), "{body}");
        assert!(
            body.contains("api_requests_total{namespace=\"honcho\",method=\"POST\",endpoint=\"/v3/workspaces/{id}/chat\",status_code=\"200\"} 1"),
            "{body}"
        );
        assert!(body.contains("messages_created_total"), "{body}");
        assert!(body.contains("workspace_name=\"ws\""), "{body}");
        assert!(body.contains("dialectic_calls_total"), "{body}");
        assert!(body.contains("api_request_duration_seconds_bucket"), "{body}");
        assert!(body.contains("le=\"0.05\""), "{body}");
        assert!(body.contains("le=\"120\""), "{body}");
        assert!(body.contains("le=\"+Inf\""), "{body}");
        assert!(body.contains("deriver_queue_items_processed_total"), "{body}");
        assert!(body.contains("deriver_tokens_processed_total"), "{body}");
        assert!(body.contains("embed_now_tasks_in_flight"), "{body}");
        assert!(!body.contains("honcho_messages_created"), "{body}");
        assert!(body.contains("telemetry_events_emitted_total"), "{body}");
        assert!(body.contains("telemetry_events_sampled_out_total"), "{body}");
        assert!(body.contains("telemetry_events_dropped_total"), "{body}");
        assert!(body.contains("telemetry_buffer_size"), "{body}");
        assert!(body.contains("message_embeddings_pending"), "{body}");
        assert!(body.contains("db_queries_in_flight"), "{body}");
        assert!(body.contains("instance_type=\"api\""), "{body}");
    }

    #[test]
    fn telemetry_series_zero_init_without_events() {
        let r = Registry::new("honcho");
        let body = r.render();
        assert!(
            body.contains("# HELP telemetry_events_emitted_total"),
            "{body}"
        );
        assert!(
            body.contains("# TYPE telemetry_events_emitted_total counter"),
            "{body}"
        );
        assert!(
            body.contains("telemetry_events_emitted_total{namespace=\"honcho\",type=\"unknown\"} 0"),
            "{body}"
        );
        assert!(
            body.contains("telemetry_events_sampled_out_total{namespace=\"honcho\",type=\"unknown\"} 0"),
            "{body}"
        );
        assert!(
            body.contains("telemetry_events_dropped_total{namespace=\"honcho\",reason=\"buffer_full\"} 0"),
            "{body}"
        );
        assert!(
            body.contains("telemetry_events_dropped_total{namespace=\"honcho\",reason=\"send_failed\"} 0"),
            "{body}"
        );
        assert!(
            body.contains("telemetry_buffer_size{namespace=\"honcho\"} 0"),
            "{body}"
        );
        assert!(
            body.contains("message_embeddings_pending{namespace=\"honcho\"} 0"),
            "{body}"
        );
        assert!(
            body.contains("db_queries_in_flight{namespace=\"honcho\",instance_type=\"api\"} 0"),
            "{body}"
        );
        assert!(!body.contains("honcho_up"), "{body}");
        assert!(
            !body.contains("_created{") && !body.contains("_created\n"),
            "{body}"
        );
    }

    #[test]
    fn render_contains_six_telemetry_series() {
        let body = Registry::new("honcho").render();
        for name in [
            "telemetry_events_emitted_total",
            "telemetry_events_sampled_out_total",
            "telemetry_events_dropped_total",
            "telemetry_buffer_size",
            "message_embeddings_pending",
            "db_queries_in_flight",
        ] {
            assert!(body.contains(name), "missing {name}: {body}");
        }
        assert!(
            body.contains("# HELP telemetry_events_emitted_total"),
            "{body}"
        );
        assert!(
            body.contains("# TYPE telemetry_events_emitted_total counter"),
            "{body}"
        );
        assert!(
            body.contains("type=\"unknown\"") || body.contains("type=\"queue.empty\""),
            "{body}"
        );
        assert!(body.contains("reason=\"buffer_full\""), "{body}");
        assert!(body.contains("instance_type=\"api\""), "{body}");
    }
}
