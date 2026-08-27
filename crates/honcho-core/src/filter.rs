//! Python `src/utils/filter.py` — in-memory filter DSL.
//!
//! Operators: AND / OR / NOT, eq (bare value), ne, gte, lte, gt, lt, in,
//! contains, icontains, wildcard `*`, nested `metadata`. Invalid filters are
//! 422 (`HonchoError::Invalid`) with Python-shaped detail strings.

use chrono::{DateTime, NaiveDate, NaiveDateTime, Utc};
use serde_json::Value;

use crate::error::{HonchoError, Result};
use crate::types::{Conclusion, Message, Peer, Session, Workspace};

const MAX_DEPTH: usize = 5;
const COMPARISON_OPS: &[&str] = &["gte", "lte", "gt", "lt", "ne", "in", "contains", "icontains"];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResourceKind {
    Workspace,
    Peer,
    Session,
    Message,
    Conclusion,
}

impl ResourceKind {
    fn name(self) -> &'static str {
        match self {
            Self::Workspace => "Workspace",
            Self::Peer => "Peer",
            Self::Session => "Session",
            Self::Message => "Message",
            // Python filter.py applies Document columns to conclusions.
            Self::Conclusion => "Document",
        }
    }

    fn allowed(self, key: &str) -> bool {
        match self {
            Self::Message => matches!(
                key,
                "workspace_id" | "session_id" | "peer_id" | "token_count" | "created_at" | "metadata"
            ),
            Self::Conclusion => matches!(
                key,
                "id" | "workspace_id" | "session_id" | "session_name"
                    | "observer_id" | "observed_id" | "observer" | "observed"
                    | "metadata" | "level" | "created_at" | "content" | "times_derived"
            ),
            Self::Workspace | Self::Peer | Self::Session => matches!(
                key,
                "id" | "created_at" | "is_active" | "workspace_id" | "session_id" | "peer_id" | "metadata"
            ),
        }
    }
}

#[derive(Clone, Debug)]
enum Field {
    Text(String),
    Number(f64),
    Bool(bool),
    Datetime(DateTime<Utc>),
    Json(Value),
    Null,
}

trait Filterable {
    fn kind() -> ResourceKind;
    fn field(&self, key: &str) -> Option<Field>;
}

impl Filterable for Workspace {
    fn kind() -> ResourceKind {
        ResourceKind::Workspace
    }
    fn field(&self, key: &str) -> Option<Field> {
        match key {
            "id" => Some(Field::Text(self.id.clone())),
            "created_at" => Some(Field::Datetime(self.created_at)),
            "metadata" => Some(Field::Json(self.metadata.clone())),
            _ => None,
        }
    }
}

impl Filterable for Peer {
    fn kind() -> ResourceKind {
        ResourceKind::Peer
    }
    fn field(&self, key: &str) -> Option<Field> {
        match key {
            "id" => Some(Field::Text(self.id.clone())),
            "workspace_id" => Some(Field::Text(self.workspace_id.clone())),
            "created_at" => Some(Field::Datetime(self.created_at)),
            "metadata" => Some(Field::Json(self.metadata.clone())),
            _ => None,
        }
    }
}

impl Filterable for Session {
    fn kind() -> ResourceKind {
        ResourceKind::Session
    }
    fn field(&self, key: &str) -> Option<Field> {
        match key {
            "id" => Some(Field::Text(self.id.clone())),
            "workspace_id" => Some(Field::Text(self.workspace_id.clone())),
            "is_active" => Some(Field::Bool(self.is_active)),
            "created_at" => Some(Field::Datetime(self.created_at)),
            "metadata" => Some(Field::Json(self.metadata.clone())),
            _ => None,
        }
    }
}

impl Filterable for Message {
    fn kind() -> ResourceKind {
        ResourceKind::Message
    }
    fn field(&self, key: &str) -> Option<Field> {
        match key {
            "workspace_id" => Some(Field::Text(self.workspace_id.clone())),
            "session_id" => Some(Field::Text(self.session_id.clone())),
            "peer_id" => Some(Field::Text(self.peer_id.clone())),
            "token_count" => Some(Field::Number(self.token_count as f64)),
            "created_at" => Some(Field::Datetime(self.created_at)),
            "metadata" => Some(Field::Json(self.metadata.clone())),
            _ => None,
        }
    }
}

impl Filterable for Conclusion {
    fn kind() -> ResourceKind {
        ResourceKind::Conclusion
    }
    fn field(&self, key: &str) -> Option<Field> {
        match key {
            "id" => Some(Field::Text(self.id.clone())),
            "workspace_id" => Some(Field::Text(self.workspace_id.clone())),
            "observer_id" | "observer" => Some(Field::Text(self.observer_id.clone())),
            "observed_id" | "observed" => Some(Field::Text(self.observed_id.clone())),
            "session_id" | "session_name" => match &self.session_id {
                Some(s) => Some(Field::Text(s.clone())),
                None => Some(Field::Null),
            },
            "level" => Some(Field::Text(self.level.clone())),
            "content" => Some(Field::Text(self.content.clone())),
            "created_at" => Some(Field::Datetime(self.created_at)),
            "times_derived" => Some(Field::Number(self.times_derived as f64)),
            "metadata" => Some(Field::Json(self.metadata.clone())),
            _ => None,
        }
    }
}

fn err(msg: impl Into<String>) -> HonchoError {
    HonchoError::invalid(msg.into())
}

pub fn apply_workspaces(items: Vec<Workspace>, filters: Option<&Value>) -> Result<Vec<Workspace>> {
    apply(items, filters)
}
pub fn apply_peers(items: Vec<Peer>, filters: Option<&Value>) -> Result<Vec<Peer>> {
    apply(items, filters)
}
pub fn apply_sessions(items: Vec<Session>, filters: Option<&Value>) -> Result<Vec<Session>> {
    apply(items, filters)
}
pub fn apply_messages(items: Vec<Message>, filters: Option<&Value>) -> Result<Vec<Message>> {
    apply(items, filters)
}
pub fn apply_conclusions(items: Vec<Conclusion>, filters: Option<&Value>) -> Result<Vec<Conclusion>> {
    apply(items, filters)
}

fn apply<T: Filterable>(items: Vec<T>, filters: Option<&Value>) -> Result<Vec<T>> {
    let Some(filters) = filters else {
        return Ok(items);
    };
    if filters.is_null() {
        return Ok(items);
    };
    let Some(obj) = filters.as_object() else {
        return Err(err("Invalid filter configuration"));
    };
    if obj.is_empty() {
        return Ok(items);
    }
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        if matches_item(&item, filters, 0)? {
            out.push(item);
        }
    }
    Ok(out)
}

fn matches_item<T: Filterable>(item: &T, filter: &Value, depth: usize) -> Result<bool> {
    if depth > MAX_DEPTH {
        return Err(err("Filter nesting exceeds maximum depth of 5"));
    }
    let obj = filter.as_object().ok_or_else(|| err("Invalid filter configuration"))?;
    let mut ok = true;
    let mut any = false;

    if let Some(and_v) = obj.get("AND") {
        let list = and_v
            .as_array()
            .ok_or_else(|| err(format!("AND operator must contain a list, got {}", type_name(and_v))))?;
        let mut and_ok = true;
        let mut and_any = false;
        for sub in list {
            and_any = true;
            if !matches_item(item, sub, depth + 1)? {
                and_ok = false;
                break;
            }
        }
        if and_any {
            ok &= and_ok;
            any = true;
        }
    }
    if let Some(or_v) = obj.get("OR") {
        let list = or_v
            .as_array()
            .ok_or_else(|| err(format!("OR operator must contain a list, got {}", type_name(or_v))))?;
        let mut or_ok = false;
        let mut or_any = false;
        for sub in list {
            or_any = true;
            if matches_item(item, sub, depth + 1)? {
                or_ok = true;
                break;
            }
        }
        if or_any {
            ok &= or_ok;
            any = true;
        }
    }
    if let Some(not_v) = obj.get("NOT") {
        if not_v.is_null() {
            return Err(err("NOT operator cannot be None"));
        }
        let list = not_v
            .as_array()
            .ok_or_else(|| err(format!("NOT operator must contain a list, got {}", type_name(not_v))))?;
        for sub in list {
            any = true;
            // Python `IS NOT TRUE`: a failed / null-ish sub-condition is kept.
            if matches_item(item, sub, depth + 1)? {
                ok = false;
                break;
            }
        }
    }

    for (key, value) in obj {
        if key == "AND" || key == "OR" || key == "NOT" {
            continue;
        }
        any = true;
        if !field_matches(item, key, value)? {
            ok = false;
            break;
        }
    }

    if !any {
        return Ok(true);
    }
    Ok(ok)
}

fn field_matches<T: Filterable>(item: &T, key: &str, value: &Value) -> Result<bool> {
    let kind = T::kind();
    if !kind.allowed(key) {
        return Err(err(format!(
            "Column '{key}' is not allowed to be filtered on or does not exist on {}",
            kind.name()
        )));
    }
    let field = item.field(key).ok_or_else(|| {
        err(format!("Column '{key}' does not exist on {}", kind.name()))
    })?;

    if value.as_str() == Some("*") {
        return Ok(true);
    }
    if value.is_null() {
        return Ok(matches!(field, Field::Null));
    }

    let is_json = matches!(field, Field::Json(_));

    if value.is_array() && !is_json {
        return comparison_matches(&field, key, &{
            let mut m = serde_json::Map::new();
            m.insert("in".into(), value.clone());
            Value::Object(m)
        });
    }

    if let Some(obj) = value.as_object() {
        let is_cmp = obj.keys().any(|k| COMPARISON_OPS.contains(&k.as_str()));
        if is_cmp {
            return comparison_matches(&field, key, value);
        }
        if is_json {
            return nested_metadata_matches(&field, obj);
        }
        return Err(err(format!(
            "Invalid filter for column '{key}': unsupported operator(s) {:?}. Expected one of {:?} or a scalar value.",
            {
                let mut ks: Vec<&str> = obj.keys().map(|s| s.as_str()).collect();
                ks.sort();
                ks
            },
            {
                let mut ops = COMPARISON_OPS.to_vec();
                ops.sort();
                ops
            }
        )));
    }

    if is_json {
        return Err(err(format!(
            "Invalid filter for column '{key}': a JSONB column takes an object, optionally under 'contains'"
        )));
    }
    eq_scalar(&field, key, value)
}

fn comparison_matches(field: &Field, key: &str, comparisons: &Value) -> Result<bool> {
    let obj = comparisons.as_object().unwrap();
    for (operator, op_value) in obj {
        if !COMPARISON_OPS.contains(&operator.as_str()) {
            return Err(err(format!("Unsupported comparison operator: {operator}")));
        }
        if op_value.as_str() == Some("*") {
            continue;
        }
        if op_value.is_null() {
            if operator != "ne" {
                return Err(err(format!(
                    "Operator '{operator}' does not accept null. Use {{\"ne\": null}} for a not-null check, or null on its own for a null check."
                )));
            }
            if matches!(field, Field::Null) {
                return Ok(false);
            }
            continue;
        }
        let hit = match operator.as_str() {
            "gte" => cmp_ord(field, key, op_value, |o| o != std::cmp::Ordering::Less)?,
            "lte" => cmp_ord(field, key, op_value, |o| o != std::cmp::Ordering::Greater)?,
            "gt" => cmp_ord(field, key, op_value, |o| o == std::cmp::Ordering::Greater)?,
            "lt" => cmp_ord(field, key, op_value, |o| o == std::cmp::Ordering::Less)?,
            "ne" => {
                if matches!(field, Field::Null) {
                    true
                } else {
                    !eq_scalar(field, key, op_value)?
                }
            }
            "in" => {
                let arr = op_value.as_array().ok_or_else(|| {
                    err(format!(
                        "Invalid value for 'in' operator: {op_value}. Expected an iterable (list, tuple, set), got {}",
                        type_name(op_value)
                    ))
                })?;
                if arr.iter().any(|v| v.as_str() == Some("*")) {
                    continue;
                }
                let mut found = false;
                for v in arr {
                    if eq_scalar(field, key, v)? {
                        found = true;
                        break;
                    }
                }
                found
            }
            "contains" => contains_op(field, key, op_value, false)?,
            "icontains" => contains_op(field, key, op_value, true)?,
            _ => false,
        };
        if !hit {
            return Ok(false);
        }
    }
    Ok(true)
}

fn contains_op(field: &Field, key: &str, op_value: &Value, _insensitive: bool) -> Result<bool> {
    match field {
        Field::Json(j) => {
            if !(op_value.is_object() || op_value.is_array()) {
                return Err(err(format!(
                    "Invalid filter for column '{key}': a JSONB column takes an object, optionally under 'contains'"
                )));
            }
            Ok(json_contains(j, op_value))
        }
        Field::Text(s) => {
            let needle = op_value.as_str().map(|x| x.to_string()).unwrap_or_else(|| {
                op_value.to_string().trim_matches('"').to_string()
            });
            Ok(s.to_lowercase().contains(&needle.to_lowercase()))
        }
        _ => Err(err(format!(
            "Operator 'contains' requires a text column, but '{key}' is {}",
            field_type_name(field)
        ))),
    }
}

fn nested_metadata_matches(field: &Field, metadata: &serde_json::Map<String, Value>) -> Result<bool> {
    let Field::Json(json) = field else {
        return Ok(false);
    };
    for (name, value) in metadata {
        if value.as_str() == Some("*") {
            continue;
        }
        if let Some(obj) = value.as_object() {
            if obj.keys().any(|k| COMPARISON_OPS.contains(&k.as_str())) {
                let astext = json.get(name).cloned();
                let cmp_field = match astext {
                    None => Field::Null,
                    Some(v) => json_as_field(&v),
                };
                if !comparison_matches(&cmp_field, name, value)? {
                    return Ok(false);
                }
                continue;
            }
        }
        if !json_contains(json, &serde_json::json!({ name: value })) {
            return Ok(false);
        }
    }
    Ok(true)
}

fn json_as_field(v: &Value) -> Field {
    match v {
        Value::Null => Field::Null,
        Value::Bool(b) => Field::Text(if *b { "true".into() } else { "false".into() }),
        Value::Number(n) => {
            if let Some(f) = n.as_f64() {
                Field::Number(f)
            } else {
                Field::Text(n.to_string())
            }
        }
        Value::String(s) => {
            if let Some(dt) = parse_datetime(s) {
                Field::Datetime(dt)
            } else if let Ok(n) = s.parse::<f64>() {
                Field::Number(n)
            } else {
                Field::Text(s.clone())
            }
        }
        other => Field::Text(other.to_string()),
    }
}

fn json_contains(hay: &Value, needle: &Value) -> bool {
    match (hay, needle) {
        (Value::Object(h), Value::Object(n)) => n.iter().all(|(k, v)| {
            h.get(k).map(|hv| json_contains(hv, v)).unwrap_or(false)
        }),
        (Value::Array(h), Value::Array(n)) => n.iter().all(|nv| h.iter().any(|hv| json_contains(hv, nv))),
        (h, n) => h == n,
    }
}

fn eq_scalar(field: &Field, key: &str, value: &Value) -> Result<bool> {
    if matches!(field, Field::Null) {
        return Ok(value.is_null());
    }
    match field {
        Field::Text(s) => {
            let v = value.as_str().ok_or_else(|| {
                err(format!(
                    "Invalid value for column '{key}': expected a string, got {}",
                    type_name(value)
                ))
            })?;
            Ok(s == v)
        }
        Field::Number(n) => {
            let v = coerce_number(value, key)?;
            Ok((*n - v).abs() < f64::EPSILON)
        }
        Field::Bool(b) => {
            let v = value.as_bool().ok_or_else(|| {
                err(format!(
                    "Invalid value for column '{key}': expected true or false, got {}",
                    type_name(value)
                ))
            })?;
            Ok(*b == v)
        }
        Field::Datetime(dt) => {
            let other = coerce_datetime(value, key)?;
            Ok(*dt == other)
        }
        Field::Json(_) | Field::Null => Ok(false),
    }
}

fn cmp_ord(
    field: &Field,
    key: &str,
    value: &Value,
    pred: impl Fn(std::cmp::Ordering) -> bool,
) -> Result<bool> {
    if matches!(field, Field::Null) {
        return Ok(false);
    }
    match field {
        Field::Number(n) => {
            let v = coerce_number(value, key)?;
            Ok(pred(n.partial_cmp(&v).unwrap_or(std::cmp::Ordering::Equal)))
        }
        Field::Datetime(dt) => {
            let other = coerce_datetime(value, key)?;
            Ok(pred(dt.cmp(&other)))
        }
        Field::Text(s) => {
            let v = value.as_str().map(|x| x.to_string()).unwrap_or_else(|| value.to_string());
            Ok(pred(s.cmp(&v)))
        }
        Field::Bool(b) => {
            let v = if let Some(bv) = value.as_bool() {
                bv
            } else {
                return Ok(false);
            };
            Ok(pred(b.cmp(&v)))
        }
        Field::Json(_) | Field::Null => Ok(false),
    }
}

fn coerce_number(value: &Value, key: &str) -> Result<f64> {
    if let Some(n) = value.as_f64() {
        return Ok(n);
    }
    if let Some(s) = value.as_str() {
        return s.parse::<f64>().map_err(|_| {
            err(format!(
                "Invalid numeric value: {value}. Expected a number, got {}",
                type_name(value)
            ))
        });
    }
    Err(err(format!(
        "Invalid numeric value: {value}. Expected a number, got {}",
        type_name(value)
    )))
    .map_err(|e| {
        let _ = key;
        e
    })
}

fn coerce_datetime(value: &Value, key: &str) -> Result<DateTime<Utc>> {
    if let Some(s) = value.as_str() {
        return parse_datetime(s).ok_or_else(|| err(format!("Invalid datetime value: {s}")));
    }
    Err(err(format!(
        "Invalid value for column '{key}': expected a datetime, got {}",
        type_name(value)
    )))
}

fn parse_datetime(value: &str) -> Option<DateTime<Utc>> {
    let value = value.trim();
    if let Ok(dt) = DateTime::parse_from_rfc3339(value) {
        return Some(dt.with_timezone(&Utc));
    }
    let naive_fmts = [
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%dT%H:%M:%S%.f",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H:%M:%S%.f",
    ];
    for fmt in naive_fmts {
        if let Ok(ndt) = NaiveDateTime::parse_from_str(value, fmt) {
            return Some(DateTime::<Utc>::from_naive_utc_and_offset(ndt, Utc));
        }
    }
    if let Ok(d) = NaiveDate::parse_from_str(value, "%Y-%m-%d") {
        return d
            .and_hms_opt(0, 0, 0)
            .map(|ndt| DateTime::<Utc>::from_naive_utc_and_offset(ndt, Utc));
    }
    None
}

fn type_name(v: &Value) -> &'static str {
    match v {
        Value::Null => "NoneType",
        Value::Bool(_) => "bool",
        Value::Number(_) => "int",
        Value::String(_) => "str",
        Value::Array(_) => "list",
        Value::Object(_) => "dict",
    }
}

fn field_type_name(f: &Field) -> &'static str {
    match f {
        Field::Text(_) => "str",
        Field::Number(_) => "int",
        Field::Bool(_) => "bool",
        Field::Datetime(_) => "datetime",
        Field::Json(_) => "dict",
        Field::Null => "NoneType",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::TimeZone;
    use serde_json::json;

    fn msg(peer: &str, meta: Value) -> Message {
        Message {
            id: "m1".into(),
            workspace_id: "w".into(),
            session_id: "s".into(),
            peer_id: peer.into(),
            content: "hello".into(),
            metadata: meta,
            created_at: Utc.with_ymd_and_hms(2026, 1, 1, 0, 0, 0).unwrap(),
            token_count: 2,
        }
    }

    #[test]
    fn eq_peer_id() {
        let items = vec![msg("alice", json!({})), msg("bob", json!({}))];
        let out = apply_messages(items, Some(&json!({"peer_id": "alice"}))).unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].peer_id, "alice");
    }

    #[test]
    fn in_operator() {
        let items = vec![msg("alice", json!({})), msg("bob", json!({})), msg("cara", json!({}))];
        let out = apply_messages(items, Some(&json!({"peer_id": {"in": ["alice", "cara"]}}))).unwrap();
        assert_eq!(out.iter().map(|m| m.peer_id.as_str()).collect::<Vec<_>>(), vec!["alice", "cara"]);
    }

    #[test]
    fn metadata_contains() {
        let items = vec![
            msg("alice", json!({"type": "user", "tag": "a"})),
            msg("bob", json!({"type": "agent"})),
        ];
        let out = apply_messages(items, Some(&json!({"metadata": {"type": "user"}}))).unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].peer_id, "alice");
    }

    #[test]
    fn and_or() {
        let items = vec![
            msg("alice", json!({"env": "prod"})),
            msg("bob", json!({"env": "prod"})),
            msg("alice", json!({"env": "dev"})),
        ];
        let f = json!({
            "AND": [
                {"peer_id": "alice"},
                {"OR": [{"metadata": {"env": "prod"}}, {"metadata": {"env": "dev"}}]}
            ]
        });
        let out = apply_messages(items, Some(&f)).unwrap();
        assert_eq!(out.len(), 2);
        assert!(out.iter().all(|m| m.peer_id == "alice"));
    }

    #[test]
    fn unknown_column_is_invalid() {
        let items = vec![msg("alice", json!({}))];
        let err = apply_messages(items, Some(&json!({"nope": "x"}))).unwrap_err();
        let s = err.to_string();
        assert!(s.contains("not allowed") || s.contains("does not exist"), "{s}");
    }

    #[test]
    fn message_id_not_filterable() {
        let items = vec![msg("alice", json!({}))];
        let err = apply_messages(items, Some(&json!({"id": "m1"}))).unwrap_err();
        assert!(err.to_string().contains("id"));
    }

    #[test]
    fn wildcard_matches_all() {
        let items = vec![msg("alice", json!({})), msg("bob", json!({}))];
        let out = apply_messages(items, Some(&json!({"peer_id": "*"}))).unwrap();
        assert_eq!(out.len(), 2);
    }

    #[test]
    fn not_excludes() {
        let items = vec![msg("alice", json!({})), msg("bob", json!({}))];
        let out = apply_messages(items, Some(&json!({"NOT": [{"peer_id": "alice"}]}))).unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].peer_id, "bob");
    }

    #[test]
    fn contains_text_on_peer_id() {
        let items = vec![msg("alice", json!({})), msg("bob", json!({}))];
        let out = apply_messages(items, Some(&json!({"peer_id": {"contains": "ALI"}}))).unwrap();
        assert_eq!(out.len(), 1);
    }

    fn conclusion(observer: &str, observed: &str, level: &str) -> Conclusion {
        Conclusion {
            id: format!("{observer}-{observed}-{level}"),
            content: "fact".into(),
            observer_id: observer.into(),
            observed_id: observed.into(),
            session_id: Some("s1".into()),
            level: level.into(),
            created_at: Utc.with_ymd_and_hms(2026, 1, 1, 0, 0, 0).unwrap(),
            times_derived: 1,
            workspace_id: "w".into(),
            metadata: json!({}),
        }
    }

    #[test]
    fn conclusion_observer_observed_and_level() {
        let items = vec![
            conclusion("alice", "alice", "explicit"),
            conclusion("alice", "bob", "explicit"),
            conclusion("alice", "alice", "deductive"),
        ];
        let out = apply_conclusions(
            items,
            Some(&json!({"observer_id": "alice", "observed_id": "alice", "level": "explicit"})),
        )
        .unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].observed_id, "alice");
        assert_eq!(out[0].level, "explicit");
    }

    #[test]
    fn conclusion_observer_alias() {
        let items = vec![conclusion("alice", "bob", "explicit"), conclusion("cara", "bob", "explicit")];
        let out = apply_conclusions(items, Some(&json!({"observer": "alice", "observed": "bob"}))).unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].observer_id, "alice");
    }

    #[test]
    fn conclusion_unknown_column_422() {
        let items = vec![conclusion("alice", "alice", "explicit")];
        let err = apply_conclusions(items, Some(&json!({"nope": "x"}))).unwrap_err();
        assert!(err.to_string().contains("not allowed") || err.to_string().contains("does not exist"));
    }
}
