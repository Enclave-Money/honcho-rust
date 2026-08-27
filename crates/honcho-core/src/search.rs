//! Lexical ranking helpers and Reciprocal Rank Fusion.
//!
//! SQLite/Postgres `search_messages` uses FTS + escaped ILIKE (Python
//! `_fulltext_search`). In-process BM25 remains for tests/docs. Semantic
//! lists (when embeddings exist) are fused via RRF k=60.

use std::collections::HashMap;
use std::hash::Hash;

/// Robertson/Sparck Jones BM25 parameters used by this rewrite.
pub const BM25_K1: f64 = 1.2;
pub const BM25_B: f64 = 0.75;
/// Python `reciprocal_rank_fusion(..., k=60)`.
pub const RRF_K: i32 = 60;
/// Python `src.utils.formatting.ILIKE_ESCAPE_CHAR`.
pub const ILIKE_ESCAPE_CHAR: char = '\\';

/// Escape `%`, `_`, and `\\` so user input is literal in SQL ILIKE.
pub fn escape_ilike_pattern(text: &str) -> String {
    text.replace('\\', "\\\\")
        .replace('%', "\\%")
        .replace('_', "\\_")
}

/// Python `_fulltext_search` special-char gate: ILIKE-only when these appear.
pub fn has_fts_special_chars(query: &str) -> bool {
    query.chars().any(|c| {
        matches!(
            c,
            '~' | '`' | '!' | '@' | '#' | '$' | '%' | '^' | '&' | '*' | '(' | ')'
                | '_' | '+' | '=' | '[' | ']' | '{' | '}' | ';' | '\'' | ':' | '"'
                | '\\' | '|' | ',' | '.' | '<' | '>' | '/' | '?' | '-'
        )
    })
}

/// Safe FTS5 MATCH expression: alphanumeric tokens, each quoted, AND-joined
/// (Postgres `plainto_tsquery`-like). `None` if nothing remains to match.
pub fn sanitize_fts5_match(query: &str) -> Option<String> {
    let tokens: Vec<String> = query
        .split(|c: char| !c.is_alphanumeric())
        .filter(|t| !t.is_empty())
        .filter(|t| {
            let u = t.to_ascii_uppercase();
            u != "AND" && u != "OR" && u != "NOT" && u != "NEAR"
        })
        .map(|t| format!("\"{t}\""))
        .collect();
    if tokens.is_empty() {
        None
    } else {
        Some(tokens.join(" AND "))
    }
}

/// Very small English stemmer approximating Postgres `to_tsvector('english')`.
fn stem_en(word: &str) -> String {
    let w = word.to_lowercase();
    if w.len() <= 3 {
        return w;
    }
    for suf in [
        "ational", "fulness", "iveness", "ization", "ousness", "ingly",
        "ation", "ment", "ness", "ical", "fully", "ously", "ies", "ied",
        "ing", "ers", "ied", "ily", "ely", "ed", "ly", "es", "s",
    ] {
        if w.len() > suf.len() + 2 && w.ends_with(suf) {
            let stem = &w[..w.len() - suf.len()];
            if stem.len() >= 3 {
                return stem.to_string();
            }
        }
    }
    w
}

/// Lowercase alphanumeric tokens with light English stemming.
pub fn tokenize(text: &str) -> Vec<String> {
    text.to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|t| !t.is_empty())
        .map(stem_en)
        .collect()
}

fn term_freq(tokens: &[String]) -> HashMap<&str, f64> {
    let mut tf = HashMap::new();
    for t in tokens {
        *tf.entry(t.as_str()).or_insert(0.0) += 1.0;
    }
    tf
}

/// BM25 scores for `query` against each document. Higher is more relevant.
pub fn bm25_scores(query: &str, docs: &[impl AsRef<str>]) -> Vec<f64> {
    let q_tokens = tokenize(query);
    let n = docs.len() as f64;
    if n == 0.0 {
        return Vec::new();
    }
    let tokenized: Vec<Vec<String>> = docs.iter().map(|d| tokenize(d.as_ref())).collect();
    let avgdl = if tokenized.is_empty() {
        0.0
    } else {
        tokenized.iter().map(|t| t.len() as f64).sum::<f64>() / n
    };

    let mut df: HashMap<&str, f64> = HashMap::new();
    if !q_tokens.is_empty() {
        for tokens in &tokenized {
            let mut seen = std::collections::HashSet::new();
            for t in tokens {
                if seen.insert(t.as_str()) {
                    *df.entry(t.as_str()).or_insert(0.0) += 1.0;
                }
            }
        }
    }

    let mut scores = Vec::with_capacity(docs.len());
    for (i, tokens) in tokenized.iter().enumerate() {
        let mut score = 0.0;
        if !q_tokens.is_empty() {
            let tf = term_freq(tokens);
            let dl = tokens.len() as f64;
            let mut seen_q = std::collections::HashSet::new();
            for qt in &q_tokens {
                if !seen_q.insert(qt.as_str()) {
                    continue;
                }
                let n_qi = *df.get(qt.as_str()).unwrap_or(&0.0);
                let idf = ((n - n_qi + 0.5) / (n_qi + 0.5) + 1.0).ln();
                let f = *tf.get(qt.as_str()).unwrap_or(&0.0);
                let denom = f + BM25_K1 * (1.0 - BM25_B + BM25_B * (if avgdl > 0.0 { dl / avgdl } else { 0.0 }));
                if denom > 0.0 {
                    score += idf * (f * (BM25_K1 + 1.0)) / denom;
                }
            }
        }
        // Python FTS also falls back to ILIKE `%query%`.
        let hay = docs[i].as_ref().to_lowercase();
        let needle = query.trim().to_lowercase();
        if !needle.is_empty() && hay.contains(&needle) {
            score += 0.01;
        }
        scores.push(score);
    }
    scores
}

/// Cosine similarity in [-1, 1]; empty vectors yield 0.
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    if n == 0 {
        return 0.0;
    }
    let mut dot = 0.0f32;
    let mut na = 0.0f32;
    let mut nb = 0.0f32;
    for i in 0..n {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    if na == 0.0 || nb == 0.0 {
        0.0
    } else {
        dot / (na.sqrt() * nb.sqrt())
    }
}

/// Rank document indices by BM25 (desc). Zero-score docs are dropped.
pub fn bm25_rank_indices(query: &str, docs: &[impl AsRef<str>]) -> Vec<usize> {
    let scores = bm25_scores(query, docs);
    let mut idx: Vec<usize> = (0..docs.len()).filter(|&i| scores[i] > 0.0).collect();
    idx.sort_by(|&a, &b| {
        scores[b]
            .partial_cmp(&scores[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.cmp(&b))
    });
    idx
}

/// Combine ranked lists with Reciprocal Rank Fusion.
///
/// `RRF_score = sum(1 / (k + rank_i))` over lists that contain the item
/// (1-indexed ranks), matching Python `reciprocal_rank_fusion`.
pub fn reciprocal_rank_fusion<T>(lists: &[Vec<T>], k: i32, limit: usize) -> Vec<T>
where
    T: Clone + Eq + Hash,
{
    if lists.is_empty() {
        return Vec::new();
    }
    let k = k.max(0) as f64;
    let mut scores: HashMap<T, f64> = HashMap::new();
    let mut order: Vec<T> = Vec::new();
    for list in lists {
        for (rank, item) in list.iter().enumerate() {
            let contrib = 1.0 / (k + (rank as f64) + 1.0);
            if let Some(s) = scores.get_mut(item) {
                *s += contrib;
            } else {
                scores.insert(item.clone(), contrib);
                order.push(item.clone());
            }
        }
    }
    let mut ranked = order;
    ranked.sort_by(|a, b| {
        let sa = scores.get(a).copied().unwrap_or(0.0);
        let sb = scores.get(b).copied().unwrap_or(0.0);
        sb.partial_cmp(&sa)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    ranked.truncate(limit);
    ranked
}

/// Conclusion/document ranking matching Python `query_documents`.
///
/// * If `query_embedding` is `Some`, cosine-rank stored vectors only
///   (`distance = 1 - sim`), apply `max_distance`. No lexical RRF mix.
/// * If no query embedding, lexical term-overlap only (`distance = 1 - min(score, 1)`).
pub fn rank_documents_hybrid(
    query: &str,
    ids: &[String],
    contents: &[impl AsRef<str>],
    embeddings: &[Option<Vec<f32>>],
    query_embedding: Option<&[f32]>,
    max_distance: Option<f64>,
    top_k: usize,
) -> Vec<String> {
    let n = ids.len().min(contents.len()).min(embeddings.len());
    if n == 0 || top_k == 0 {
        return Vec::new();
    }

    if query_embedding.is_none() {
        let mut lexical_scored: Vec<(f64, usize)> = (0..n)
            .map(|i| {
                (
                    crate::deriver::term_overlap_score(query, contents[i].as_ref()),
                    i,
                )
            })
            .collect();
        if let Some(max_d) = max_distance {
            lexical_scored.retain(|(score, _)| {
                let dist = 1.0 - (*score).min(1.0);
                dist <= max_d
            });
        }
        lexical_scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        return lexical_scored
            .into_iter()
            .take(top_k)
            .map(|(_, i)| ids[i].clone())
            .collect();
    }

    let qemb = query_embedding.unwrap();
    let mut semantic: Vec<(f32, usize)> = Vec::new();
    for i in 0..n {
        let Some(emb) = embeddings[i].as_deref() else {
            continue;
        };
        let sim = cosine_similarity(qemb, emb);
        if let Some(max_d) = max_distance {
            let dist = 1.0 - sim as f64;
            if dist > max_d {
                continue;
            }
        }
        semantic.push((sim, i));
    }
    semantic.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    semantic
        .into_iter()
        .take(top_k)
        .map(|(_, i)| ids[i].clone())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bm25_repeats_rank_above_single_mention() {
        let docs = [
            "Priya said hello once and sat down.".to_string(),
            "Priya Priya Priya oat milk oat milk Priya.".to_string(),
            "unrelated weather report".to_string(),
        ];
        let ranked = bm25_rank_indices("Priya", &docs);
        assert!(!ranked.is_empty(), "Priya should hit");
        assert_eq!(ranked[0], 1, "repeated Priya should rank first, got {ranked:?}");
        assert!(ranked.contains(&0), "single mention still included");
        assert!(!ranked.contains(&2), "unrelated doc should drop");
    }

    #[test]
    fn rrf_item_in_both_lists_ranks_above_item_in_one() {
        let lexical = vec!["only-lex", "both"];
        let semantic = vec!["only-sem", "both"];
        let fused = reciprocal_rank_fusion(&[lexical, semantic], RRF_K, 10);
        assert_eq!(fused[0], "both", "item in both lists should win: {fused:?}");
        assert!(fused.contains(&"only-lex"));
        assert!(fused.contains(&"only-sem"));
    }

    #[test]
    fn rrf_empty_and_limit() {
        assert!(reciprocal_rank_fusion::<String>(&[], RRF_K, 10).is_empty());
        let fused = reciprocal_rank_fusion(&[vec!["a", "b", "c"]], RRF_K, 2);
        assert_eq!(fused, vec!["a", "b"]);
    }

    #[test]
    fn nit_escape_ilike_matches_python() {
        assert_eq!(escape_ilike_pattern("100%"), "100\\%");
        assert_eq!(escape_ilike_pattern("file_name"), "file\\_name");
        assert_eq!(escape_ilike_pattern("path\\to\\file"), "path\\\\to\\\\file");
        assert!(has_fts_special_chars("100%"));
        assert!(has_fts_special_chars("file_name"));
        assert!(!has_fts_special_chars("Priya oat milk"));
        assert_eq!(sanitize_fts5_match("oat milk").as_deref(), Some("\"oat\" AND \"milk\""));
        assert_eq!(sanitize_fts5_match("oat").as_deref(), Some("\"oat\""));
        assert_eq!(sanitize_fts5_match("%%%"), None);
    }

    #[test]
    fn hybrid_cosine_ranks_and_distance_filters() {
        let ids = vec!["near".into(), "far".into(), "lex-only".into()];
        let contents = [
            "unrelated zebra".to_string(),
            "also unrelated yak".to_string(),
            "contract clause about oat milk".to_string(),
        ];
        let embeddings = [
            Some(vec![1.0f32, 0.0, 0.0]),
            Some(vec![0.0f32, 1.0, 0.0]),
            None,
        ];
        let q = [1.0f32, 0.0, 0.0];
        let ranked = rank_documents_hybrid("contract", &ids, &contents, &embeddings, Some(&q), None, 10);
        assert_eq!(ranked[0], "near", "cosine-near should rank first: {ranked:?}");
        assert!(!ranked.iter().any(|id| id == "lex-only"), "cosine-only must not mix lexical: {ranked:?}");

        let tight = rank_documents_hybrid(
            "contract",
            &ids,
            &contents,
            &embeddings,
            Some(&q),
            Some(0.1),
            10,
        );
        assert_eq!(tight.iter().filter(|id| *id == "near").count(), 1);
        assert!(!tight.iter().any(|id| id == "far"), "far vector must fail distance 0.1: {tight:?}");
    }

    #[test]
    fn hybrid_lexical_fallback_distance_zero_keeps_substring() {
        let ids = vec!["hit".into(), "miss".into()];
        let contents = ["alice mentioned a contract".to_string(), "bob likes espresso".to_string()];
        let embeddings: [Option<Vec<f32>>; 2] = [None, None];
        let ranked = rank_documents_hybrid("contract", &ids, &contents, &embeddings, None, Some(0.0), 10);
        assert_eq!(ranked, vec!["hit".to_string()]);
    }
}
