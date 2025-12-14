//! Vector similarity functions for semantic search.
//!
//! Provides cosine similarity and top-k selection utilities
//! for embedding-based retrieval.

/// An item with its similarity score.
#[derive(Debug, Clone)]
pub struct ScoredItem<T> {
    /// The item.
    pub item: T,
    /// Similarity score (0.0-1.0 for normalized vectors).
    pub score: f32,
}

impl<T> ScoredItem<T> {
    /// Create a new scored item.
    pub fn new(item: T, score: f32) -> Self {
        Self { item, score }
    }
}

/// Calculate cosine similarity between two vectors.
///
/// Returns a value between -1.0 and 1.0, where:
/// - 1.0 means identical direction
/// - 0.0 means orthogonal (unrelated)
/// - -1.0 means opposite direction
///
/// For normalized embeddings (like those from OpenAI), this is equivalent
/// to the dot product and values are typically 0.0-1.0.
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }

    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let norm_a: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let norm_b: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();

    if norm_a == 0.0 || norm_b == 0.0 {
        return 0.0;
    }

    dot / (norm_a * norm_b)
}

/// Calculate dot product (for pre-normalized vectors).
///
/// OpenAI embeddings are normalized, so dot product equals cosine similarity
/// and is faster to compute.
pub fn dot_product(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() {
        return 0.0;
    }
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Find top-k most similar items from a collection.
///
/// Returns items sorted by similarity score in descending order.
pub fn top_k_similar<T: Clone>(
    query_embedding: &[f32],
    items: &[(T, Vec<f32>)],
    k: usize,
) -> Vec<ScoredItem<T>> {
    let mut scored: Vec<_> = items
        .iter()
        .map(|(item, embedding)| {
            let score = cosine_similarity(query_embedding, embedding);
            ScoredItem::new(item.clone(), score)
        })
        .collect();

    // Sort by score descending
    scored.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));

    // Take top k
    scored.truncate(k);
    scored
}

/// Calculate Euclidean distance between two vectors.
///
/// Lower values mean more similar vectors.
pub fn euclidean_distance(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() {
        return f32::MAX;
    }
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).powi(2))
        .sum::<f32>()
        .sqrt()
}

/// Normalize a vector to unit length.
pub fn normalize(v: &[f32]) -> Vec<f32> {
    let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm == 0.0 {
        return v.to_vec();
    }
    v.iter().map(|x| x / norm).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cosine_similarity_identical() {
        let a = vec![1.0, 0.0, 0.0];
        let b = vec![1.0, 0.0, 0.0];
        assert!((cosine_similarity(&a, &b) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_cosine_similarity_orthogonal() {
        let a = vec![1.0, 0.0, 0.0];
        let b = vec![0.0, 1.0, 0.0];
        assert!((cosine_similarity(&a, &b)).abs() < 1e-6);
    }

    #[test]
    fn test_cosine_similarity_opposite() {
        let a = vec![1.0, 0.0, 0.0];
        let b = vec![-1.0, 0.0, 0.0];
        assert!((cosine_similarity(&a, &b) + 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_cosine_similarity_scaled() {
        let a = vec![1.0, 2.0, 3.0];
        let b = vec![2.0, 4.0, 6.0]; // Same direction, different magnitude
        assert!((cosine_similarity(&a, &b) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_top_k_similar() {
        let query = vec![1.0, 0.0, 0.0];
        let items = vec![
            ("close", vec![0.9, 0.1, 0.0]),
            ("far", vec![0.0, 1.0, 0.0]),
            ("closest", vec![1.0, 0.0, 0.0]),
        ];

        let results = top_k_similar(&query, &items, 2);
        assert_eq!(results.len(), 2);
        assert_eq!(results[0].item, "closest");
        assert_eq!(results[1].item, "close");
    }

    #[test]
    fn test_normalize() {
        let v = vec![3.0, 4.0];
        let normalized = normalize(&v);
        let length: f32 = normalized.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((length - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_euclidean_distance() {
        let a = vec![0.0, 0.0, 0.0];
        let b = vec![3.0, 4.0, 0.0];
        assert!((euclidean_distance(&a, &b) - 5.0).abs() < 1e-6);
    }

    #[test]
    fn test_empty_vectors() {
        let a: Vec<f32> = vec![];
        let b: Vec<f32> = vec![];
        assert_eq!(cosine_similarity(&a, &b), 0.0);
    }

    #[test]
    fn test_mismatched_lengths() {
        let a = vec![1.0, 2.0];
        let b = vec![1.0, 2.0, 3.0];
        assert_eq!(cosine_similarity(&a, &b), 0.0);
    }
}
