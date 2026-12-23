"""Local multilingual encoders, chunk similarities and episode-level matches."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Tuple, Union

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from src.core.vault import ROOT

MODELS: Dict[str, str] = {
    "minilm":   str(ROOT / "models" / "multilingual"),
    "bge_m3":   str(ROOT / "models" / "bge_m3") if (ROOT / "models" / "bge_m3" / "config.json").is_file() else "BAAI/bge-m3",
    "e5_large": str(ROOT / "models" / "e5_large") if (ROOT / "models" / "e5_large" / "config.json").is_file() else "intfloat/multilingual-e5-large",
}

_loaded_models: Dict[str, Any] = {}


# ---------------------------------------------------------------------------
# MODEL LOADER
# ---------------------------------------------------------------------------
def get_model(name: str = "minilm"):
    """
    Load SentenceTransformer model by key with local offline preference.
    Cached in memory across calls.
    """
    from sentence_transformers import SentenceTransformer
    if name not in _loaded_models:
        model_path = MODELS.get(name, name)
        is_local = Path(model_path).exists()
        _loaded_models[name] = SentenceTransformer(
            model_path,
            device="cpu",
            local_files_only=is_local or bool(os.environ.get("HF_HUB_OFFLINE")),
        )
    return _loaded_models[name]


# ---------------------------------------------------------------------------
# EMBEDDING GENERATION
# ---------------------------------------------------------------------------
def _format_e5(texts: List[str], is_query: bool = False) -> List[str]:
    """E5 models expect 'query: ' or 'passage: ' task prefix."""
    prefix = "query: " if is_query else "passage: "
    return [prefix + t for t in texts]


def generate_embeddings(
    texts: List[str],
    model_name: str = "minilm",
    batch_size: int = 32,
    is_query: bool = False,
) -> np.ndarray:
    """
    Generate normalized embeddings for a list of strings.
    Returns float32 ndarray of shape (len(texts), embedding_dim).
    """
    if not texts:
        return np.zeros((0, 384), dtype=np.float32)

    model = get_model(model_name)
    proc_texts = _format_e5(texts, is_query) if model_name == "e5_large" else texts

    return model.encode(
        proc_texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
        batch_size=batch_size,
    )


def calculate_similarity(text1: str, text2: str, model_name: str = "minilm") -> float:
    """Cosine similarity between two individual text strings."""
    emb = generate_embeddings([text1, text2], model_name=model_name)
    return float(np.dot(emb[0], emb[1]))


# ---------------------------------------------------------------------------
# CHUNK-LEVEL SIMILARITY MATRIX
# ---------------------------------------------------------------------------
def compare_chunks(embeddings_a: np.ndarray, embeddings_b: np.ndarray) -> np.ndarray:
    """Full cosine similarity matrix (len(A), len(B))."""
    if len(embeddings_a) == 0 or len(embeddings_b) == 0:
        return np.zeros((len(embeddings_a), len(embeddings_b)), dtype=np.float32)
    return cosine_similarity(embeddings_a, embeddings_b)


def best_matches(matrix: np.ndarray) -> List[Dict[str, Any]]:
    """For each row in Story A, find its best matching passage in Story B."""
    matches = []
    for i in range(matrix.shape[0]):
        j = int(np.argmax(matrix[i]))
        matches.append({
            "chunk_a": i,
            "chunk_b": j,
            "similarity": float(matrix[i, j]),
        })
    return matches


def mean_similarity(embeddings_a: np.ndarray, embeddings_b: np.ndarray) -> float:
    """Mean of max row cosines — work ranking score (AIStorySimilarity CoNLL 2024)."""
    if len(embeddings_a) == 0 or len(embeddings_b) == 0:
        return 0.0
    matrix = compare_chunks(embeddings_a, embeddings_b)
    return float(matrix.max(axis=1).mean())


# ---------------------------------------------------------------------------
# EPISODE-LEVEL SIMILARITY MATRIX
# ---------------------------------------------------------------------------
def compute_episode_embeddings(
    passages: List[Dict[str, Any]],
    model_name: str = "minilm",
) -> Dict[str, np.ndarray]:
    """
    Group passages by episode, embed all text, and compute episode mean vectors.
    Returns dict: episode_id -> normalized 1D vector.
    """
    ep_passages: Dict[str, List[str]] = {}
    for p in passages:
        ep = str(p.get("episode", "1"))
        t = p.get("text", "").strip()
        if t:
            ep_passages.setdefault(ep, []).append(t)

    ep_vectors: Dict[str, np.ndarray] = {}
    for ep, texts in ep_passages.items():
        embs = generate_embeddings(texts, model_name=model_name)
        mean_vec = embs.mean(axis=0)
        norm = np.linalg.norm(mean_vec)
        ep_vectors[ep] = mean_vec / max(norm, 1e-12)

    return ep_vectors


def episode_similarity_matrix(
    ep_vecs_a: Union[Dict[str, np.ndarray], List[np.ndarray]],
    ep_vecs_b: Union[Dict[str, np.ndarray], List[np.ndarray]],
) -> Tuple[np.ndarray, List[str], List[str]]:
    """
    Compute pairwise cosine similarity matrix between all episodes of Story A and B.
    Returns: (matrix, ep_labels_a, ep_labels_b).
    """
    if isinstance(ep_vecs_a, dict):
        labels_a = sorted(ep_vecs_a.keys(), key=lambda x: int(x) if x.isdigit() else x)
        mat_a = np.vstack([ep_vecs_a[k] for k in labels_a]) if labels_a else np.zeros((0, 384))
    else:
        labels_a = [str(i) for i in range(len(ep_vecs_a))]
        mat_a = np.vstack(ep_vecs_a) if ep_vecs_a else np.zeros((0, 384))

    if isinstance(ep_vecs_b, dict):
        labels_b = sorted(ep_vecs_b.keys(), key=lambda x: int(x) if x.isdigit() else x)
        mat_b = np.vstack([ep_vecs_b[k] for k in labels_b]) if labels_b else np.zeros((0, 384))
    else:
        labels_b = [str(i) for i in range(len(ep_vecs_b))]
        mat_b = np.vstack(ep_vecs_b) if ep_vecs_b else np.zeros((0, 384))

    if len(mat_a) == 0 or len(mat_b) == 0:
        return np.zeros((len(mat_a), len(mat_b))), labels_a, labels_b

    # Unit normalized dot products
    sim_mat = mat_a @ mat_b.T
    return sim_mat, labels_a, labels_b


def top_episode_pairs(
    sim_mat: np.ndarray,
    labels_a: List[str],
    labels_b: List[str],
    top_k: int = 5,
) -> List[Dict[str, Any]]:
    """Extract top_k most similar episode pairs."""
    pairs = []
    for i, ep_a in enumerate(labels_a):
        for j, ep_b in enumerate(labels_b):
            pairs.append({
                "episode_a": ep_a,
                "episode_b": ep_b,
                "similarity": float(sim_mat[i, j]),
                "index_a": i,
                "index_b": j,
            })
    return sorted(pairs, key=lambda x: -x["similarity"])[:top_k]


# ---------------------------------------------------------------------------
# HIERARCHICAL EMBEDDER
# ---------------------------------------------------------------------------
class HierarchicalEmbedder:
    """
    Generates embeddings at four levels: sentence, paragraph, episode, story.
    Each level is separately queryable and independently cacheable.
    """
    def __init__(self, model, cache_dir=None):
        self.model = model
        self.cache_dir = cache_dir

    def embed_story(self, passages: list[dict], work_id: str = "") -> dict:
        """
        Returns:
          {
            "sentence": [(passage_id, vector), ...],
            "paragraph": [(para_id, vector), ...],
            "episode": [(episode_id, vector), ...],
            "story": vector,
          }
        """
        # Sentence level: each passage is treated as a sentence unit
        sentence_vecs = self._embed_passages(passages)

        # Paragraph level: group consecutive 3-5 passages
        para_groups = self._group_passages(passages, group_size=4)
        para_vecs = [(f"para_{i}", self._mean_vec([v for _, v in group if v is not None]))
                    for i, group in enumerate(para_groups)]

        # Episode level: group by episode_id
        episode_vecs = self._embed_by_episode(passages)

        # Story level: mean of episode vectors
        all_ep_vecs = [v for _, v in episode_vecs if v is not None]
        story_vec = self._mean_vec(all_ep_vecs) if all_ep_vecs else None

        return {
            "sentence": sentence_vecs,
            "paragraph": para_vecs,
            "episode": episode_vecs,
            "story": story_vec,
        }

    def _embed_passages(self, passages):
        texts = [p.get("text", "") for p in passages]
        if not texts:
            return []
        vecs = self.model.encode(texts, normalize_embeddings=True, batch_size=32)
        return [(p.get("id", str(i)), v) for i, (p, v) in enumerate(zip(passages, vecs))]

    def _embed_by_episode(self, passages):
        from collections import defaultdict
        import numpy as np
        ep_groups = defaultdict(list)
        for p in passages:
            ep_id = p.get("episode_id") or p.get("part_name") or p.get("episode", "ep1")
            ep_groups[ep_id].append(p.get("text", ""))
        results = []
        for ep_id, texts in ep_groups.items():
            ep_text = " ".join(texts)
            vec = self._encode_long(ep_text)
            results.append((ep_id, vec))
        return results

    def _encode_long(self, text: str, max_tokens: int = 512):
        """Encode long text by windowing and averaging."""
        import numpy as np
        words = text.split()
        if len(words) <= max_tokens:
            return self.model.encode(text, normalize_embeddings=True)
        # Sliding window
        step = max_tokens // 2
        windows = [" ".join(words[i:i+max_tokens])
                  for i in range(0, len(words), step)]
        vecs = self.model.encode(windows, normalize_embeddings=True, batch_size=8)
        mean = np.mean(vecs, axis=0)
        norm = np.linalg.norm(mean)
        return mean / norm if norm > 0 else mean

    def _group_passages(self, passages, group_size):
        groups = []
        for i in range(0, len(passages), group_size):
            group_passages = passages[i:i+group_size]
            groups.append([(p.get("id", str(j)), None) for j, p in enumerate(group_passages)])
        return groups

    def _mean_vec(self, vecs):
        import numpy as np
        if not vecs:
            return None
        arr = np.array(vecs)
        mean = np.mean(arr, axis=0)
        norm = np.linalg.norm(mean)
        return mean / norm if norm > 0 else mean
