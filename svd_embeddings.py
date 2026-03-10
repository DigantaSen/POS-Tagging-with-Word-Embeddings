"""
svd_embeddings.py - Section 1.1: SVD Word Embeddings
Introduction to NLP – Assignment 2

Hyperparameters:
    - min_count      : 5   (minimum word frequency to include in vocabulary)
    - window_size    : 5   (context window radius for co-occurrence)
    - weighting      : 1/distance (closer words contribute more)
    - embedding_dim  : 100 (number of SVD components / embedding dimensions)

Justification:
    - min_count=5 removes rare/noisy words while retaining a rich vocabulary.
    - window_size=5 is a standard choice that balances local syntax and
      broader semantic context captured in the co-occurrence counts.
    - Distance-based weighting (1/d) gives higher weight to words that appear
      directly adjacent, encoding fine-grained positional information while
      still incorporating farther context.
    - embedding_dim=100 is a widely used default that provides expressive
      representations without excessive computational cost.
"""

import os
import numpy as np
import torch
import nltk
from collections import Counter
from scipy.sparse import lil_matrix
from sklearn.utils.extmath import randomized_svd

# ── Download corpus ──────────────────────────────────────────────────────────
nltk.download("brown", quiet=True)
from nltk.corpus import brown  # noqa: E402

# ── Hyperparameters ──────────────────────────────────────────────────────────
MIN_COUNT     = 5
WINDOW_SIZE   = 5
EMBEDDING_DIM = 100
RANDOM_STATE  = 42


# ── Vocabulary ───────────────────────────────────────────────────────────────
def build_vocab(sentences, min_count=MIN_COUNT):
    """Build word-to-index mappings from a list of tokenised sentences."""
    counter = Counter()
    for sent in sentences:
        counter.update(w.lower() for w in sent)
    # Reserve index 0 for <PAD>, 1 for <UNK>
    special = ["<PAD>", "<UNK>"]
    regular = [w for w, c in counter.most_common() if c >= min_count]
    vocab    = special + regular
    word2idx = {w: i for i, w in enumerate(vocab)}
    idx2word = {i: w for i, w in enumerate(vocab)}
    return vocab, word2idx, idx2word


# ── Co-occurrence matrix ──────────────────────────────────────────────────────
def build_cooccurrence_matrix(sentences, word2idx, window_size=WINDOW_SIZE):
    """
    Construct a sparse co-occurrence matrix.
    Entries are weighted by 1/distance so that immediate neighbours
    receive higher weight than distant ones.
    """
    unk_idx   = word2idx["<UNK>"]
    vocab_size = len(word2idx)
    matrix    = lil_matrix((vocab_size, vocab_size), dtype=np.float32)

    for sent in sentences:
        indices = [word2idx.get(w.lower(), unk_idx) for w in sent]
        for i, target in enumerate(indices):
            if target == unk_idx:
                continue
            start = max(0, i - window_size)
            end   = min(len(indices), i + window_size + 1)
            for j in range(start, end):
                if j == i:
                    continue
                ctx = indices[j]
                dist = abs(i - j)
                matrix[target, ctx] += 1.0 / dist

    return matrix.tocsr()


# ── SVD ───────────────────────────────────────────────────────────────────────
def train_svd(cooc_matrix, embedding_dim=EMBEDDING_DIM, random_state=RANDOM_STATE):
    """
    Apply Randomised Truncated SVD to the  co-occurrence matrix.
    We weight the singular vectors by sqrt(Σ) so the resulting embeddings
    capture both directional and magnitude information.
    """
    U, Sigma, _VT = randomized_svd(
        cooc_matrix, n_components=embedding_dim, random_state=random_state
    )
    embeddings = U * np.sqrt(Sigma)   # shape: (vocab_size, embedding_dim)
    return embeddings.astype(np.float32)


# ── Analogy test ──────────────────────────────────────────────────────────────
def analogy_test(word2idx, idx2word, embeddings, a, b, c, top_n=5):
    """
    Answer 'a : b :: c : ?' via
        argmax  cos(x,  vec(b) − vec(a) + vec(c))
    Returns the top_n predicted words (excluding the query words themselves).
    """
    missing = [w for w in (a, b, c) if w not in word2idx]
    if missing:
        print(f"  [SKIP] Not in vocabulary: {missing}")
        return []

    target = (
        embeddings[word2idx[b]]
        - embeddings[word2idx[a]]
        + embeddings[word2idx[c]]
    )
    norms  = np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-8
    normed = embeddings / norms
    target_normed = target / (np.linalg.norm(target) + 1e-8)
    sims   = normed @ target_normed

    exclude = {word2idx[a], word2idx[b], word2idx[c]}
    results = []
    for idx in np.argsort(-sims):
        if int(idx) not in exclude:
            results.append(idx2word[int(idx)])
        if len(results) >= top_n:
            break
    return results


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("Section 1.1 – SVD Word Embeddings")
    print("=" * 60)

    print("\n[1/4] Loading Brown corpus …")
    sentences = list(brown.sents())
    print(f"  {len(sentences):,} sentences loaded.")

    print("\n[2/4] Building vocabulary …")
    vocab, word2idx, idx2word = build_vocab(sentences)
    print(f"  Vocabulary size: {len(vocab):,}")

    print(f"\n[3/4] Building co-occurrence matrix (window={WINDOW_SIZE}) …")
    cooc = build_cooccurrence_matrix(sentences, word2idx, window_size=WINDOW_SIZE)
    print(f"  Matrix shape: {cooc.shape}, non-zeros: {cooc.nnz:,}")

    print(f"\n[4/4] Applying SVD (dim={EMBEDDING_DIM}) …")
    embeddings = train_svd(cooc, embedding_dim=EMBEDDING_DIM)
    print(f"  Embeddings shape: {embeddings.shape}")

    # ── Save ──────────────────────────────────────────────────────────────────
    os.makedirs("embeddings", exist_ok=True)
    save_path = os.path.join("embeddings", "svd.pt")
    torch.save(
        {
            "embeddings": torch.tensor(embeddings),   # (V, D)
            "word2idx":   word2idx,
            "idx2word":   idx2word,
        },
        save_path,
    )
    print(f"\n  Embeddings saved → {save_path}")

    # ── Analogy tests ─────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("Section 2.1 – Analogy Test (SVD)")
    print("=" * 60)
    analogies = [
        ("paris",  "france",   "delhi"),
        ("king",   "man",      "queen"),
        ("swim",   "swimming", "run"),
    ]
    labels = [
        "Paris : France :: Delhi : ?  (Syntactic/Capital)",
        "King  : Man   :: Queen : ?  (Semantic/Gender)",
        "Swim  : Swimming :: Run : ?  (Syntactic/Tense)",
    ]
    for (a, b, c), label in zip(analogies, labels):
        results = analogy_test(word2idx, idx2word, embeddings, a, b, c, top_n=5)
        print(f"\n  {label}")
        print(f"    Top-5 predictions: {results}")
