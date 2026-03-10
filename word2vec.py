"""
word2vec.py - Section 1.2: Neural Word Embedding (CBOW + Negative Sampling)
Introduction to NLP – Assignment 2

Model: Continuous Bag-of-Words (CBOW)
    Given the surrounding context words, predict the target word.

Hyperparameters:
    - embedding_dim       : 100   — same dimensionality as SVD for fair comparison
    - window_size         : 5     — context radius (10 context words per sample)
    - negative_samples    : 5     — negatives drawn per positive
    - learning_rate       : 1e-3  — Adam optimiser
    - batch_size          : 512
    - epochs              : 20    — more training for better convergence
    - min_count           : 5     — removes rare words
    - subsample_threshold : 1e-3  — standard value from Mikolov et al. (2013)
    - noise_power         : 0.75  — unigram^0.75 noise distribution

Negative sampling is implemented directly in the training loop using a
pre-computed noise distribution (unigram^0.75) so that common words are
sampled as negatives more often but with reduced dominance.
"""

import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import nltk
from collections import Counter

# ── Download corpus ──────────────────────────────────────────────────────────
nltk.download("brown", quiet=True)
from nltk.corpus import brown  # noqa: E402

# ── Hyperparameters ──────────────────────────────────────────────────────────
EMBEDDING_DIM       = 100
WINDOW_SIZE         = 5
NEGATIVE_SAMPLES    = 5
LEARNING_RATE       = 1e-3
BATCH_SIZE          = 512
EPOCHS              = 20
MIN_COUNT           = 5
SUBSAMPLE_THRESHOLD = 1e-3
NOISE_POWER         = 0.75
RANDOM_SEED         = 42

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)


# ── Vocabulary ───────────────────────────────────────────────────────────────
def build_vocab(sentences, min_count=MIN_COUNT):
    counter = Counter()
    for sent in sentences:
        counter.update(w.lower() for w in sent)
    special = ["<PAD>", "<UNK>"]
    regular = [w for w, c in counter.most_common() if c >= min_count]
    vocab    = special + regular
    word2idx = {w: i for i, w in enumerate(vocab)}
    idx2word = {i: w for i, w in enumerate(vocab)}
    word_freq = {w: c for w, c in counter.items() if c >= min_count}
    return vocab, word2idx, idx2word, word_freq


# ── Subsampling ───────────────────────────────────────────────────────────────
def subsample_sentences(sentences, word_freq, threshold=SUBSAMPLE_THRESHOLD):
    """
    Discard occurrences of frequent words with probability
        p_discard = 1 − sqrt(t / f)
    following Mikolov et al. (2013).
    """
    total = sum(word_freq.values())
    keep_prob = {}
    for w, f in word_freq.items():
        ratio = f / total
        keep_prob[w] = min(1.0, (np.sqrt(ratio / threshold) + 1) * (threshold / ratio))

    result = []
    for sent in sentences:
        new = [w.lower() for w in sent
               if w.lower() in keep_prob and random.random() < keep_prob[w.lower()]]
        if len(new) >= 2:
            result.append(new)
    return result


def get_noise_distribution(vocab, word_freq, power=NOISE_POWER):
    """Unigram^power noise distribution over the full vocabulary."""
    weights = np.array([word_freq.get(w, 0) ** power for w in vocab], dtype=np.float64)
    weights /= weights.sum()
    return weights


# ── Dataset ───────────────────────────────────────────────────────────────────
class CBOWDataset(Dataset):
    """
    Generates (context_indices, target_index) pairs.
    Context is padded to exactly 2*window_size elements so that the
    DataLoader can batch samples with a fixed tensor shape.
    """

    def __init__(self, sentences, word2idx, window_size=WINDOW_SIZE):
        unk   = word2idx["<UNK>"]
        pad   = word2idx["<PAD>"]
        ctx_len = 2 * window_size
        self.data = []

        for sent in sentences:
            ids = [word2idx.get(w, unk) for w in sent]
            for i, target in enumerate(ids):
                ctx = []
                for j in range(i - window_size, i + window_size + 1):
                    if j == i:
                        continue
                    ctx.append(ids[j] if 0 <= j < len(ids) else pad)
                # Ensure exactly ctx_len elements
                ctx = (ctx + [pad] * ctx_len)[:ctx_len]
                self.data.append((ctx, target))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        ctx, target = self.data[idx]
        return torch.tensor(ctx, dtype=torch.long), torch.tensor(target, dtype=torch.long)


# ── Model ─────────────────────────────────────────────────────────────────────
class CBOWModel(nn.Module):
    def __init__(self, vocab_size, embedding_dim):
        super().__init__()
        self.in_emb  = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.out_emb = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        nn.init.uniform_(self.in_emb.weight,  -0.5 / embedding_dim, 0.5 / embedding_dim)
        nn.init.zeros_(self.out_emb.weight)

    def forward(self, context, target, neg_samples):
        """
        context    : (B, 2W)
        target     : (B,)
        neg_samples: (B, K)

        Returns scalar loss (negative sampling objective).
        """
        ctx_vec  = self.in_emb(context).mean(dim=1)          # (B, D)
        pos_emb  = self.out_emb(target)                       # (B, D)
        pos_score = (ctx_vec * pos_emb).sum(dim=1)            # (B,)
        pos_loss  = nn.functional.logsigmoid(pos_score)       # (B,)

        neg_emb   = self.out_emb(neg_samples)                 # (B, K, D)
        neg_score = torch.bmm(neg_emb, ctx_vec.unsqueeze(2)).squeeze(2)  # (B, K)
        neg_loss  = nn.functional.logsigmoid(-neg_score).sum(dim=1)      # (B,)

        return -(pos_loss + neg_loss).mean()


# ── Analogy test ──────────────────────────────────────────────────────────────
def analogy_test(word2idx, idx2word, embeddings, a, b, c, top_n=5):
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
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 60)
    print("Section 1.2 – CBOW Word2Vec with Negative Sampling")
    print(f"Device: {device}")
    print("=" * 60)

    print("\n[1/5] Loading Brown corpus …")
    sentences = list(brown.sents())
    print(f"  {len(sentences):,} sentences.")

    print("\n[2/5] Building vocabulary …")
    vocab, word2idx, idx2word, word_freq = build_vocab(sentences)
    print(f"  Vocabulary size: {len(vocab):,}")

    print("\n[3/5] Subsampling frequent words …")
    sub_sents = subsample_sentences(sentences, word_freq)
    print(f"  Sentences after subsampling: {len(sub_sents):,}")

    print("\n[4/5] Building CBOW dataset …")
    dataset = CBOWDataset(sub_sents, word2idx, window_size=WINDOW_SIZE)
    loader  = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    noise_dist = get_noise_distribution(vocab, word_freq)
    print(f"  Training pairs: {len(dataset):,}")

    print("\n[5/5] Training CBOW …")
    model     = CBOWModel(len(vocab), EMBEDDING_DIM).to(device)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    for epoch in range(EPOCHS):
        total_loss = 0.0
        for batch_idx, (context, target) in enumerate(loader):
            context = context.to(device)
            target  = target.to(device)

            neg = torch.tensor(
                np.random.choice(len(vocab), size=(len(target), NEGATIVE_SAMPLES), p=noise_dist),
                dtype=torch.long,
            ).to(device)

            optimizer.zero_grad()
            loss = model(context, target, neg)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            total_loss += loss.item()

            if batch_idx % 1000 == 0:
                print(
                    f"  Epoch {epoch+1}/{EPOCHS}  Batch {batch_idx:5d}/{len(loader):5d} "
                    f"Loss: {loss.item():.4f}"
                )

        print(f"  → Epoch {epoch+1} average loss: {total_loss / len(loader):.4f}")

    # ── Save ──────────────────────────────────────────────────────────────────
    os.makedirs("embeddings", exist_ok=True)
    save_path = os.path.join("embeddings", "cbow.pt")
    torch.save(
        {
            "embeddings": model.in_emb.weight.detach().cpu(),
            "word2idx":   word2idx,
            "idx2word":   idx2word,
        },
        save_path,
    )
    print(f"\n  Embeddings saved → {save_path}")

    # ── Analogy tests ─────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("Section 2.1 – Analogy Test (CBOW Word2Vec)")
    print("=" * 60)
    emb_np    = model.in_emb.weight.detach().cpu().numpy()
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
        results = analogy_test(word2idx, idx2word, emb_np, a, b, c, top_n=5)
        print(f"\n  {label}")
        print(f"    Top-5 predictions: {results}")
