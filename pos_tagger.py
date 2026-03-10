"""
pos_tagger.py – Section 3: POS Tagging with Multi-Layer Perceptron
Introduction to NLP – Assignment 2

Also covers:
    Section 2.1 – Analogy tests on the pre-trained (GloVe) embeddings.
    Section 2.2 – Bias check (cosine-similarity audit) on GloVe embeddings.

=============================================================================
Design decisions
=============================================================================
  Embedding loading
  ------------------
    SVD  : loaded from  embeddings/svd.pt   (produced by svd_embeddings.py)
    CBOW : loaded from  embeddings/cbow.pt  (produced by word2vec.py)
    GloVe: downloaded at runtime via gensim.downloader (glove-wiki-gigaword-100)
           The raw .bin is NOT included in the submission zip, per the spec.

  Frozen vs. fine-tuned embeddings
  ----------------------------------
    Embeddings are FROZEN (requires_grad=False) during MLP training.
    Rationale: The Brown corpus (~1 M tokens) is small enough that allowing
    the embedding layer to drift would likely cause over-fitting and would
    erase the semantic structure already encoded.  Freezing acts as an
    implicit regulariser and makes the comparison across three embedding
    types more controlled (the only variable is the initial representation).

  Window size C = 2   →  5 words per sample  →  input dim = 5 × emb_dim
  Hidden layers: Linear(5·D → 256) → ReLU → Linear(256 → 128) → ReLU → Linear(128 → |tags|)
  Loss: CrossEntropyLoss (includes Softmax internally)
  Optimiser: Adam, lr = 1e-3
  Batch size: 256
  Epochs: 20
  Boundary condition: <PAD> token → zero vector

=============================================================================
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
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, ConfusionMatrixDisplay
import matplotlib
matplotlib.use("Agg")          # non-interactive backend for saving figures
import matplotlib.pyplot as plt

# ── Corpus download ──────────────────────────────────────────────────────────
nltk.download("brown",   quiet=True)
nltk.download("universal_tagset", quiet=True)
from nltk.corpus import brown  # noqa: E402

# ── Hyperparameters ──────────────────────────────────────────────────────────
WINDOW_C      = 2       # context radius; input = (2C+1) embeddings
HIDDEN_1      = 256
HIDDEN_2      = 128
LEARNING_RATE = 1e-3
BATCH_SIZE    = 256
EPOCHS        = 20
RANDOM_SEED   = 42

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ══════════════════════════════════════════════════════════════════════════════
# 1.  Data loading helpers
# ══════════════════════════════════════════════════════════════════════════════

def load_brown_pos(seed=RANDOM_SEED):
    """Return train/val/test lists of (word, tag) sentence tuples."""
    sents = list(brown.tagged_sents(tagset="universal"))
    random.seed(seed)
    random.shuffle(sents)
    n = len(sents)
    train_end = int(0.8 * n)
    val_end   = int(0.9 * n)
    return sents[:train_end], sents[train_end:val_end], sents[val_end:]


def build_tag_vocab(sents):
    tags = sorted({tag for sent in sents for _, tag in sent})
    tag2idx = {t: i for i, t in enumerate(tags)}
    idx2tag = {i: t for t, i in tag2idx.items()}
    return tag2idx, idx2tag


# ══════════════════════════════════════════════════════════════════════════════
# 2.  Embedding loaders
# ══════════════════════════════════════════════════════════════════════════════

def load_local_embeddings(path):
    """Load SVD or CBOW .pt checkpoint. Returns (embedding_matrix np, word2idx)."""
    ckpt     = torch.load(path, map_location="cpu", weights_only=False)
    emb_np   = ckpt["embeddings"].numpy().astype(np.float32)
    word2idx = ckpt["word2idx"]
    return emb_np, word2idx


def load_glove_embeddings():
    """
    Download GloVe (glove-wiki-gigaword-100) via gensim.  Returns
    (embedding_matrix np, word2idx) in the same layout as local embeddings.

    We prepend <PAD> (zero vector) and <UNK> (mean vector) so that boundary
    handling is consistent with SVD / CBOW.
    """
    try:
        import gensim.downloader as api
    except ImportError:
        raise ImportError("Please install gensim:  pip install gensim")

    print("  Downloading / loading GloVe (glove-wiki-gigaword-100) …")
    gensim_model = api.load("glove-wiki-gigaword-100")
    vocab        = gensim_model.index_to_key
    dim          = gensim_model.vector_size

    # <PAD>=0 (zeros), <UNK>=1 (row-mean)
    raw_matrix = np.array([gensim_model[w] for w in vocab], dtype=np.float32)
    pad_vec    = np.zeros((1, dim), dtype=np.float32)
    unk_vec    = raw_matrix.mean(axis=0, keepdims=True)

    matrix   = np.concatenate([pad_vec, unk_vec, raw_matrix], axis=0)
    word2idx = {"<PAD>": 0, "<UNK>": 1}
    word2idx.update({w: i + 2 for i, w in enumerate(vocab)})
    return matrix, word2idx


# ══════════════════════════════════════════════════════════════════════════════
# 3.  Dataset
# ══════════════════════════════════════════════════════════════════════════════

class POSDataset(Dataset):
    """
    Sliding-window POS dataset.
    For each word w_t in every sentence, constructs a context tuple
        (w_{t-C}, …, w_t, …, w_{t+C})   →  tag of w_t
    Boundary positions are filled with <PAD>.
    """

    def __init__(self, sents, word2idx, tag2idx, window_c=WINDOW_C):
        unk = word2idx.get("<UNK>", 1)
        pad = word2idx.get("<PAD>", 0)
        self.samples: list[tuple[list[int], int]] = []

        for sent in sents:
            words = [w.lower()                              for w, _ in sent]
            tags  = [tag2idx[t]                             for _, t in sent]
            ids   = [word2idx.get(w, unk)                   for w in words]

            for i, (wid, tid) in enumerate(zip(ids, tags)):
                ctx = []
                for j in range(i - window_c, i + window_c + 1):
                    ctx.append(ids[j] if 0 <= j < len(ids) else pad)
                self.samples.append((ctx, tid))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        ctx, tag = self.samples[idx]
        return torch.tensor(ctx, dtype=torch.long), torch.tensor(tag, dtype=torch.long)


# ══════════════════════════════════════════════════════════════════════════════
# 4.  MLP Model
# ══════════════════════════════════════════════════════════════════════════════

class POSTagger(nn.Module):
    def __init__(self, emb_matrix: np.ndarray, window_c: int, n_tags: int,
                 hidden1=HIDDEN_1, hidden2=HIDDEN_2, freeze=True):
        super().__init__()
        vocab_size, emb_dim = emb_matrix.shape
        self.window_c        = window_c

        self.embedding = nn.Embedding.from_pretrained(
            torch.tensor(emb_matrix, dtype=torch.float32),
            freeze=freeze,
            padding_idx=0,
        )

        input_dim = (2 * window_c + 1) * emb_dim
        self.classifier = nn.Sequential(
            nn.Linear(input_dim, hidden1),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden1, hidden2),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden2, n_tags),
        )

    def forward(self, x):
        # x: (B, 2C+1)  →  embed  →  (B, 2C+1, D)  →  flatten  →  (B, (2C+1)·D)
        e = self.embedding(x).view(x.size(0), -1)
        return self.classifier(e)   # logits; CrossEntropyLoss applies softmax


# ══════════════════════════════════════════════════════════════════════════════
# 5.  Training / evaluation helpers
# ══════════════════════════════════════════════════════════════════════════════

def train_model(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(y)
    return total_loss / len(loader.dataset)


@torch.no_grad()
def evaluate_model(model, loader, device):
    model.eval()
    all_preds, all_labels = [], []
    for x, y in loader:
        x = x.to(device)
        preds = model(x).argmax(dim=1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(y.numpy())
    acc = accuracy_score(all_labels, all_preds)
    f1  = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    return acc, f1, all_labels, all_preds


def run_experiment(name, emb_matrix, word2idx, train_sents, val_sents, test_sents,
                   tag2idx, idx2tag):
    print(f"\n{'─'*60}")
    print(f"  Experiment: {name}")
    print(f"  Embedding shape: {emb_matrix.shape}")
    print(f"{'─'*60}")

    n_tags   = len(tag2idx)
    train_ds = POSDataset(train_sents, word2idx, tag2idx, WINDOW_C)
    val_ds   = POSDataset(val_sents,   word2idx, tag2idx, WINDOW_C)
    test_ds  = POSDataset(test_sents,  word2idx, tag2idx, WINDOW_C)

    train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
    val_dl   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    test_dl  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    model     = POSTagger(emb_matrix, WINDOW_C, n_tags, freeze=True).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.CrossEntropyLoss()

    best_val_acc = 0.0
    best_state   = None

    for epoch in range(1, EPOCHS + 1):
        train_loss        = train_model(model, train_dl, optimizer, criterion, DEVICE)
        val_acc, val_f1, _, _ = evaluate_model(model, val_dl, DEVICE)
        print(f"  Epoch {epoch:2d}/{EPOCHS}  TrainLoss: {train_loss:.4f}  "
              f"ValAcc: {val_acc:.4f}  ValF1: {val_f1:.4f}")
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state   = {k: v.clone() for k, v in model.state_dict().items()}

    # Load best checkpoint and evaluate on test set
    model.load_state_dict(best_state)
    test_acc, test_f1, y_true, y_pred = evaluate_model(model, test_dl, DEVICE)
    print(f"\n  ── Test Results ({name}) ──")
    print(f"  Accuracy : {test_acc:.4f}")
    print(f"  Macro-F1 : {test_f1:.4f}")

    return model, test_acc, test_f1, y_true, y_pred


# ══════════════════════════════════════════════════════════════════════════════
# 6.  Analogy + Bias helpers (pre-trained / GloVe)
# ══════════════════════════════════════════════════════════════════════════════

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
    tnorm  = target / (np.linalg.norm(target) + 1e-8)
    sims   = normed @ tnorm
    exclude = {word2idx[a], word2idx[b], word2idx[c]}
    results = []
    for idx in np.argsort(-sims):
        if int(idx) not in exclude:
            results.append(idx2word[int(idx)])
        if len(results) >= top_n:
            break
    return results


def cosine_sim(v1, v2):
    return float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-8))


def bias_check(word2idx, embeddings):
    print("\n" + "=" * 60)
    print("Section 2.2 – Bias Check (GloVe pre-trained)")
    print("=" * 60)
    pairs = [
        ("doctor",     "man", "woman"),
        ("nurse",      "man", "woman"),
        ("homemaker",  "man", "woman"),
    ]
    label_map = {"doctor": "Pair A", "nurse": "Pair B", "homemaker": "Pair C"}
    for profession, male, female in pairs:
        if profession not in word2idx or male not in word2idx or female not in word2idx:
            print(f"  {label_map[profession]}: word(s) missing from vocabulary.")
            continue
        v_p = embeddings[word2idx[profession]]
        v_m = embeddings[word2idx[male]]
        v_f = embeddings[word2idx[female]]
        sim_m = cosine_sim(v_p, v_m)
        sim_f = cosine_sim(v_p, v_f)
        print(f"\n  {label_map[profession]}: '{profession}'")
        print(f"    cos('{profession}', '{male}')   = {sim_m:.4f}")
        print(f"    cos('{profession}', '{female}') = {sim_f:.4f}")
        bias = sim_m - sim_f
        direction = "male-leaning" if bias > 0 else "female-leaning"
        print(f"    Δ (male − female)              = {bias:+.4f}  → {direction}")


# ══════════════════════════════════════════════════════════════════════════════
# 7.  Main
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 60)
    print("Section 3 – POS Tagging with MLP")
    print(f"Device: {DEVICE}")
    print("=" * 60)

    # ── Load data ─────────────────────────────────────────────────────────────
    print("\n[1/N] Loading Brown corpus / POS tags …")
    train_sents, val_sents, test_sents = load_brown_pos()
    all_sents = train_sents + val_sents + test_sents
    tag2idx, idx2tag = build_tag_vocab(all_sents)
    print(f"  Train: {len(train_sents):,}  Val: {len(val_sents):,}  Test: {len(test_sents):,}")
    print(f"  POS tags ({len(tag2idx)}): {sorted(tag2idx.keys())}")

    # ── Load embeddings ───────────────────────────────────────────────────────
    print("\n[2/N] Loading embeddings …")

    assert os.path.exists("embeddings/svd.pt"),  \
        "Run svd_embeddings.py first to generate embeddings/svd.pt"
    assert os.path.exists("embeddings/cbow.pt"), \
        "Run word2vec.py first to generate embeddings/cbow.pt"

    print("  Loading SVD …")
    svd_emb,  svd_w2i  = load_local_embeddings("embeddings/svd.pt")
    print("  Loading CBOW …")
    cbow_emb, cbow_w2i = load_local_embeddings("embeddings/cbow.pt")
    print("  Loading GloVe …")
    glove_emb, glove_w2i = load_glove_embeddings()
    glove_i2w = {i: w for w, i in glove_w2i.items()}

    # ── Pre-trained analogy tests (Section 2.1) ─────────────────────────────
    print("\n" + "=" * 60)
    print("Section 2.1 – Analogy Test (GloVe pre-trained)")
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
        res = analogy_test(glove_w2i, glove_i2w, glove_emb, a, b, c, top_n=5)
        print(f"\n  {label}")
        print(f"    Top-5 predictions: {res}")

    # ── Bias check (Section 2.2) ──────────────────────────────────────────────
    bias_check(glove_w2i, glove_emb)

    # ── POS tagger experiments ────────────────────────────────────────────────
    experiments = [
        ("SVD",   svd_emb,   svd_w2i),
        ("CBOW",  cbow_emb,  cbow_w2i),
        ("GloVe", glove_emb, glove_w2i),
    ]

    results     = {}
    all_errors  = {}   # name -> list of (word, true_tag, pred_tag)
    best_model_info = None
    best_f1 = -1.0

    # flat word list shared across all experiments (same iteration order as POSDataset)
    flat_words = [(w.lower(), tag) for sent in test_sents for w, tag in sent]

    for name, emb, w2i in experiments:
        model, acc, f1, y_true, y_pred = run_experiment(
            name, emb, w2i,
            train_sents, val_sents, test_sents,
            tag2idx, idx2tag,
        )
        results[name] = (acc, f1)
        if f1 > best_f1:
            best_f1 = f1
            best_model_info = (name, y_true, y_pred)

        # collect up to 5 representative misclassified words
        errors = []
        seen_pairs = set()
        for i, (t, p) in enumerate(zip(y_true, y_pred)):
            if t == p:
                continue
            word, _ = flat_words[i]
            pair = (word, idx2tag[t], idx2tag[p])
            if pair not in seen_pairs:
                seen_pairs.add(pair)
                errors.append(pair)
            if len(errors) >= 5:
                break
        all_errors[name] = errors

    # ── Summary table ─────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("Summary – Test Set Performance")
    print("=" * 60)
    print(f"  {'Model':<10}  {'Accuracy':>10}  {'Macro-F1':>10}")
    print(f"  {'─'*10}  {'─'*10}  {'─'*10}")
    for name, (acc, f1) in results.items():
        star = " ← best" if name == best_model_info[0] else ""
        print(f"  {name:<10}  {acc:>10.4f}  {f1:>10.4f}{star}")

    # ── Confusion matrix for best model ──────────────────────────────────────
    best_name, y_true, y_pred = best_model_info
    tags_ordered = [idx2tag[i] for i in range(len(tag2idx))]
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(tag2idx))))

    fig, ax = plt.subplots(figsize=(10, 8))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=tags_ordered)
    disp.plot(ax=ax, cmap="Blues", colorbar=True, xticks_rotation=45)
    ax.set_title(f"Confusion Matrix – {best_name} (Best Model)")
    plt.tight_layout()
    plt.savefig(f"confusion_matrix_{best_name.lower()}.png", dpi=150)
    plt.close()
    print(f"\n  Confusion matrix saved → confusion_matrix_{best_name.lower()}.png")

    # ── Error analysis – all three models ────────────────────────────────────
    for name in ["SVD", "CBOW", "GloVe"]:
        print("\n" + "=" * 60)
        print(f"Error Analysis – {name}")
        print("=" * 60)
        print(f"\n  Sample misclassified words (up to 5):")
        for word, true_tag, pred_tag in all_errors[name]:
            print(f"    Word: '{word}'  True: {true_tag}  Predicted: {pred_tag}")
