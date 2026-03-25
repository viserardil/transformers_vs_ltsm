"""
===========================================================================
  inzva DLSG - Transformers Homework
===========================================================================
  Character-level language model trained on IrishMAN (216K ABC-notation tunes).
  Two model architectures are provided:

    python Transformers_Homework.py trans   -> Transformer (decoder-only GPT-style)
    python Transformers_Homework.py lstm    -> LSTM baseline

  Usage examples:
    python Transformers_Homework.py trans --epochs 10 --lr 3e-4
    python Transformers_Homework.py lstm  --epochs 20 --lr 3e-4 --save lstm.pt
    python Transformers_Homework.py trans --load trans.pt  # skip training, just benchmark
===========================================================================
"""

import os
import sys
import json
import random
import hashlib
import math
import time
import argparse
import matplotlib
matplotlib.use("Agg")          # headless-safe; swap to "TkAgg" if you want live windows
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# ---------------------------------------------------------------------------
# 1. Paths  (edit PREFERRED_SAVE_DIR if running locally)
# ---------------------------------------------------------------------------

if os.path.exists("/content/drive"):
    # Google Colab
    from google.colab import drive
    drive.mount("/content/drive")
    PREFERRED_SAVE_DIR = "/content/drive/My Drive/inzva_deep_learning_transformers_notebook"
else:
    # Local or Jupyter — store next to the script if possible, else use cwd
    try:
        _script_dir = os.path.dirname(os.path.abspath(__file__))
    except NameError:
        _script_dir = os.getcwd()
    PREFERRED_SAVE_DIR = os.path.join(_script_dir, "saved")

DATA_DIR = os.path.join(PREFERRED_SAVE_DIR, "dataset")
os.makedirs(PREFERRED_SAVE_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

TRAIN_PATH      = os.path.join(DATA_DIR, "train.json")
VAL_PATH        = os.path.join(DATA_DIR, "val.json")
TEST_PATH       = os.path.join(DATA_DIR, "test.json")
SPLIT_INFO_PATH = os.path.join(DATA_DIR, "split_info.json")

# ---------------------------------------------------------------------------
# 2. Dataset download & split
# ---------------------------------------------------------------------------

SEED        = 42
TRAIN_RATIO = 0.95
TEST_RATIO  = 0.04
VAL_RATIO   = 0.01


def splits_already_exist():
    if not all(os.path.exists(p) for p in [TRAIN_PATH, VAL_PATH, TEST_PATH, SPLIT_INFO_PATH]):
        return False
    with open(SPLIT_INFO_PATH, "r") as f:
        info = json.load(f)
    return (
        info.get("seed")        == SEED
        and info.get("train_ratio") == TRAIN_RATIO
        and info.get("test_ratio")  == TEST_RATIO
        and info.get("val_ratio")   == VAL_RATIO
    )


def download_and_split():
    from datasets import load_dataset

    print("Downloading IrishMAN from HuggingFace (may take a minute)...")
    ds = load_dataset("sander-wood/irishman")
    all_tunes = []
    for split_name in ds:
        for example in ds[split_name]:
            abc_text = example.get("abc notation", "")
            if abc_text and len(abc_text.strip()) > 0:
                all_tunes.append(abc_text.strip())

    print(f"Loaded {len(all_tunes):,} tunes total")
    random.seed(SEED)
    random.shuffle(all_tunes)

    n       = len(all_tunes)
    n_train = int(n * TRAIN_RATIO)
    n_test  = int(n * TEST_RATIO)

    train_tunes = all_tunes[:n_train]
    test_tunes  = all_tunes[n_train : n_train + n_test]
    val_tunes   = all_tunes[n_train + n_test :]

    for path, data, name in [
        (TRAIN_PATH, train_tunes, "train"),
        (TEST_PATH,  test_tunes,  "test"),
        (VAL_PATH,   val_tunes,   "val"),
    ]:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
        print(f"  {name}: {len(data):,} tunes saved")

    train_hash = hashlib.md5(json.dumps(train_tunes[:10]).encode()).hexdigest()[:8]
    split_info = {
        "seed": SEED, "train_ratio": TRAIN_RATIO,
        "test_ratio": TEST_RATIO, "val_ratio": VAL_RATIO,
        "total_tunes": n,
        "train_size": len(train_tunes), "test_size": len(test_tunes), "val_size": len(val_tunes),
        "train_checksum": train_hash,
    }
    with open(SPLIT_INFO_PATH, "w") as f:
        json.dump(split_info, f, indent=2)
    return split_info


# ---------------------------------------------------------------------------
# 3. Tokenizer
# ---------------------------------------------------------------------------

def build_tokenizer(train_path):
    with open(train_path, "r", encoding="utf-8") as f:
        train_data = json.load(f)
    all_text = "\n".join(train_data)
    chars    = sorted(set(all_text))
    SPECIAL  = ["<PAD>", "<EOS>"]
    vocab    = SPECIAL + chars
    c2i      = {ch: i for i, ch in enumerate(vocab)}
    i2c      = {i: ch for ch, i in c2i.items()}
    pad_idx  = c2i["<PAD>"]
    eos_idx  = c2i["<EOS>"]
    return vocab, c2i, i2c, pad_idx, eos_idx


def build_encode_decode(c2i, i2c, pad_idx, eos_idx):
    def encode(text):
        return [c2i.get(ch, pad_idx) for ch in text] + [eos_idx]

    def decode(token_ids):
        return "".join(i2c.get(idx, "") for idx in token_ids if idx not in (pad_idx, eos_idx))

    return encode, decode


# ---------------------------------------------------------------------------
# 4. Dataset & DataLoaders
# ---------------------------------------------------------------------------

SEQ_LEN    = 256
BATCH_SIZE = 64


class ABCDataset(Dataset):
    def __init__(self, tunes, encode_fn, seq_len=SEQ_LEN):
        self.seq_len = seq_len
        self.chunks  = []
        for tune in tunes:
            token_ids = encode_fn(tune)
            for i in range(0, len(token_ids) - seq_len, seq_len // 2):
                chunk = token_ids[i : i + seq_len + 1]
                if len(chunk) == seq_len + 1:
                    self.chunks.append(torch.tensor(chunk, dtype=torch.long))

    def __len__(self):
        return len(self.chunks)

    def __getitem__(self, idx):
        chunk = self.chunks[idx]
        return chunk[:-1], chunk[1:]


def build_loaders(encode_fn):
    with open(TRAIN_PATH, "r") as f: train_tunes = json.load(f)
    with open(VAL_PATH,   "r") as f: val_tunes   = json.load(f)
    with open(TEST_PATH,  "r") as f: test_tunes  = json.load(f)

    train_ds = ABCDataset(train_tunes, encode_fn)
    val_ds   = ABCDataset(val_tunes,   encode_fn)
    test_ds  = ABCDataset(test_tunes,  encode_fn)

    print(f"Train chunks: {len(train_ds):,}")
    print(f"Val   chunks: {len(val_ds):,}")
    print(f"Test  chunks: {len(test_ds):,}")

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  drop_last=True)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, drop_last=False)
    test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False, drop_last=False)
    return train_loader, val_loader, test_loader


# ---------------------------------------------------------------------------
# 5. Training helpers
# ---------------------------------------------------------------------------

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train_one_epoch(model, loader, optimizer, vocab_size, pad_idx, epoch_start, scheduler=None):
    model.train()
    total_loss, total_tokens = 0, 0
    n_batches = len(loader)

    for batch_idx, (x, y) in enumerate(loader):
        x, y = x.to(device), y.to(device)

        logits = model(x)
        loss   = F.cross_entropy(
            logits.reshape(-1, vocab_size),
            y.reshape(-1),
            ignore_index=pad_idx,
        )

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if scheduler:
            scheduler.step()

        total_loss   += loss.item() * y.numel()
        total_tokens += y.numel()

        if (batch_idx + 1) % 100 == 0 or (batch_idx + 1) == n_batches:
            pct     = (batch_idx + 1) / n_batches
            elapsed = time.time() - epoch_start
            eta     = elapsed / pct - elapsed
            avg     = total_loss / total_tokens
            print(f"\r  [{pct*100:5.1f}%] batch {batch_idx+1}/{n_batches} "
                  f"| loss: {avg:.4f} | ETA: {eta:.0f}s", end="")

    print()
    return total_loss / total_tokens


@torch.no_grad()
def evaluate(model, loader, vocab_size, pad_idx):
    model.eval()
    total_loss, total_tokens = 0, 0
    for x, y in loader:
        x, y   = x.to(device), y.to(device)
        logits = model(x)
        loss   = F.cross_entropy(
            logits.reshape(-1, vocab_size),
            y.reshape(-1),
            ignore_index=pad_idx,
        )
        total_loss   += loss.item() * y.numel()
        total_tokens += y.numel()

    avg_loss   = total_loss / total_tokens
    perplexity = math.exp(avg_loss)
    return avg_loss, perplexity


def train_model(model, train_loader, val_loader, vocab_size, pad_idx,
                epochs=10, lr=3e-4):
    """Full training loop. Returns (model, history)."""
    model     = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {param_count:,}")
    print(f"Training for {epochs} epoch(s)...\n")

    history = {"train_loss": [], "val_loss": [], "val_ppl": []}

    for epoch in range(1, epochs + 1):
        t0         = time.time()
        train_loss = train_one_epoch(model, train_loader, optimizer, vocab_size, pad_idx, t0)
        val_loss, val_ppl = evaluate(model, val_loader, vocab_size, pad_idx)
        elapsed    = time.time() - t0

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_ppl"].append(val_ppl)

        print(f"Epoch {epoch:>2}/{epochs} | "
              f"Train Loss: {train_loss:.4f} | "
              f"Val Loss: {val_loss:.4f} | "
              f"Val PPL: {val_ppl:.2f} | "
              f"Time: {elapsed:.1f}s")

    print("\nTraining complete.")
    return model, history


# ---------------------------------------------------------------------------
# 6. Generation & evaluation helpers
# ---------------------------------------------------------------------------

PROMPTS = [
    "X:1\nL:1/8\nM:4/4\nK:G\n|:",
    "X:1\nL:1/8\nM:6/8\nK:D\n|:",
    "X:1\nL:1/4\nM:3/4\nK:Amin\n",
]


@torch.no_grad()
def generate(model, prompt, c2i, decode_fn, pad_idx, seq_len=SEQ_LEN,
             max_length=512, temperature=0.8):
    model.eval()
    token_ids = [c2i.get(ch, pad_idx) for ch in prompt]

    for _ in range(max_length):
        x          = torch.tensor([token_ids[-seq_len:]], dtype=torch.long, device=device)
        logits     = model(x)
        next_logits = logits[0, -1, :] / temperature
        probs      = F.softmax(next_logits, dim=-1)
        next_token = torch.multinomial(probs, 1).item()
        if next_token == c2i.get("<EOS>", -1):
            break
        token_ids.append(next_token)

    return decode_fn(token_ids)


def show_me(model, c2i, decode_fn, pad_idx):
    """Generate a few sample tunes and print them."""
    model = model.to(device)
    for i, prompt in enumerate(PROMPTS):
        tune  = generate(model, prompt, c2i, decode_fn, pad_idx)
        lines = tune.strip().split("\n")
        meta  = {}
        for line in lines:
            if line.startswith("K:"): meta["Key"]  = line[2:]
            if line.startswith("M:"): meta["Time"] = line[2:]
        print(f"{'='*50}")
        print(f"Generated Tune {i+1}  |  Key: {meta.get('Key','?')}  |  Time: {meta.get('Time','?')}")
        print(f"{'='*50}")
        print(tune)
        print()


def benchmark(model, test_loader, vocab_size, pad_idx):
    """Evaluate on test set and print perplexity score."""
    model = model.to(device)
    test_loss, test_ppl = evaluate(model, test_loader, vocab_size, pad_idx)
    print(f"Test Loss:       {test_loss:.4f}")
    print(f"Test Perplexity: {test_ppl:.2f}")
    print(f"\nYour score: {test_ppl:.2f}")
    return test_ppl


# ---------------------------------------------------------------------------
# 7. Visualisation
# ---------------------------------------------------------------------------

def visualize_history(history, model_name="Model", save_path=None):
    """
    Plot training/validation loss curves and validation perplexity.
    If save_path is given the figure is saved to disk; otherwise displayed.
    """
    epochs = list(range(1, len(history["train_loss"]) + 1))

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(f"{model_name} — Training History", fontsize=14, fontweight="bold")

    # --- Loss ---
    ax = axes[0]
    ax.plot(epochs, history["train_loss"], marker="o", label="Train Loss", linewidth=2)
    ax.plot(epochs, history["val_loss"],   marker="s", label="Val Loss",   linewidth=2, linestyle="--")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.set_title("Loss Curves")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # --- Perplexity ---
    ax = axes[1]
    ax.plot(epochs, history["val_ppl"], marker="^", color="darkorange", linewidth=2, label="Val PPL")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Perplexity")
    ax.set_title("Validation Perplexity")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Plot saved → {save_path}")
    else:
        # Try to show; will silently fail in headless environments
        try:
            plt.show()
        except Exception:
            pass
    plt.close(fig)


# ---------------------------------------------------------------------------
# 8. LSTM Model
# ---------------------------------------------------------------------------

class LockedDropout(nn.Module):
    """Same dropout mask across every timestep — critical for RNNs."""
    def forward(self, x, p=0.5):
        if not self.training or p == 0:
            return x
        mask = x.new_empty(x.size(0), 1, x.size(2)).bernoulli_(1 - p).div_(1 - p)
        return x * mask


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-8):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps    = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class LSTMModel(nn.Module):
    """
    Stacked LSTM with:
      - Locked dropout
      - Residual connections between layers
      - RMSNorm after each layer
      - Weight-tied output head
      - Forget-gate bias initialised to 1
      - Orthogonal weight init
    """
    def __init__(
        self,
        vocab_size   = None,   # filled from globals inside main()
        pad_idx      = 0,
        d_model      = 512,
        n_layers     = 3,
        embed_drop   = 0.15,
        lstm_drop    = 0.25,
        output_drop  = 0.35,
    ):
        super().__init__()
        self.n_layers    = n_layers
        self.embed_drop  = embed_drop
        self.lstm_drop   = lstm_drop
        self.output_drop = output_drop

        self.embedding  = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        self.drop       = LockedDropout()
        self.lstms      = nn.ModuleList(
            [nn.LSTM(d_model, d_model, batch_first=True) for _ in range(n_layers)]
        )
        self.norms      = nn.ModuleList([RMSNorm(d_model) for _ in range(n_layers)])
        self.final_norm = RMSNorm(d_model)

        # Weight-tied output head
        self.head        = nn.Linear(d_model, vocab_size, bias=False)
        self.head.weight = self.embedding.weight

        self._init_weights()

    def _init_weights(self):
        with torch.no_grad():
            nn.init.normal_(self.embedding.weight, std=0.02)
            self.embedding.weight[0].zero_()   # PAD row = 0
            for lstm in self.lstms:
                for name, p in lstm.named_parameters():
                    if "weight" in name:
                        nn.init.orthogonal_(p)
                    elif "bias" in name:
                        nn.init.zeros_(p)
                        n = p.size(0)
                        p[n // 4 : n // 2].fill_(1.0)   # forget gate bias → 1

    def forward(self, x):                          # (B, T)
        h = self.embedding(x)                      # (B, T, D)
        h = self.drop(h, self.embed_drop)
        for i in range(self.n_layers):
            residual = h
            h, _     = self.lstms[i](h)
            h        = self.drop(h, self.lstm_drop)
            h        = h + residual                # residual connection
            h        = self.norms[i](h)
        h = self.final_norm(h)
        h = self.drop(h, self.output_drop)
        return self.head(h)                        # (B, T, V)


# ---------------------------------------------------------------------------
# 9. Transformer Model (decoder-only, GPT-style)
# ---------------------------------------------------------------------------

class CausalSelfAttention(nn.Module):
    """
    Multi-head causal self-attention with pre-norm and a causal mask.
    Supports standard scaled dot-product attention.
    """
    def __init__(self, d_model, n_heads, attn_drop=0.1, resid_drop=0.1, seq_len=SEQ_LEN):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.n_heads  = n_heads
        self.d_head   = d_model // n_heads

        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.attn_drop  = nn.Dropout(attn_drop)
        self.resid_drop = nn.Dropout(resid_drop)

        # Causal mask (lower-triangular)
        mask = torch.tril(torch.ones(seq_len, seq_len))
        self.register_buffer("mask", mask.view(1, 1, seq_len, seq_len))

    def forward(self, x):
        B, T, C = x.shape
        Q, K, V = self.qkv_proj(x).split(C, dim=2)           # each (B, T, C)

        def split_heads(t):
            return t.view(B, T, self.n_heads, self.d_head).transpose(1, 2)  # (B, H, T, d)

        Q, K, V = split_heads(Q), split_heads(K), split_heads(V)

        scale    = self.d_head ** -0.5
        scores   = (Q @ K.transpose(-2, -1)) * scale          # (B, H, T, T)
        scores   = scores.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
        weights  = self.attn_drop(F.softmax(scores, dim=-1))

        out = (weights @ V).transpose(1, 2).contiguous().view(B, T, C)  # (B, T, C)
        return self.resid_drop(self.out_proj(out))


class FeedForward(nn.Module):
    """Position-wise FFN: Linear → GELU → Linear with residual dropout."""
    def __init__(self, d_model, ffn_mult=4, drop=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_model * ffn_mult, bias=False),
            nn.GELU(),
            nn.Linear(d_model * ffn_mult, d_model, bias=False),
            nn.Dropout(drop),
        )

    def forward(self, x):
        return self.net(x)


class TransformerBlock(nn.Module):
    """Pre-Norm Transformer block: LayerNorm → Attention → Residual → LayerNorm → FFN → Residual."""
    def __init__(self, d_model, n_heads, seq_len, attn_drop=0.1, ffn_drop=0.1, ffn_mult=4):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn  = CausalSelfAttention(d_model, n_heads, attn_drop, ffn_drop, seq_len)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn   = FeedForward(d_model, ffn_mult, ffn_drop)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


class TransformerModel(nn.Module):
    """
    Decoder-only Transformer (GPT-style) for character-level music generation.

    Architecture highlights:
      - Learned token embeddings + learned positional embeddings
      - N stacked Pre-Norm Transformer blocks
      - Final LayerNorm
      - Weight-tied output projection → same matrix as token embedding
      - ~6–8 M parameters with defaults (d_model=256, n_layers=6, n_heads=8)
    """
    def __init__(
        self,
        vocab_size = None,
        pad_idx    = 0,
        seq_len    = SEQ_LEN,
        d_model    = 256,
        n_layers   = 6,
        n_heads    = 8,
        ffn_mult   = 4,
        drop       = 0.1,
    ):
        super().__init__()
        self.seq_len = seq_len

        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        self.pos_emb = nn.Embedding(seq_len,    d_model)

        self.drop    = nn.Dropout(drop)
        self.blocks  = nn.ModuleList([
            TransformerBlock(d_model, n_heads, seq_len, drop, drop, ffn_mult)
            for _ in range(n_layers)
        ])
        self.ln_f    = nn.LayerNorm(d_model)

        # Weight-tied head
        self.head        = nn.Linear(d_model, vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight

        self._init_weights()

    def _init_weights(self):
        with torch.no_grad():
            nn.init.normal_(self.tok_emb.weight, std=0.02)
            nn.init.normal_(self.pos_emb.weight, std=0.01)
            self.tok_emb.weight[0].zero_()    # PAD row = 0
            for module in self.modules():
                if isinstance(module, nn.Linear):
                    nn.init.normal_(module.weight, std=0.02)
                    if module.bias is not None:
                        nn.init.zeros_(module.bias)

    def forward(self, x):                                    # (B, T)
        B, T  = x.shape
        pos   = torch.arange(T, device=x.device).unsqueeze(0)   # (1, T)
        h     = self.drop(self.tok_emb(x) + self.pos_emb(pos))  # (B, T, D)
        for block in self.blocks:
            h = block(h)
        h = self.ln_f(h)
        return self.head(h)                                  # (B, T, V)


# ---------------------------------------------------------------------------
# 10. Main entry-point
# ---------------------------------------------------------------------------

# ── Jupyter / notebook compatibility ────────────────────────────────────────
# When running inside a Jupyter kernel sys.argv[0] is the kernel launcher,
# not a CLI argument list — so argparse would crash.  We detect this and fall
# back to a plain config dict that you can edit directly in the notebook.

def _in_jupyter() -> bool:
    try:
        from IPython import get_ipython
        shell = get_ipython()
        return shell is not None and hasattr(shell, "kernel")
    except ImportError:
        return False


# ┌─────────────────────────────────────────────────────────────────────────┐
# │  NOTEBOOK CONFIG — edit these values when running inside Jupyter/Colab. │
# │  They are ignored when the script is run from the command line.         │
# └─────────────────────────────────────────────────────────────────────────┘
NOTEBOOK_CONFIG = {
    "model":   "trans",   # "trans" → Transformer  |  "lstm" → LSTM
    "epochs":  10,
    "lr":      3e-4,
    "save":    None,      # e.g. "my_model.pt"  or  None
    "load":    None,      # e.g. "my_model.pt"  or  None  (skips training)
    "no_plot": False,
}


def main():
    if _in_jupyter():
        # Use notebook config dict
        cfg       = NOTEBOOK_CONFIG
        model_arg = cfg["model"]
        epochs    = cfg["epochs"]
        lr        = cfg["lr"]
        save_path = cfg["save"]
        load_path = cfg["load"]
        no_plot   = cfg["no_plot"]
    else:
        # Normal CLI usage
        parser = argparse.ArgumentParser(description="IrishMAN character-level LM")
        parser.add_argument("model",     choices=["trans", "lstm"])
        parser.add_argument("--epochs",  type=int,   default=10)
        parser.add_argument("--lr",      type=float, default=3e-4)
        parser.add_argument("--save",    type=str,   default=None)
        parser.add_argument("--load",    type=str,   default=None)
        parser.add_argument("--no-plot", action="store_true")
        args      = parser.parse_args()
        model_arg = args.model
        epochs    = args.epochs
        lr        = args.lr
        save_path = args.save
        load_path = args.load
        no_plot   = args.no_plot

    print(f"\nUsing device: {device}\n")

    # --- Data ---
    if splits_already_exist():
        with open(SPLIT_INFO_PATH) as f:
            split_info = json.load(f)
        print("Dataset splits already exist, skipping download.")
    else:
        print("Dataset not found. Downloading and splitting...\n")
        split_info = download_and_split()

    print(f"Train: {split_info['train_size']:>7,} | "
          f"Test: {split_info['test_size']:>6,} | "
          f"Val: {split_info['val_size']:>5,} | "
          f"Checksum: {split_info['train_checksum']}\n")

    # --- Tokenizer ---
    vocab, c2i, i2c, pad_idx, eos_idx = build_tokenizer(TRAIN_PATH)
    vocab_size = len(vocab)
    encode, decode = build_encode_decode(c2i, i2c, pad_idx, eos_idx)
    print(f"Vocabulary size: {vocab_size}  (PAD={pad_idx}, EOS={eos_idx})\n")

    # --- DataLoaders ---
    train_loader, val_loader, test_loader = build_loaders(encode)
    print()

    # --- Build model ---
    model_name = model_arg
    if model_name == "trans":
        model = TransformerModel(vocab_size=vocab_size, pad_idx=pad_idx, seq_len=SEQ_LEN,
                                 d_model=256, n_layers=6, n_heads=8, drop=0.1)
        label = "Transformer"
    else:
        model = LSTMModel(vocab_size=vocab_size, pad_idx=pad_idx,
                          d_model=512, n_layers=3)
        label = "LSTM"

    model = model.to(device)
    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f">>> {label} model | {param_count:,} parameters\n")

    # --- Load or Train ---
    history = None
    if load_path:
        print(f"Loading weights from {load_path} ...")
        model.load_state_dict(torch.load(load_path, map_location=device))
        print("Loaded.\n")
    else:
        model, history = train_model(
            model, train_loader, val_loader,
            vocab_size, pad_idx,
            epochs=epochs, lr=lr,
        )

        # Visualise
        if history and not no_plot:
            plot_path = os.path.join(
                PREFERRED_SAVE_DIR,
                f"{model_name}_history.png",
            )
            visualize_history(history, label, save_path=plot_path)

    # --- Save weights ---
    if save_path:
        torch.save(model.state_dict(), save_path)
        print(f"Model saved → {save_path}\n")
    else:
        default_save = os.path.join(PREFERRED_SAVE_DIR, f"{model_name}_model.pt")
        torch.save(model.state_dict(), default_save)
        print(f"Model auto-saved → {default_save}\n")

    # --- Sample generations ---
    print("=" * 60)
    print("Generating sample tunes...")
    print("=" * 60)
    show_me(model, c2i, decode, pad_idx)

    # --- Benchmark ---
    print("=" * 60)
    print("Benchmarking on test set...")
    print("=" * 60)
    benchmark(model, test_loader, vocab_size, pad_idx)


if __name__ == "__main__":
    main()
