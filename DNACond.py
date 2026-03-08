from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, Subset


EPS = 1e-6


def configure_runtime() -> None:
    """
    Fast runtime setup without forcing deterministic kernels.
    This avoids CuBLAS deterministic warnings on CUDA >= 10.2.
    """
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False


def parse_shifts(text: str) -> list[int]:
    out: list[int] = []
    for part in str(text).split(","):
        s = part.strip()
        if not s:
            continue
        v = int(s)
        if v > 0:
            out.append(v)
    return out


def load_bits_2d(path: Path, seq_len: int = 1000, max_sequences: int | None = None) -> np.ndarray:
    raw = path.read_bytes()
    arr = np.frombuffer(raw, dtype=np.uint8)
    bits = arr[(arr == 48) | (arr == 49)] - 48
    if bits.size % seq_len != 0:
        raise ValueError(f"Bit count {bits.size} is not divisible by seq_len={seq_len}.")

    n_seq = bits.size // seq_len
    if max_sequences is not None:
        n_seq = min(int(max_sequences), int(n_seq))
    bits = bits[: n_seq * seq_len].reshape(n_seq, seq_len)
    return bits.astype(np.float32, copy=False)


def write_bits_2d(path: Path, bits_2d: np.ndarray) -> None:
    bits_u8 = bits_2d.astype(np.uint8, copy=False)
    buf = np.concatenate(
        [
            bits_u8 + 48,
            np.full((bits_u8.shape[0], 1), 10, dtype=np.uint8),
        ],
        axis=1,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(buf.tobytes())


def make_even_indices(n_total: int, n_pick: int) -> np.ndarray:
    if n_pick >= n_total:
        return np.arange(n_total, dtype=np.int64)
    grid = np.linspace(0, n_total - 1, num=n_pick, endpoint=True, dtype=np.float64)
    idx = np.floor(grid).astype(np.int64)
    return np.unique(idx)


def deterministic_split(dataset: Dataset, val_ratio: float) -> tuple[Dataset, Dataset]:
    n = len(dataset)
    if n < 2:
        return dataset, Subset(dataset, [])

    n_val = max(1, int(round(n * float(val_ratio))))
    n_val = min(n_val, n - 1)
    n_train = n - n_val
    train_idx = np.arange(0, n_train, dtype=np.int64)
    val_idx = np.arange(n_train, n, dtype=np.int64)
    return Subset(dataset, train_idx.tolist()), Subset(dataset, val_idx.tolist())


def hash_bucket_split_indices(
    bits_2d: np.ndarray,
    *,
    num_buckets: int = 100,
    train_bucket_end: int = 70,
    val_bucket_end: int = 85,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Deterministic train/val/test split by per-sequence hash buckets.
    No RNG required, while ensuring split independence by content hashing.
    """
    b = int(num_buckets)
    t_end = int(train_bucket_end)
    v_end = int(val_bucket_end)
    if b <= 1:
        raise ValueError("num_buckets must be > 1")
    if not (0 < t_end < v_end <= b):
        raise ValueError("Require 0 < train_bucket_end < val_bucket_end <= num_buckets")

    bits_u8 = bits_2d.astype(np.uint8, copy=False)
    packed = np.packbits(bits_u8, axis=1, bitorder="little")

    train_idx: list[int] = []
    val_idx: list[int] = []
    test_idx: list[int] = []

    for i in range(packed.shape[0]):
        h = hashlib.blake2b(packed[i].tobytes(), digest_size=8).digest()
        bucket = int.from_bytes(h, "little", signed=False) % b
        if bucket < t_end:
            train_idx.append(i)
        elif bucket < v_end:
            val_idx.append(i)
        else:
            test_idx.append(i)

    if len(train_idx) == 0 or len(val_idx) == 0 or len(test_idx) == 0:
        raise RuntimeError(
            f"Hash split empty bucket group: train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)}"
        )

    return (
        np.asarray(train_idx, dtype=np.int64),
        np.asarray(val_idx, dtype=np.int64),
        np.asarray(test_idx, dtype=np.int64),
    )


class BitDataset(Dataset):
    def __init__(self, bits_2d: np.ndarray):
        self.x = torch.from_numpy(bits_2d.astype(np.float32, copy=False)).unsqueeze(1)  # [N,1,L]

    def __len__(self) -> int:
        return self.x.shape[0]

    def __getitem__(self, idx: int) -> torch.Tensor:
        return self.x[idx]


class Residual1DBlock(nn.Module):
    def __init__(self, channels: int, dilation: int = 1):
        super().__init__()
        pad = dilation
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=3, padding=pad, dilation=dilation, bias=False)
        self.bn1 = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=3, padding=pad, dilation=dilation, bias=False)
        self.bn2 = nn.BatchNorm1d(channels)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.act(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        return self.act(x + y)


class TinyDebiasCNN(nn.Module):
    """Smaller model for faster CPU training."""

    def __init__(self, channels: int = 24):
        super().__init__()
        c = int(channels)
        self.stem = nn.Sequential(
            nn.Conv1d(1, c, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm1d(c),
            nn.GELU(),
        )
        self.body = nn.Sequential(
            Residual1DBlock(c, dilation=1),
            Residual1DBlock(c, dilation=2),
            Residual1DBlock(c, dilation=4),
        )
        self.head = nn.Sequential(
            nn.Conv1d(c, c // 2, kernel_size=1, bias=False),
            nn.BatchNorm1d(c // 2),
            nn.GELU(),
            nn.Conv1d(c // 2, 1, kernel_size=1, bias=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.stem(x)
        z = self.body(z)
        logits = self.head(z)
        return logits.squeeze(1)  # [B, L]


def init_model_no_rng(model: nn.Module) -> None:
    """
    Initialize model weights without calling any RNG.
    Uses deterministic index-based values (sinusoidal pattern).
    """
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, nn.Conv1d):
                w = module.weight
                idx = torch.arange(w.numel(), device=w.device, dtype=torch.float32).reshape_as(w)
                w.copy_(0.03 * torch.sin(idx * 0.017))
                if module.bias is not None:
                    module.bias.zero_()
            elif isinstance(module, nn.BatchNorm1d):
                module.weight.fill_(1.0)
                module.bias.zero_()
                module.running_mean.zero_()
                module.running_var.fill_(1.0)


@dataclass
class LossParts:
    total: torch.Tensor
    balance: torch.Tensor
    entropy_gap: torch.Tensor
    autocorr: torch.Tensor
    trans_gap: torch.Tensor
    local_balance: torch.Tensor


def compute_loss(
    logits: torch.Tensor,
    *,
    w_balance: float = 6.0,
    w_entropy: float = 2.5,
    w_autocorr: float = 2.0,
    w_trans: float = 1.5,
    w_local_balance: float = 1.5,
    lags: tuple[int, ...] = (1, 2, 3, 5, 8, 13, 21, 34),
) -> LossParts:
    probs = torch.sigmoid(logits).clamp(EPS, 1.0 - EPS)
    balance = (probs.mean() - 0.5).abs()

    entropy = -(probs * torch.log(probs) + (1.0 - probs) * torch.log(1.0 - probs)).mean()
    entropy_gap = (entropy - math.log(2.0)).abs()

    x = probs * 2.0 - 1.0
    ac_terms = []
    L = x.shape[1]
    for lag in lags:
        if lag >= L:
            continue
        ac_terms.append((x[:, :-lag] * x[:, lag:]).mean().abs())
    autocorr = torch.stack(ac_terms).mean() if ac_terms else torch.zeros((), device=x.device)

    if L >= 2:
        p0 = probs[:, :-1]
        p1 = probs[:, 1:]
        p_flip = (p0 * (1.0 - p1) + (1.0 - p0) * p1).mean()
        trans_gap = (p_flip - 0.5).abs()
    else:
        trans_gap = torch.zeros((), device=probs.device)

    if L >= 64:
        windows = probs.unfold(dimension=1, size=64, step=32)
        local_balance = (windows.mean(dim=2) - 0.5).abs().mean()
    else:
        local_balance = torch.zeros((), device=probs.device)

    total = (
        float(w_balance) * balance
        + float(w_entropy) * entropy_gap
        + float(w_autocorr) * autocorr
        + float(w_trans) * trans_gap
        + float(w_local_balance) * local_balance
    )
    return LossParts(
        total=total,
        balance=balance,
        entropy_gap=entropy_gap,
        autocorr=autocorr,
        trans_gap=trans_gap,
        local_balance=local_balance,
    )


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    *,
    epochs: int,
    lr: float,
    weight_decay: float,
    patience: int,
    min_delta: float,
) -> dict:
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    best_score = float("inf")
    best_state = None
    history = []
    no_improve = 0
    stopped_early = False
    stop_epoch = int(epochs)
    train_t0 = time.time()

    for epoch in range(1, int(epochs) + 1):
        t0 = time.time()
        model.train()
        train_total = 0.0
        train_count = 0

        for batch in train_loader:
            batch = batch.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            logits = model(batch)
            parts = compute_loss(logits)
            parts.total.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            bs = batch.shape[0]
            train_total += float(parts.total.item()) * bs
            train_count += bs

        model.eval()
        val_total = 0.0
        val_balance = 0.0
        val_entropy_gap = 0.0
        val_autocorr = 0.0
        val_trans_gap = 0.0
        val_local_balance = 0.0
        val_count = 0
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(device, non_blocking=True)
                logits = model(batch)
                parts = compute_loss(logits)
                bs = batch.shape[0]
                val_total += float(parts.total.item()) * bs
                val_balance += float(parts.balance.item()) * bs
                val_entropy_gap += float(parts.entropy_gap.item()) * bs
                val_autocorr += float(parts.autocorr.item()) * bs
                val_trans_gap += float(parts.trans_gap.item()) * bs
                val_local_balance += float(parts.local_balance.item()) * bs
                val_count += bs

        train_loss = train_total / max(train_count, 1)
        val_loss = val_total / max(val_count, 1)
        val_bal = val_balance / max(val_count, 1)
        val_ent_gap = val_entropy_gap / max(val_count, 1)
        val_ac = val_autocorr / max(val_count, 1)
        val_tr = val_trans_gap / max(val_count, 1)
        val_lbal = val_local_balance / max(val_count, 1)
        score = val_bal + val_ent_gap + val_ac + val_tr + val_lbal

        if score < (best_score - float(min_delta)):
            best_score = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        dt = time.time() - t0
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_balance": val_bal,
            "val_entropy_gap": val_ent_gap,
            "val_autocorr": val_ac,
            "val_trans_gap": val_tr,
            "val_local_balance": val_lbal,
            "score": score,
            "sec": dt,
        }
        history.append(row)
        print(
            f"[Epoch {epoch:02d}] "
            f"train={train_loss:.6f} val={val_loss:.6f} "
            f"bal={val_bal:.6f} ent_gap={val_ent_gap:.6f} ac={val_ac:.6f} "
            f"tr={val_tr:.6f} lbal={val_lbal:.6f} score={score:.6f} "
            f"time={dt:.1f}s no_improve={no_improve}"
        )

        if int(patience) > 0 and no_improve >= int(patience):
            stopped_early = True
            stop_epoch = int(epoch)
            print(f"[EarlyStop] Triggered at epoch={epoch}, patience={patience}, min_delta={min_delta}")
            break

    if best_state is None:
        raise RuntimeError("Training did not produce a valid model state.")

    model.load_state_dict(best_state, strict=True)
    train_time_sec = time.time() - train_t0
    print(f"[Train] total_time={train_time_sec:.2f}s")
    return {
        "best_score": best_score,
        "history": history,
        "stopped_early": bool(stopped_early),
        "stop_epoch": int(stop_epoch),
        "train_time_sec": float(train_time_sec),
        "patience": int(patience),
        "min_delta": float(min_delta),
    }


def xor_shift_mix(bits_2d: np.ndarray, shifts: list[int]) -> np.ndarray:
    """Deterministic XOR self-mix; no new entropy source."""
    if len(shifts) == 0:
        return bits_2d.astype(np.uint8, copy=False)
    out = bits_2d.astype(np.uint8, copy=True)
    _, l = out.shape
    valid = [int(s) for s in shifts if 0 < int(s) < l]
    if len(valid) == 0:
        return out
    for s in valid:
        out[:, s:] ^= out[:, :-s]
    for s in valid:
        k = min(int(s) + 1, l - 1)
        out[:, :-k] ^= out[:, k:]
    return out


def _median_threshold(p: np.ndarray) -> np.ndarray:
    thr = np.median(p, axis=1, keepdims=True)
    out = (p > thr).astype(np.uint8)
    return out


def generate_bits_array(
    model: nn.Module,
    data_loader: DataLoader,
    device: torch.device,
    *,
    mode: str,
    temperature: float,
    shifts: list[int],
) -> np.ndarray:
    mode = str(mode).lower()
    if mode not in {"threshold", "median_threshold"}:
        raise ValueError("mode must be one of: threshold, median_threshold")

    model.eval()
    outs = []
    with torch.no_grad():
        for batch in data_loader:
            batch = batch.to(device, non_blocking=True)
            logits = model(batch)
            probs = torch.sigmoid(logits / float(temperature)).clamp(EPS, 1.0 - EPS).cpu().numpy()

            if mode == "threshold":
                out = (probs > 0.5).astype(np.uint8)
            else:
                out = _median_threshold(probs)

            out = xor_shift_mix(out, shifts)

            # collapse guard
            one_ratio = float(out.mean())
            if one_ratio < 0.1 or one_ratio > 0.9:
                out = _median_threshold(probs)
                out = xor_shift_mix(out, shifts)

            outs.append(out.astype(np.uint8, copy=False))
    return np.concatenate(outs, axis=0) if outs else np.empty((0, 0), dtype=np.uint8)


def metrics_from_bits(bits: np.ndarray, *, markov_max_samples: int = 2_000_000) -> dict:
    bits = bits.astype(np.uint8, copy=False).reshape(-1)
    n = int(bits.size)
    if n == 0:
        return {
            "n_bits": 0,
            "balance_abs": float("nan"),
            "autocorr_max_lag32": float("nan"),
            "longest_run": 0,
            "p_guess_markov8": float("nan"),
            "hmin_markov8": float("nan"),
            "nist_monobit_p": float("nan"),
            "nist_runs_p": float("nan"),
        }

    balance_abs = abs(float(bits.mean()) - 0.5)

    if n == 1:
        longest_run = 1
    else:
        changes = np.flatnonzero(bits[1:] != bits[:-1])
        lengths = np.diff(np.r_[-1, changes, n - 1])
        longest_run = int(lengths.max())

    mu = 2.0 * float(bits.mean()) - 1.0
    var = 1.0 - mu * mu
    if var <= 1e-12:
        ac_max = 1.0
    else:
        ac_max = 0.0
        for k in range(1, 33):
            m = n - k
            b1 = bits[:-k]
            b2 = bits[k:]
            diff = int(np.count_nonzero(b1 ^ b2))
            exy = 1.0 - 2.0 * (diff / m)
            ex1 = 2.0 * float(b1.mean()) - 1.0
            ex2 = 2.0 * float(b2.mean()) - 1.0
            cov = exy - mu * ex1 - mu * ex2 + mu * mu
            rho = cov / var
            ac_max = max(ac_max, abs(float(rho)))

    use_bits = bits
    if n > markov_max_samples:
        step = max(1, n // int(markov_max_samples))
        use_bits = bits[::step]
    k = 8
    m = int(use_bits.size)
    if m <= k + 1:
        p_guess = float("nan")
        hmin = float("nan")
    else:
        mask = (1 << k) - 1
        ctx = 0
        for i in range(k):
            ctx = ((ctx << 1) | int(use_bits[i])) & mask
        c0 = np.zeros(1 << k, dtype=np.int64)
        c1 = np.zeros(1 << k, dtype=np.int64)
        for t in range(k, m - 1):
            nxt = int(use_bits[t])
            if nxt:
                c1[ctx] += 1
            else:
                c0[ctx] += 1
            ctx = ((ctx << 1) | nxt) & mask
        ctx = 0
        for i in range(k):
            ctx = ((ctx << 1) | int(use_bits[i])) & mask
        acc = 0.0
        total = 0
        for t in range(k, m - 1):
            a = float(c0[ctx] + 1)
            b = float(c1[ctx] + 1)
            p1 = b / (a + b)
            acc += max(p1, 1.0 - p1)
            total += 1
            nxt = int(use_bits[t])
            ctx = ((ctx << 1) | nxt) & mask
        p_guess = acc / max(total, 1)
        hmin = -math.log2(p_guess) if p_guess > 0 else float("inf")

    x = (bits.astype(np.int8) * 2 - 1).astype(np.float64)
    s = float(np.abs(x.sum()))
    monobit_p = math.erfc(s / math.sqrt(2.0 * n))

    pi = float(bits.mean())
    if abs(pi - 0.5) >= (2.0 / math.sqrt(max(n, 1))):
        runs_p = 0.0
    else:
        vobs = 1 + int(np.count_nonzero(bits[1:] != bits[:-1]))
        runs_p = math.erfc(
            abs(vobs - 2.0 * n * pi * (1.0 - pi))
            / (2.0 * math.sqrt(2.0 * n) * pi * (1.0 - pi))
        )

    return {
        "n_bits": n,
        "balance_abs": float(balance_abs),
        "autocorr_max_lag32": float(ac_max),
        "longest_run": int(longest_run),
        "p_guess_markov8": float(p_guess),
        "hmin_markov8": float(hmin),
        "nist_monobit_p": float(monobit_p),
        "nist_runs_p": float(runs_p),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="CNN debias for dataset without introducing external random source.")
    ap.add_argument("--input_path", type=Path, default=Path("eurofins1.txt"))
    ap.add_argument("--seq_len", type=int, default=1000)
    ap.add_argument("--max_sequences", type=int, default=None)

    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch_size", type=int, default=0, help="0 => auto by device")
    ap.add_argument("--train_sequences", type=int, default=0, help="0 => auto (CPU uses subset)")
    ap.add_argument("--channels", type=int, default=24)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--min_delta", type=float, default=1e-5)
    ap.add_argument("--threads", type=int, default=0, help="0 => keep current torch threads")
    ap.add_argument("--hash_buckets", type=int, default=100,
                    help="Number of hash buckets for deterministic train/val/test split.")
    ap.add_argument("--train_bucket_end", type=int, default=70,
                    help="Buckets [0, train_bucket_end) are train.")
    ap.add_argument("--val_bucket_end", type=int, default=85,
                    help="Buckets [train_bucket_end, val_bucket_end) are val; remainder is test.")

    ap.add_argument("--infer_mode", type=str, default="median_threshold", choices=["threshold", "median_threshold"])
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--self_mix_shifts", type=str, default="1,2,3,5,7,11,13")

    ap.add_argument("--model_out_dir", type=Path, default=Path("checkpoints/cdr_no_new_rng"))
    ap.add_argument("--output_path", type=Path, default=Path("dataset_cdr.txt"))
    ap.add_argument("--report_json", type=Path, default=Path("dataset_cdr_report.json"))
    args = ap.parse_args()

    if not args.input_path.exists():
        raise FileNotFoundError(f"Input file not found: {args.input_path}")
    if int(args.rounds) < 1:
        raise ValueError("--rounds must be >= 1")

    total_t0 = time.perf_counter()
    configure_runtime()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        print("[WARN] CUDA unavailable: running on CPU.")
    print("[Info] no external RNG path: no fixed seed, no random sampling.")
    print(f"[Info] device={device}")

    if int(args.threads) > 0:
        torch.set_num_threads(int(args.threads))
        print(f"[Info] torch_num_threads={torch.get_num_threads()}")

    batch_size = int(args.batch_size)
    if batch_size <= 0:
        batch_size = 256 if device.type == "cuda" else 1024

    shifts = parse_shifts(args.self_mix_shifts)
    print(f"[Info] infer_mode={args.infer_mode}, self_mix_shifts={shifts}")
    print(f"[Info] epochs={args.epochs}, batch_size={batch_size}, rounds={args.rounds}")

    load_t0 = time.perf_counter()
    bits = load_bits_2d(args.input_path, seq_len=int(args.seq_len), max_sequences=args.max_sequences)
    n_all = bits.shape[0]
    bits_u8 = bits.astype(np.uint8, copy=False)
    raw_metrics = metrics_from_bits(bits_u8)
    train_hash_idx, val_hash_idx, test_hash_idx = hash_bucket_split_indices(
        bits_u8,
        num_buckets=int(args.hash_buckets),
        train_bucket_end=int(args.train_bucket_end),
        val_bucket_end=int(args.val_bucket_end),
    )
    raw_metrics_test = metrics_from_bits(bits_u8[test_hash_idx])
    load_sec = time.perf_counter() - load_t0
    print(f"[Timer] load+raw_metrics_sec={load_sec:.2f}")
    print("[Raw ]", json.dumps(raw_metrics, ensure_ascii=False))
    print(f"[Split] train={len(train_hash_idx)} val={len(val_hash_idx)} test={len(test_hash_idx)}")

    auto_train_seq = min(len(train_hash_idx), 20_000) if device.type == "cpu" else len(train_hash_idx)
    train_sequences = int(args.train_sequences) if int(args.train_sequences) > 0 else auto_train_seq
    train_sequences = min(train_sequences, len(train_hash_idx))
    train_local = make_even_indices(len(train_hash_idx), train_sequences)
    train_idx = train_hash_idx[train_local]
    val_idx = val_hash_idx
    print(f"[Info] effective_train_sequences={train_sequences}/{len(train_hash_idx)} (total={n_all})")

    current_bits = bits.copy()
    round_reports = []
    args.model_out_dir.mkdir(parents=True, exist_ok=True)

    for round_idx in range(1, int(args.rounds) + 1):
        print(f"\n[Round {round_idx}/{args.rounds}] starting ...")

        train_set = BitDataset(current_bits[train_idx])
        val_set = BitDataset(current_bits[val_idx])
        infer_dataset = BitDataset(current_bits)

        train_loader = DataLoader(
            train_set,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=(device.type == "cuda"),
            drop_last=False,
        )
        val_loader = DataLoader(
            val_set,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=(device.type == "cuda"),
            drop_last=False,
        )
        infer_loader = DataLoader(
            infer_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=(device.type == "cuda"),
            drop_last=False,
        )

        model = TinyDebiasCNN(channels=int(args.channels)).to(device)
        init_model_no_rng(model)
        print(f"[Model] params={sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
        print(f"[Data ] train={len(train_set)} val={len(val_set)} infer={len(infer_dataset)}")

        t0 = time.time()
        train_t0 = time.perf_counter()
        train_info = train_model(
            model,
            train_loader,
            val_loader,
            device,
            epochs=int(args.epochs),
            lr=float(args.lr),
            weight_decay=float(args.weight_decay),
            patience=int(args.patience),
            min_delta=float(args.min_delta),
        )
        train_sec = time.perf_counter() - train_t0

        infer_t0 = time.perf_counter()
        out_bits = generate_bits_array(
            model,
            infer_loader,
            device,
            mode=str(args.infer_mode),
            temperature=float(args.temperature),
            shifts=shifts,
        )
        infer_sec = time.perf_counter() - infer_t0

        metric_t0 = time.perf_counter()
        model_path = args.model_out_dir / f"round{round_idx}.pth"
        torch.save({"model_state_dict": model.state_dict()}, model_path)
        dt = time.time() - t0

        out_metrics = metrics_from_bits(out_bits.astype(np.uint8))
        out_metrics_test = metrics_from_bits(out_bits[test_hash_idx])
        metric_sec = time.perf_counter() - metric_t0
        print(f"[Timer] round={round_idx} train_sec={train_sec:.2f} infer_sec={infer_sec:.2f} metric+save_sec={metric_sec:.2f}")
        print(f"[Round {round_idx}] sec={dt:.2f} metrics={json.dumps(out_metrics, ensure_ascii=False)}")

        round_reports.append(
            {
                "round": round_idx,
                "model_path": str(model_path),
                "train": train_info,
                "metrics_output": out_metrics,
                "metrics_output_test": out_metrics_test,
                "elapsed_sec": float(dt),
                "timing": {
                    "train_sec": float(train_sec),
                    "infer_sec": float(infer_sec),
                    "metric_and_save_sec": float(metric_sec),
                },
            }
        )

        current_bits = out_bits.astype(np.float32, copy=False)

    write_t0 = time.perf_counter()
    write_bits_2d(args.output_path, current_bits.astype(np.uint8))
    write_sec = time.perf_counter() - write_t0
    final_metric_t0 = time.perf_counter()
    final_metrics = metrics_from_bits(current_bits.astype(np.uint8))
    final_metrics_test = metrics_from_bits(current_bits.astype(np.uint8)[test_hash_idx])
    final_metric_sec = time.perf_counter() - final_metric_t0

    report = {
        "config": {
            "input_path": str(args.input_path),
            "output_path": str(args.output_path),
            "model_out_dir": str(args.model_out_dir),
            "seq_len": int(args.seq_len),
            "max_sequences": None if args.max_sequences is None else int(args.max_sequences),
            "rounds": int(args.rounds),
            "epochs": int(args.epochs),
            "batch_size": int(batch_size),
            "train_sequences": int(train_sequences),
            "hash_buckets": int(args.hash_buckets),
            "train_bucket_end": int(args.train_bucket_end),
            "val_bucket_end": int(args.val_bucket_end),
            "channels": int(args.channels),
            "lr": float(args.lr),
            "weight_decay": float(args.weight_decay),
            "patience": int(args.patience),
            "min_delta": float(args.min_delta),
            "infer_mode": str(args.infer_mode),
            "temperature": float(args.temperature),
            "self_mix_shifts": shifts,
            "no_external_rng_init": True,
            "torch_num_threads": int(torch.get_num_threads()),
        },
        "split_sizes": {
            "train_hash": int(len(train_hash_idx)),
            "val_hash": int(len(val_hash_idx)),
            "test_hash": int(len(test_hash_idx)),
            "effective_train_used": int(train_sequences),
        },
        "metrics_raw": raw_metrics,
        "metrics_raw_test": raw_metrics_test,
        "metrics_output": final_metrics,
        "metrics_output_test": final_metrics_test,
        "delta": {
            "balance_abs": final_metrics["balance_abs"] - raw_metrics["balance_abs"],
            "autocorr_max_lag32": final_metrics["autocorr_max_lag32"] - raw_metrics["autocorr_max_lag32"],
            "hmin_markov8": final_metrics["hmin_markov8"] - raw_metrics["hmin_markov8"],
            "nist_monobit_p": final_metrics["nist_monobit_p"] - raw_metrics["nist_monobit_p"],
            "nist_runs_p": final_metrics["nist_runs_p"] - raw_metrics["nist_runs_p"],
        },
        "delta_test": {
            "balance_abs": final_metrics_test["balance_abs"] - raw_metrics_test["balance_abs"],
            "autocorr_max_lag32": final_metrics_test["autocorr_max_lag32"] - raw_metrics_test["autocorr_max_lag32"],
            "hmin_markov8": final_metrics_test["hmin_markov8"] - raw_metrics_test["hmin_markov8"],
            "nist_monobit_p": final_metrics_test["nist_monobit_p"] - raw_metrics_test["nist_monobit_p"],
            "nist_runs_p": final_metrics_test["nist_runs_p"] - raw_metrics_test["nist_runs_p"],
        },
        "rounds": round_reports,
        "timing": {
            "load_and_raw_metrics_sec": float(load_sec),
            "write_output_sec": float(write_sec),
            "final_metrics_sec": float(final_metric_sec),
            "total_sec": float(time.perf_counter() - total_t0),
        },
    }

    args.report_json.parent.mkdir(parents=True, exist_ok=True)
    args.report_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[Output] debiased file: {args.output_path}")
    print(f"[Report] {args.report_json}")
    print("[Final]", json.dumps(final_metrics, ensure_ascii=False))


if __name__ == "__main__":
    main()
