#!/usr/bin/env python3
"""
train_recall.py — trains MambaLab's toy models and exports JSON weights.

Development-time utility (Python 3.12 + NumPy only). The shipped application and
website have NO Python dependency: they load the exported JSON files.

Architecture (both flavors, single layer, single head):
  state H : (P=8 content dims) x (D=8 memory dims)  — the SSD key-value memory
  x_t     = E[token_t]                       (P,)
  mix_t   = x_t + rho * x_{t-1}              width-2 local mix: the same role the
                                             trapezoidal window plays in Mamba-3
                                             (and conv1d plays in Mamba-1/2):
                                             lets the VALUE position's write see
                                             its preceding KEY — this is what
                                             makes key->value binding possible.
  dt_t    = softplus(<x_t, wDt> + bDt)       scalar step size
  b_t     = WB @ mix_t                       (D,) write key
  c_t     = WC @ x_t                         (D,) read query
  euler   : alpha_p = exp(-exp(ALog_p) dt)
            H = diag(alpha) H + dt * outer(x_t, b_t)
  rotary  : lam_t = sigmoid(<x_t, wTrap> + bTrap)
            theta_t = <x_t, wAng> dt ;  Theta_t = cumsum
            b_t, c_t <- rotate consecutive pairs by Theta_t   (the RoPE trick)
            write = dt ((1-lam/2) outer(x_t, b_t) + (lam/2) outer(x_{t-1}, b_{t-1}))
            H = diag(alpha) H + write
  readout (final token T): y_p = c_T . H[p, :] + Dskip_p x_T[p]
            logits = WOut @ y + bOut           (loss/prediction at final token)

Tasks (episodes end at the token whose state is read out):
  recall: [K,V]x3 + QUERY + K_q                -> predict V of K_q  (vocab 17)
  parity: 8 bits + ?                           -> predict P0/P1 (XOR) (vocab 5)

The forward pass mirrors app/src/core/recall.js exactly (float64). Gradients are
hand-written reverse mode, verified against central finite differences BEFORE
training (abort on mismatch).

Expected outcomes (illustrative modeling on synthetic data, seed 7):
  recall + euler/rotary -> high accuracy   (outer-product memory = linear attention)
  parity + euler        -> ~ chance        (parity is not linear in a monotone sum)
  parity + rotary       -> high accuracy   (relative phase carries parity)

Exports app/public/weights/<task>-<flavor>.json and tools/training-report.md.
"""
from __future__ import annotations

import json
import math
import os
import sys
from dataclasses import dataclass

import numpy as np

P = 8    # content dims (x, values)
D = 8    # memory dims (write keys / read queries); rotary pairs over D
SEED = 7
STEPS = {"recall-euler": 5000, "recall-rotary": 5000, "parity-euler": 6000, "parity-rotary": 20000}
LR_MAP = {"parity-rotary": 5e-3}  # the phase pathway needs a stronger pull to escape the saddle
BATCH = 64
LR = 3e-3
EVAL_EPISODES = 512
CURVE_EVERY = 250
N_SAMPLES = 12

RECALL_KEYS = [f"K{i}" for i in range(1, 9)]
RECALL_VALUES = [f"V{i}" for i in range(1, 9)]
RECALL_VOCAB = RECALL_KEYS + RECALL_VALUES + ["QUERY"]
PARITY_VOCAB = ["B0", "B1", "?", "P0", "P1"]


# ---------------------------------------------------------------------------
# data generation
# ---------------------------------------------------------------------------
def gen_recall_episode(rng: np.random.Generator, k: int = 3) -> tuple[list[str], str]:
    idx = list(rng.permutation(len(RECALL_KEYS))[:k])
    pairs = [(RECALL_KEYS[i], RECALL_VALUES[int(rng.integers(0, len(RECALL_VALUES)))]) for i in idx]
    q = int(rng.integers(0, k))
    tokens: list[str] = []
    for key, val in pairs:
        tokens.extend([key, val])
    tokens.extend(["QUERY", pairs[q][0]])
    return tokens, pairs[q][1]


def gen_parity_episode(rng: np.random.Generator, n_bits: int = 8) -> tuple[list[str], str]:
    bits = rng.integers(0, 2, size=n_bits)
    parity = int(np.bitwise_xor.reduce(bits))
    tokens = ["B1" if b == 1 else "B0" for b in bits] + ["?"]
    return tokens, "P1" if parity == 1 else "P0"


def encode(vocab: list[str], episodes: list[tuple[list[str], str]]) -> tuple[np.ndarray, np.ndarray]:
    seqs = np.array([[vocab.index(t) for t in tokens] for tokens, _ in episodes])
    targets = np.array([vocab.index(t) for _, t in episodes])
    return seqs, targets


# ---------------------------------------------------------------------------
# parameters
# ---------------------------------------------------------------------------
@dataclass
class Params:
    E: np.ndarray          # (V, P)
    rho: float             # width-2 local mix coefficient
    wDt: np.ndarray        # (P,)
    bDt: float
    ALog: np.ndarray       # (P,)
    WB: np.ndarray         # (D, P)
    WC: np.ndarray         # (D, P)
    Dskip: np.ndarray      # (P,)
    WOut: np.ndarray       # (V, P)
    bOut: np.ndarray       # (V,)
    wTrap: np.ndarray | None = None   # (P,) rotary only
    bTrap: float = 0.0
    wAng: np.ndarray | None = None    # (P,) rotary only

    def as_dict(self) -> dict:
        d = {
            "E": self.E.tolist(), "rho": self.rho, "wDt": self.wDt.tolist(),
            "bDt": self.bDt, "ALog": self.ALog.tolist(), "WB": self.WB.tolist(),
            "WC": self.WC.tolist(), "Dskip": self.Dskip.tolist(),
            "WOut": self.WOut.tolist(), "bOut": self.bOut.tolist(),
        }
        if self.wTrap is not None:
            d["wTrap"] = self.wTrap.tolist()
            d["bTrap"] = self.bTrap
            d["wAng"] = self.wAng.tolist()
        return d

    def named_arrays(self) -> dict[str, np.ndarray]:
        out = {k: getattr(self, k) for k in ("E", "wDt", "ALog", "WB", "WC", "Dskip", "WOut", "bOut")}
        if self.wTrap is not None:
            out["wTrap"] = self.wTrap
            out["wAng"] = self.wAng
        return out


# Phase-scale initialization for the rotary flavor. Recall uses small phases
# (bindings stay clean); parity needs the phase pathway to carry signal from
# step one — a near-zero init leaves θ ≈ 0 where parity is invisible and the
# gradient signal vanishes (a flat saddle: we verified this failure mode with
# wAng ~ N(0, 0.5); it is itself a teaching point, see Module M7).
PHASE_SCALE = {"recall-rotary": 0.5, "parity-rotary": 8.0}


def init_params(rng: np.random.Generator, vocab_size: int, flavor: str, task: str = "recall") -> Params:
    p = Params(
        E=rng.normal(0, 0.5, size=(vocab_size, P)),
        rho=0.5,
        wDt=rng.normal(0, 0.3, size=P),
        bDt=float(np.log(np.expm1(0.15))),   # prior dt ~ 0.15
        ALog=rng.uniform(np.log(0.1), np.log(0.8), size=P),
        WB=rng.normal(0, 1 / math.sqrt(P), size=(D, P)),
        WC=rng.normal(0, 1 / math.sqrt(P), size=(D, P)),
        Dskip=np.zeros(P),                    # readout is purely the memory
        WOut=rng.normal(0, 1 / math.sqrt(P), size=(vocab_size, P)),
        bOut=np.zeros(vocab_size),
    )
    if flavor == "rotary":
        p.wTrap = rng.normal(0, 0.3, size=P)
        p.bTrap = 0.0
        p.wAng = rng.normal(0, PHASE_SCALE.get(f"{task}-rotary", 0.5), size=P)
    return p


# ---------------------------------------------------------------------------
# forward — mirrors app/src/core/recall.js exactly
# ---------------------------------------------------------------------------
def rotate_pairs(v: np.ndarray, theta: float) -> np.ndarray:
    out = v.copy()
    for i in range(0, len(v) - 1, 2):
        c, s = math.cos(theta), math.sin(theta)
        re, im = v[i], v[i + 1]
        out[i] = c * re - s * im
        out[i + 1] = s * re + c * im
    return out


def forward_single(p: Params, seq: np.ndarray) -> dict:
    x = p.E[seq]                                     # (L, P)
    L = seq.shape[0]
    rotary = p.wAng is not None

    z = x @ p.wDt + p.bDt                            # (L,)
    dt = np.logaddexp(z, 0.0)
    sig_z = 1.0 / (1.0 + np.exp(-z))

    lam = np.zeros(L)
    theta_cum = np.zeros(L)
    if rotary:
        zl = x @ p.wTrap + p.bTrap
        lam = 1.0 / (1.0 + np.exp(-zl))
        theta_cum = np.cumsum((x @ p.wAng) * dt)

    H = np.zeros((P, D))
    prev_x = np.zeros(P)
    prev_b_rot = np.zeros(D)
    cache_H = np.zeros((L, P, D))
    cache_b_raw = np.zeros((L, D))
    cache_mix = np.zeros((L, P))
    for t in range(L):
        mix = x[t] + p.rho * prev_x
        b_raw = p.WB @ mix                           # (D,)
        cache_b_raw[t] = b_raw
        cache_mix[t] = mix
        alpha = np.exp(-np.exp(p.ALog) * dt[t])      # (P,)
        if rotary:
            b_rot = rotate_pairs(b_raw, theta_cum[t])
            ow = np.outer(x[t], b_rot)
            prev_ow = np.outer(prev_x, prev_b_rot)
            write = dt[t] * ((1.0 - lam[t] / 2.0) * ow + (lam[t] / 2.0) * prev_ow)
            H = alpha[:, None] * H + write
            prev_b_rot = b_rot
        else:
            H = alpha[:, None] * H + dt[t] * np.outer(x[t], b_raw)
        cache_H[t] = H
        prev_x = x[t]

    xT = x[-1]
    c_raw = p.WC @ xT
    cT = rotate_pairs(c_raw, theta_cum[-1]) if rotary else c_raw
    y = H @ cT + p.Dskip * xT                        # (P,)
    logits = p.WOut @ y + p.bOut

    return {"logits": logits, "x": x, "sig_z": sig_z, "dt": dt, "lam": lam,
            "theta_cum": theta_cum, "cache_H": cache_H, "cache_b_raw": cache_b_raw,
            "cache_mix": cache_mix, "cT": cT, "c_raw": c_raw, "y": y, "xT": xT,
            "rotary": rotary}


# ---------------------------------------------------------------------------
# backward — reverse mode, verified against finite differences
# ---------------------------------------------------------------------------
def backward_single(p: Params, seq: np.ndarray, out: dict, target: int, grads: dict) -> None:
    """Reverse-mode gradient of the per-episode CE loss.

    State path per step (g = dL/dH_t, shape (P, D)):
      H_t = diag(alpha) H_{t-1} + write_t
    write paths:
      euler : write_t = dt * outer(x_t, b_t)
      rotary: write_t = dt * ((1-λ/2) outer(x_t, b_rot_t) + (λ/2) outer(x_{t-1}, b_rot_{t-1}))
    """
    logits = out["logits"]
    sm = np.exp(logits - logits.max())
    sm /= sm.sum()
    dlogits = sm.copy()
    dlogits[target] -= 1.0

    x, y, xT = out["x"], out["y"], out["xT"]
    grads["WOut"] += np.outer(dlogits, y)
    grads["bOut"] += dlogits
    dy = p.WOut.T @ dlogits                          # (P,)

    H = out["cache_H"][-1]
    dcT = H.T @ dy                                   # (D,)
    grads["Dskip"] += dy * xT
    dxT = p.Dskip * dy + p.WC.T @ rotate_pairs(dcT, -out["theta_cum"][-1]) if out["rotary"] \
        else p.Dskip * dy + p.WC.T @ dcT
    if out["rotary"]:
        # readout query was rotated: its dΘ feeds the suffix for every θ_s ≤ T
        d_theta_acc = rot_pairs_backward(dcT, out["c_raw"], out["theta_cum"][-1])
        grads["WC"] += np.outer(rotate_pairs(dcT, -out["theta_cum"][-1]), xT)
    else:
        d_theta_acc = 0.0
        grads["WC"] += np.outer(dcT, xT)

    L = seq.shape[0]
    gH = np.outer(dy, out["cT"])                     # dL/dH_L (readout)

    pending_ow = np.zeros((P, D))   # dL/d ow_t arriving from step t+1 (trapezoid)
    pending_mix = np.zeros(P)       # dL/dx_t arriving from step t+1's width-2 mix

    for t in range(L - 1, -1, -1):
        dt_t = out["dt"][t]
        x_t = x[t]
        x_prev = x[t - 1] if t > 0 else np.zeros(P)
        H_prev = out["cache_H"][t - 1] if t > 0 else np.zeros((P, D))
        mix_t = out["cache_mix"][t]
        g = gH                                       # dL/dH_t
        alpha = alpha_of(p.ALog, dt_t)               # (P,)

        ddt_t = 0.0
        dx_t = (dxT.copy() if t == L - 1 else np.zeros(P)) + pending_mix

        # -- decay path -----------------------------------------------------
        dalpha = np.einsum('pd,pd->p', g, H_prev)
        grads["ALog"] += dalpha * alpha * (-np.exp(p.ALog)) * dt_t
        ddt_t += float(np.dot(dalpha, alpha * (-np.exp(p.ALog))))
        gH = alpha[:, None] * g                      # dL/dH_{t-1} via decay

        if out["rotary"]:
            theta = out["theta_cum"][t]
            lam_t = out["lam"][t]
            b_raw = out["cache_b_raw"][t]
            b_rot = rotate_pairs(b_raw, theta)
            ow = np.outer(x_t, b_rot)
            # ow_prev carries the PREVIOUS step's rotation Θ_{t−1}, not Θ_t
            ow_prev = np.outer(x_prev, rotate_pairs(out["cache_b_raw"][t - 1],
                                                    out["theta_cum"][t - 1])
                               if t > 0 else np.zeros(D))
            # -- trapezoid write: write = dt((1-λ/2) ow + (λ/2) ow_prev) -------
            # dt_t and λ_t scale only write_t itself; the ow_t → write_{t+1}
            # coupling arrives unscaled via pending_ow and joins g_ow directly.
            blend = (1.0 - lam_t / 2.0) * ow + (lam_t / 2.0) * ow_prev
            ddt_t += float(np.einsum('pd,pd->', g, blend))
            dlam_t = dt_t * float(np.einsum('pd,pd->', g, 0.5 * (ow_prev - ow)))
            g_ow = dt_t * (1.0 - lam_t / 2.0) * g + pending_ow
            pending_ow = dt_t * (lam_t / 2.0) * g
            # -- ow = outer(x_t, b_rot) ----------------------------------------
            db_rot = g_ow.T @ x_t                    # (D,)
            dx_t += g_ow @ b_rot
            # -- b_rot = rotate_pairs(b_raw, theta) -----------------------------
            db_raw = rotate_pairs(db_rot, -theta)
            d_theta_acc += rot_pairs_backward(db_rot, b_raw, theta)
            dmix = p.WB.T @ db_raw
            # -- lambda chain ----------------------------------------------------
            zl_grad = dlam_t * lam_t * (1.0 - lam_t)
            grads["wTrap"] += zl_grad * x_t
            grads["bTrap"] += zl_grad
            dx_t += zl_grad * p.wTrap
            # -- phase suffix: θ_t enters Θ_t..Θ_{L-1} ---------------------------
            d_theta_t = d_theta_acc
            grads["wAng"] += d_theta_t * dt_t * x_t
            ddt_t += d_theta_t * float(np.dot(x_t, p.wAng))
            dx_t += d_theta_t * dt_t * p.wAng
            b_out_var = db_raw
        else:
            b_t = out["cache_b_raw"][t]
            ow = np.outer(x_t, b_t)
            ddt_t += float(np.einsum('pd,pd->', g, ow))
            g_ow = dt_t * g
            db_raw = g_ow.T @ x_t
            dx_t += g_ow @ b_t
            dmix = p.WB.T @ db_raw
            b_out_var = db_raw

        # -- width-2 mix: mix_t = x_t + ρ x_{t-1}; b_raw = WB @ mix -----------
        grads["WB"] += np.outer(b_out_var, mix_t)
        dx_t += dmix
        grads["rho"] = grads.get("rho", 0.0) + float(np.dot(dmix, x_prev))
        pending_mix = p.rho * dmix

        # -- dt chain ----------------------------------------------------------
        dz = ddt_t * out["sig_z"][t]
        grads["wDt"] += dz * x_t
        grads["bDt"] += dz
        dx_t += dz * p.wDt

        grads["E"][seq[t]] += dx_t


def alpha_of(ALog: np.ndarray, dt: float) -> np.ndarray:
    return np.exp(-np.exp(ALog) * dt)


def rot_pairs_backward(v_rot: np.ndarray, v_raw: np.ndarray, theta: float) -> float:
    """∂(v_rot . v_raw)/∂Θ summed over pairs — the local phase gradient when a
    rotated vector is dotted with a raw one."""
    total = 0.0
    for i in range(0, len(v_rot) - 1, 2):
        s, c = math.sin(theta), math.cos(theta)
        gre, gim = v_rot[i], v_rot[i + 1]
        hre, him = v_raw[i], v_raw[i + 1]
        total += gre * (-s * hre - c * him) + gim * (c * hre - s * him)
    return total


def loss_only(p: Params, seqs: np.ndarray, targets: np.ndarray) -> float:
    B = len(seqs)
    loss = 0.0
    for i in range(B):
        logits = forward_single(p, seqs[i])["logits"]
        sm = np.exp(logits - logits.max())
        sm /= sm.sum()
        loss += -math.log(max(sm[targets[i]], 1e-12))
    return loss / B


def loss_and_grads(p: Params, seqs: np.ndarray, targets: np.ndarray):
    grads: dict = {
        "E": np.zeros_like(p.E), "rho": 0.0, "wDt": np.zeros_like(p.wDt), "bDt": 0.0,
        "ALog": np.zeros_like(p.ALog), "WB": np.zeros_like(p.WB), "WC": np.zeros_like(p.WC),
        "Dskip": np.zeros_like(p.Dskip), "WOut": np.zeros_like(p.WOut), "bOut": np.zeros_like(p.bOut),
    }
    if p.wAng is not None:
        grads["wTrap"] = np.zeros_like(p.wTrap)
        grads["bTrap"] = 0.0
        grads["wAng"] = np.zeros_like(p.wAng)
    loss = 0.0
    for i in range(len(seqs)):
        out = forward_single(p, seqs[i])
        logits = out["logits"]
        sm = np.exp(logits - logits.max())
        sm /= sm.sum()
        loss += -math.log(max(sm[targets[i]], 1e-12))
        backward_single(p, seqs[i], out, int(targets[i]), grads)
    n = len(seqs)
    for k in grads:
        grads[k] = grads[k] / n
    return loss / n, grads


def check_grads(p: Params, seqs: np.ndarray, targets: np.ndarray, n_checks: int = 40,
                eps: float = 1e-5) -> float:
    _, grads = loss_and_grads(p, seqs, targets)
    rng = np.random.default_rng(123)
    worst = 0.0
    arrays = p.named_arrays()
    names = list(arrays.keys())
    checks = [(name, int(rng.integers(0, arrays[name].size))) for name in
              [names[int(rng.integers(0, len(names)))] for _ in range(n_checks)]]
    checks += [("rho", 0)]
    for name, flat_idx in checks:
        if name == "rho":
            orig = p.rho
            p.rho = orig + eps
            lp = loss_only(p, seqs, targets)
            p.rho = orig - eps
            lm = loss_only(p, seqs, targets)
            p.rho = orig
            num = (lp - lm) / (2 * eps)
            ana = grads["rho"]
        else:
            arr = arrays[name]
            i = np.unravel_index(flat_idx, arr.shape)
            orig = arr[i]
            arr[i] = orig + eps
            lp = loss_only(p, seqs, targets)
            arr[i] = orig - eps
            lm = loss_only(p, seqs, targets)
            arr[i] = orig
            num = (lp - lm) / (2 * eps)
            ana = grads[name][i]
        denom = max(abs(num), abs(ana), 1e-8)
        worst = max(worst, abs(num - ana) / denom)
    return worst


class Adam:
    def __init__(self, p: Params, lr: float):
        self.lr = lr
        scalars = ["rho", "bDt"] + (["bTrap"] if p.wTrap is not None else [])
        self.m = {k: np.zeros_like(v) for k, v in p.named_arrays().items()}
        self.v = {k: np.zeros_like(v) for k, v in p.named_arrays().items()}
        self.ms = {k: 0.0 for k in scalars}
        self.vs = {k: 0.0 for k in scalars}
        self.t = 0

    def step(self, p: Params, grads: dict) -> None:
        self.t += 1
        b1, b2, e = 0.9, 0.999, 1e-8
        for k, g in grads.items():
            if isinstance(g, float):
                self.ms[k] = b1 * self.ms[k] + (1 - b1) * g
                self.vs[k] = b2 * self.vs[k] + (1 - b2) * g * g
                mh = self.ms[k] / (1 - b1 ** self.t)
                vh = self.vs[k] / (1 - b2 ** self.t)
                if k == "rho":
                    p.rho -= self.lr * mh / (math.sqrt(vh) + e)
                elif k == "bDt":
                    p.bDt -= self.lr * mh / (math.sqrt(vh) + e)
                elif k == "bTrap":
                    p.bTrap -= self.lr * mh / (math.sqrt(vh) + e)
            else:
                self.m[k] = b1 * self.m[k] + (1 - b1) * g
                self.v[k] = b2 * self.v[k] + (1 - b2) * g * g
                mh = self.m[k] / (1 - b1 ** self.t)
                vh = self.v[k] / (1 - b2 ** self.t)
                arr = getattr(p, k)
                arr -= self.lr * mh / (np.sqrt(vh) + e)


def evaluate(p: Params, task: str, vocab: list[str], rng: np.random.Generator, n: int = EVAL_EPISODES) -> float:
    correct = 0
    for _ in range(n):
        tokens, target = gen_recall_episode(rng) if task == "recall" else gen_parity_episode(rng)
        out = forward_single(p, np.array([vocab.index(t) for t in tokens]))
        if vocab[int(np.argmax(out["logits"]))] == target:
            correct += 1
    return correct / n


def train_one(task: str, flavor: str) -> tuple[Params, dict]:
    vocab = RECALL_VOCAB if task == "recall" else PARITY_VOCAB
    rng = np.random.default_rng(SEED)
    p = init_params(rng, len(vocab), flavor, task)
    key = f"{task}-{flavor}"
    opt = Adam(p, LR_MAP.get(key, LR))
    steps = STEPS[key]
    curve = []
    print(f"\n=== {task} / {flavor} === (steps={steps}, batch={BATCH}, lr={opt.lr})")
    for step in range(1, steps + 1):
        episodes = [gen_recall_episode(rng) if task == "recall" else gen_parity_episode(rng)
                    for _ in range(BATCH)]
        seqs, targets = encode(vocab, episodes)
        loss, grads = loss_and_grads(p, seqs, targets)
        opt.step(p, grads)
        if step % CURVE_EVERY == 0 or step == 1:
            train_acc = evaluate(p, task, vocab, np.random.default_rng(SEED + 1), n=256)
            eval_acc = evaluate(p, task, vocab, np.random.default_rng(SEED + 2), n=EVAL_EPISODES)
            curve.append({"step": step, "trainAcc": round(train_acc, 4),
                          "evalAcc": round(eval_acc, 4), "loss": round(loss, 4)})
            print(f"  step {step:5d}  loss {loss:7.4f}  train {train_acc:6.3f}  eval {eval_acc:6.3f}")
    final_train = evaluate(p, task, vocab, np.random.default_rng(SEED + 1), n=1024)
    final_eval = evaluate(p, task, vocab, np.random.default_rng(SEED + 2), n=EVAL_EPISODES)
    print(f"  final: train {final_train:.3f}  eval {final_eval:.3f}")
    meta = {
        "task": task, "flavor": flavor, "p": P, "d": D, "vocab": vocab,
        "trainedSteps": steps, "trainAccuracy": round(final_train, 4),
        "evalAccuracy": round(final_eval, 4), "seed": SEED,
        "accuracyCurve": curve,
        "samples": [],
        "notes": ("Illustrative modeling on synthetic data. Single-layer toy SSM with "
                  "outer-product state (P x D key-value memory), width-2 input mix, "
                  "exponential-Euler (euler) vs trapezoidal + cumulative phase rotation "
                  "on B/C pairs (rotary). Tiny model trained from scratch; not a "
                  "benchmark of any real model."),
    }
    for _ in range(N_SAMPLES):
        tokens, target = gen_recall_episode(rng) if task == "recall" else gen_parity_episode(rng)
        seq = np.array([vocab.index(t) for t in tokens])
        pred = vocab[int(np.argmax(forward_single(p, seq)["logits"]))]
        meta["samples"].append({"tokens": tokens, "target": target, "predicted": pred})
    return p, meta


def main() -> int:
    here = os.path.dirname(os.path.abspath(__file__))
    weights_dir = os.path.abspath(os.path.join(here, "..", "public", "weights"))
    os.makedirs(weights_dir, exist_ok=True)
    print(f"train_recall.py — MambaLab toy models (illustrative modeling, seed {SEED})")
    print(f"weights dir: {weights_dir}")

    only = None
    if len(sys.argv) >= 3 and sys.argv[1] == "only":
        only = sys.argv[2]  # e.g. "parity-rotary" — retrain one model, reuse the rest

    rng = np.random.default_rng(SEED)
    if only != "parity-rotary":
        for flavor in ("euler", "rotary"):
            vocab = RECALL_VOCAB
            p = init_params(rng, len(vocab), flavor, "recall")
            eps = [gen_recall_episode(rng) for _ in range(4)]
            seqs, targets = encode(vocab, eps)
            worst = check_grads(p, seqs, targets)
            print(f"gradient check ({flavor}): worst relative error = {worst:.2e}")
            if worst > 1e-4:
                print(f"ABORT: gradient check failed for {flavor} (worst={worst:.2e} > 1e-4)")
                return 1

    results = {}
    jobs = [("recall", "euler"), ("recall", "rotary"), ("parity", "euler"), ("parity", "rotary")]
    for task, flavor in jobs:
        key = f"{task}-{flavor}"
        if only and key != only:
            continue
        p, meta = train_one(task, flavor)
        payload = {"meta": meta, "params": p.as_dict()}
        path = os.path.join(weights_dir, f"{key}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f)
        results[key] = meta
        print(f"  wrote {path} ({os.path.getsize(path)} bytes)")

    write_report(here, results)
    return 0


def write_report(here: str, fresh: dict) -> None:
    """Regenerate the training report from ALL exported weight files."""
    weights_dir = os.path.abspath(os.path.join(here, "..", "public", "weights"))
    results = {}
    for key in ("recall-euler", "recall-rotary", "parity-euler", "parity-rotary"):
        path = os.path.join(weights_dir, f"{key}.json")
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                results[key] = json.load(f)["meta"]
    results.update(fresh)
    report_path = os.path.abspath(os.path.join(here, "training-report.md"))
    lines = [
        "# MambaLab Toy-Model Training Report",
        "",
        "*Illustrative modeling on synthetic data — seed 7, P = 8 content dims, D = 8 "
        f"memory dims, Adam lr {LR}, batch {BATCH}. Tiny single-layer models trained "
        "from scratch in float64; these are not benchmarks of any real model or paper "
        "result.*",
        "",
        "| Model | Steps | Train acc | Eval acc | Takeaway |",
        "|---|---|---|---|---|",
    ]
    takeaways = {
        "recall-euler": "An outer-product state is a linear-attention memory: recall works.",
        "recall-rotary": "Trapezoid + rotation also masters recall.",
        "parity-euler": "Parity is out of reach for a monotone-decayed linear state.",
        "parity-rotary": "Relative phase carries parity natively.",
    }
    for key, meta in results.items():
        lines.append(f"| {key} | {meta['trainedSteps']} | {meta['trainAccuracy']:.3f} | "
                     f"{meta['evalAccuracy']:.3f} | {takeaways[key]} |")
    lines += ["", "## Accuracy curves", ""]
    for key, meta in results.items():
        lines.append(f"### {key}")
        lines.append("")
        lines.append("| step | train acc | eval acc | loss |")
        lines.append("|---|---|---|---|")
        for pt in meta["accuracyCurve"]:
            lines.append(f"| {pt['step']} | {pt['trainAcc']:.3f} | {pt['evalAcc']:.3f} | {pt['loss']:.3f} |")
        lines.append("")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"report: {report_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
