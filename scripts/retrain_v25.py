#!/usr/bin/env python3
"""Incremental retraining pipeline for sophia-gate DeBERTa-v3-xsmall v2.5 loop verifier.

Usage:
  # Fast startup status check (called by l_gate.sh on every launch)
  python3 retrain_v25.py --status --threshold 100

  # Interactive / automated incremental retraining
  python3 retrain_v25.py --threshold 100 [--label-mode interactive|auto|import] [--dry-run]
"""

import argparse
import gc
import json
import math
import os
import shutil
import sys
import time
import urllib.request
from datetime import datetime, timezone

BASE_DIR = os.environ.get("SOPHIA_CACHE_DIR", os.path.expanduser("~/.cache/sophia-gate"))
REPO_PUBLIC_SPLITS = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data",
    "splits_v25_public.json",
)
DEFAULT_HARD_PAIRS = os.path.join(BASE_DIR, "sophia_hard_pairs.jsonl")
DEFAULT_STATE_FILE = os.path.join(BASE_DIR, "retrain_state.json")
DEFAULT_BASE_SPLITS = os.path.join(BASE_DIR, "training", "splits_v25_base.json")
DEFAULT_STANDALONE_SPLITS = os.path.join(BASE_DIR, "training", "standalone_splits.json")
DEFAULT_LATEST_PT = os.path.join(BASE_DIR, "training", "latest_pt")
DEFAULT_LIVE_LABELED = os.path.join(BASE_DIR, "sophia_live_labeled.jsonl")
DEFAULT_IMPORT_LABELED = os.path.join(BASE_DIR, "sophia_hard_pairs_labeled.jsonl")
DEFAULT_DEPLOY_DIR = os.path.join(BASE_DIR, "models", "deberta-v3-loop-v25")
DEFAULT_BASE_MODEL = "MoritzLaurer/DeBERTa-v3-xsmall-mnli-fever-anli-ling-binary"

GOOD_REASONS = {"uncertain_band", "intervention", "high_rev_low_p"}
MAX_LEN = 512


def pair_key(rec: dict) -> str:
    sid = rec.get("session_id") or ""
    bidx = rec.get("block_idx")
    return f"{sid}:{-1 if bidx is None else bidx}"


def load_state(state_path: str) -> dict:
    if not os.path.exists(state_path):
        return {
            "last_retrain_ts": None,
            "trained_pair_count": 0,
            "trained_pair_keys": [],
            "model_version": "v2.5",
            "last_test_auc": 0.8543,
            "last_onnx_auc": 0.8395,
        }
    with open(state_path, encoding="utf-8") as f:
        return json.load(f)


def save_state(state_path: str, state: dict):
    os.makedirs(os.path.dirname(state_path), exist_ok=True)
    tmp = state_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2, ensure_ascii=False)
    os.replace(tmp, state_path)


def read_new_pairs(hard_pairs_path: str, state: dict):
    if not os.path.exists(hard_pairs_path):
        return [], 0
    trained_keys = set(state.get("trained_pair_keys") or [])
    trained_cnt = int(state.get("trained_pair_count") or 0)
    seen = set()
    new_recs = []
    total_lines = 0
    with open(hard_pairs_path, encoding="utf-8", errors="ignore") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            total_lines += 1
            if idx < trained_cnt:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            pk = pair_key(rec)
            if pk in trained_keys or pk in seen:
                continue
            seen.add(pk)
            new_recs.append(rec)
    return new_recs, total_lines


def compute_status(hard_pairs_path: str, state_path: str, threshold: int) -> dict:
    state = load_state(state_path)
    new_recs, total_lines = read_new_pairs(hard_pairs_path, state)
    n_unc = 0
    n_int = 0
    n_hr = 0
    good = []
    for r in new_recs:
        if int(r.get("len_b") or len(r.get("current_text") or "")) < 60:
            continue
        reason = str(r.get("collect_reason") or "")
        if reason in GOOD_REASONS:
            good.append(r)
            if reason == "uncertain_band":
                n_unc += 1
            elif reason == "intervention":
                n_int += 1
            elif reason == "high_rev_low_p":
                n_hr += 1
    should = 1 if len(good) >= threshold else 0
    return {
        "NEW_GOOD": len(good),
        "NEW_TOTAL": len(new_recs),
        "TOTAL_LINES": total_lines,
        "NEW_UNCERTAIN": n_unc,
        "NEW_INTERVENTION": n_int,
        "NEW_HIGHREV": n_hr,
        "THRESHOLD": threshold,
        "SHOULD_RETRAIN": should,
        "good_recs": good,
        "all_new_recs": new_recs,
        "state": state,
    }


def format_pair_v25(x: dict):
    sim = float(x.get("sim_w25", 0.0))
    sp = float(x.get("sim_prev", 0.0))
    st = int(x.get("st85_w10", 0))
    rev = int(x.get("rev82_w25", 1))
    nnr = float(x.get("nnr_w25", 0.0))
    jac = float(x.get("token_jaccard", 0.0))
    dist = int(x.get("dist", x.get("block_dist", 1)))
    cur_raw = x.get("current_text") if "current_text" in x else x.get("block_b", "")
    ma_raw = x.get("matched_text") if "matched_text" in x else x.get("block_a", "")
    p2_raw = x.get("prev2_text") or ""
    p1_raw = x.get("prev1_text") or ""
    lb = len(cur_raw)
    ma = ma_raw.replace("\n", " ")[:340]
    p2 = p2_raw.replace("\n", " ")[:180]
    p1 = p1_raw.replace("\n", " ")[:200]
    ctx = f"[sim={sim:.2f} sp={sp:.2f} st={st} rev={rev} nnr={nnr:.2f} jac={jac:.2f} dist={dist} len={lb}] [MATCHED] {ma}"
    if p2:
        ctx += f" || [PREV2] {p2}"
    if p1:
        ctx += f" || [PREV1] {p1}"
    cur = cur_raw.replace("\n", " ")[:400]
    return ctx, cur


def auto_label_rule(rec: dict, conservative: bool = False):
    p = float(rec.get("p_loop", 0.5))
    rev = int(rec.get("rev82_w25", 0))
    act = str(rec.get("action_taken") or "continue")
    imp = str(rec.get("implicit_feedback") or "")

    if conservative:
        if act != "continue" and p >= 0.80 and imp != "client_aborted":
            return 1, "auto_hi_pos"
        if act == "continue" and p <= 0.10 and rev < 6 and imp == "ok":
            return 0, "auto_hi_neg"
        return None, "needs_review"

    # Weak-supervision automatic labeling
    if imp == "client_aborted" and act != "continue":
        return 0, "weak_aborted_fp"
    if imp == "rapid_retry_after_intervention":
        return 0, "weak_retry_fp"
    if act == "safetynet_escape":
        return 1, "weak_safetynet"
    if p >= 0.75 and imp != "client_aborted":
        return 1, "weak_hi_p"
    if p <= 0.12 and rev < 6:
        return 0, "weak_lo_p"
    return None, "skip_ambig"


def label_pairs(good_recs: list, mode: str, import_path: str):
    if mode == "import":
        if not os.path.exists(import_path):
            print(f"[retrain] External label file not found: {import_path}", file=sys.stderr)
            return []
        out = []
        with open(import_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if obj.get("label") in (0, 1):
                    out.append(obj)
        print(f"[retrain] Loaded {len(out)} labeled records from {import_path}")
        return out

    labeled = []
    if mode == "auto":
        for r in good_recs:
            lbl, tag = auto_label_rule(r, conservative=False)
            if lbl is not None:
                item = dict(r)
                item["label"] = int(lbl)
                item["label_source"] = tag
                labeled.append(item)
        print(f"[retrain] Weak-supervision auto-labeling complete: {len(labeled)}/{len(good_recs)} (pos={sum(x['label'] for x in labeled)})")
        return labeled

    # Interactive semi-auto labeling
    needs_review = []
    for r in good_recs:
        lbl, tag = auto_label_rule(r, conservative=True)
        if lbl is not None:
            item = dict(r)
            item["label"] = int(lbl)
            item["label_source"] = tag
            labeled.append(item)
        else:
            needs_review.append(r)

    print(f"[retrain] Auto-labeled high-confidence pairs: {len(labeled)} / Manual review needed: {len(needs_review)}")
    for idx, r in enumerate(needs_review, 1):
        print("\n" + "-" * 72)
        print(
            f"[{idx}/{len(needs_review)}] p={r.get('p_loop', 0):.3f} | sim={r.get('sim_w25', 0):.2f} "
            f"rev={r.get('rev82_w25', 0)} nnr={r.get('nnr_w25', 0):.2f} | "
            f"action={r.get('action_taken')} | fb={r.get('implicit_feedback')}"
        )
        print(f"  [MATCHED] {(r.get('matched_text') or '').replace(chr(10), ' ')[:260]}")
        print(f"  [CURRENT] {(r.get('current_text') or '').replace(chr(10), ' ')[:300]}")
        try:
            ans = input("  Label [1=LOOP / 0=PROGRESS / s=skip / q=save and train now]: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            ans = "q"
        if ans == "q":
            break
        if ans in ("0", "1"):
            item = dict(r)
            item["label"] = int(ans)
            item["label_source"] = "manual"
            labeled.append(item)
    return labeled


def check_splash_running():
    port = os.environ.get("SOPHIA_INTERNAL_PORT", "8001")
    url = f"http://127.0.0.1:{port}/ready"
    try:
        with urllib.request.urlopen(url, timeout=1.0) as resp:
            return resp.status == 200
    except Exception:
        return False


def roc_auc_exact(y_true, y_score):
    import numpy as np
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(y_score, dtype=np.float64)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    d = pos[:, None] - neg[None, :]
    return float(((d > 0).sum() + 0.5 * (d == 0).sum()) / (len(pos) * len(neg)))


def build_standalone_splits(live_items: list, seed: int = 42):
    """Build a deterministic ~80/10/10 stratified split from labeled pairs, grouping by session_id."""
    import random
    from collections import defaultdict

    rng = random.Random(seed)
    by_sess = defaultdict(list)
    for x in live_items:
        sid = str(x.get("session_id") or "")
        key = sid if sid else f"_row_{len(by_sess)}"
        by_sess[key].append(x)

    groups = list(by_sess.values())
    if len(groups) < 10:
        # Too few distinct sessions to split cleanly by session; fall back to stratified item split
        pos = [x for x in live_items if int(x["label"]) == 1]
        neg = [x for x in live_items if int(x["label"]) == 0]
        rng.shuffle(pos)
        rng.shuffle(neg)

        def part(arr):
            n = len(arr)
            nv = max(1, int(round(n * 0.1)))
            nt = max(1, int(round(n * 0.1)))
            if nv + nt >= n:
                nv = 1
                nt = 1 if n >= 3 else 0
            return arr[nv + nt:], arr[:nv], arr[nv:nv + nt]

        ptr, pv, pte = part(pos)
        ntr, nv, nte = part(neg)
        return ptr + ntr, pv + nv, pte + nte

    # Sort sessions into positive-majority vs negative-majority buckets for stratified session split
    pos_g = [g for g in groups if sum(int(x["label"]) for x in g) * 2 >= len(g)]
    neg_g = [g for g in groups if sum(int(x["label"]) for x in g) * 2 < len(g)]
    rng.shuffle(pos_g)
    rng.shuffle(neg_g)
    train_it, val_it, test_it = [], [], []
    for bucket in (pos_g, neg_g):
        if not bucket:
            continue
        nv = max(1, int(round(len(bucket) * 0.1)))
        nt = max(1, int(round(len(bucket) * 0.1)))
        if nv + nt >= len(bucket):
            nv = 1 if len(bucket) >= 2 else 0
            nt = 1 if len(bucket) >= 3 else 0
        for g in bucket[:nv]:
            val_it.extend(g)
        for g in bucket[nv:nv + nt]:
            test_it.extend(g)
        for g in bucket[nv + nt:]:
            train_it.extend(g)
    return train_it, val_it, test_it


def run_incremental_train(
    base_splits_path,
    init_pt_dir,
    live_labeled_path,
    deploy_dir,
    state,
    state_path,
    dry_run=False,
    standalone=False,
    base_model=DEFAULT_BASE_MODEL,
    standalone_splits_path=DEFAULT_STANDALONE_SPLITS,
    min_standalone=300,
    min_class_count=60,
):
    import numpy as np
    import onnx
    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    live_by_key = {}
    live_items_anon = []
    if os.path.exists(live_labeled_path):
        with open(live_labeled_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if obj.get("label") in (0, 1):
                    pk = pair_key(obj)
                    if pk == ":-1":
                        live_items_anon.append(obj)
                    else:
                        live_by_key[pk] = obj
    live_items = live_items_anon + list(live_by_key.values())

    standalone_first_run = False
    pending_standalone_splits = None
    if standalone:
        if os.path.exists(standalone_splits_path) and os.path.exists(init_pt_dir):
            # 2nd+ standalone run: keep frozen val/test split and fine-tune incrementally without leakage
            splits = json.load(open(standalone_splits_path, encoding="utf-8"))
            val_items = splits["val"]
            test_items = splits["test"]
            used_keys = {pair_key(x) for x in (splits["train"] + val_items + test_items)}
            new_live = [x for x in live_items if pair_key(x) not in used_keys]
            if not new_live and not dry_run:
                print("[retrain] No new labeled pairs found beyond the frozen standalone split.")
                return False
            train_items = list(splits["train"]) + new_live + new_live
            epochs = 2
            lr = 1.5e-5
            model_src = init_pt_dir
            local_only = True
            print(
                f"[retrain] Standalone incremental train: base_train={len(splits['train'])} + new_live={len(new_live)}x2 -> {len(train_items)} "
                f"| frozen val={len(val_items)}, test={len(test_items)}"
            )
        else:
            # 1st standalone run: zero-base fine-tune from public HF NLI model
            n_pos = sum(1 for x in live_items if int(x["label"]) == 1)
            n_neg = sum(1 for x in live_items if int(x["label"]) == 0)
            if len(live_items) < min_standalone and not dry_run:
                print(
                    f"[retrain] First --standalone run requires at least {min_standalone} labeled pairs "
                    f"(found {len(live_items)}; 500-1,000 recommended for stable generalization)."
                )
                return False
            if (n_pos < min_class_count or n_neg < min_class_count) and not dry_run:
                print(
                    f"[retrain] First --standalone run requires at least {min_class_count} pairs per class "
                    f"(found PROGRESS={n_neg}, LOOP={n_pos})."
                )
                return False
            train_items, val_items, test_items = build_standalone_splits(live_items)
            pending_standalone_splits = {
                "train": train_items,
                "val": val_items,
                "test": test_items,
            }
            standalone_first_run = True
            epochs = 4
            lr = 3.5e-5
            model_src = base_model
            local_only = False
            print(
                f"[retrain] First standalone train: train={len(train_items)} / val={len(val_items)} / test={len(test_items)} "
                f"(PROGRESS={n_neg}, LOOP={n_pos}, base={base_model})"
            )
    else:
        if os.path.exists(base_splits_path):
            resolved_splits = base_splits_path
        elif os.path.exists(REPO_PUBLIC_SPLITS):
            resolved_splits = REPO_PUBLIC_SPLITS
            print(f"[retrain] Using bundled public base dataset: {resolved_splits}")
        else:
            print("[retrain] Could not find a base split file for incremental training.")
            print(f"          base_splits={base_splits_path}")
            print(f"          public_splits={REPO_PUBLIC_SPLITS}")
            print("          Pass --standalone to train purely from your own labeled pairs.")
            return False
        splits = json.load(open(resolved_splits, encoding="utf-8"))
        # 2x upsample real live labeled pairs; keep frozen val/test untouched
        train_items = list(splits["train"]) + live_items + live_items
        val_items = splits["val"]
        test_items = splits["test"]
        if os.path.exists(init_pt_dir):
            epochs = 2
            lr = 1.5e-5
            model_src = init_pt_dir
            local_only = True
            print(f"[retrain] Training data: base={len(splits['train'])} + live={len(live_items)}x2 -> {len(train_items)} | frozen val={len(val_items)}, test={len(test_items)}")
        else:
            # First run on public base split without an existing PyTorch checkpoint
            standalone_first_run = True
            epochs = 4
            lr = 3.5e-5
            model_src = base_model
            local_only = False
            print(
                f"[retrain] First run on public base: base={len(splits['train'])} + live={len(live_items)}x2 -> {len(train_items)} "
                f"| frozen val={len(val_items)}, test={len(test_items)} (base={base_model})"
            )

    if dry_run:
        print("[retrain] DRY_RUN=1: skipping training, ONNX export, and deployment.")
        return True

    if check_splash_running():
        print("[retrain] Warning: upstream (:8001) is running; using bs=2/grad_accum=8 with CPU OOM fallback.")

    def _load_model():
        m = AutoModelForSequenceClassification.from_pretrained(model_src, local_files_only=local_only)
        if standalone_first_run:
            # Cleanly re-initialize classifier head (0=PROGRESS, 1=LOOP) when starting from NLI base
            m.classifier = nn.Linear(m.config.hidden_size, 2)
        for p in m.deberta.embeddings.parameters():
            p.requires_grad = False
        for layer in m.deberta.encoder.layer[:4]:
            for p in layer.parameters():
                p.requires_grad = False
        return m

    tok = AutoTokenizer.from_pretrained(model_src, local_files_only=local_only)
    model = _load_model()

    class PairDS(Dataset):
        def __init__(self, items):
            self.encs = []
            for x in items:
                a, b = format_pair_v25(x)
                e = tok(a, b, truncation=True, max_length=MAX_LEN)
                e["label"] = int(x["label"])
                self.encs.append(e)
        def __len__(self): return len(self.encs)
        def __getitem__(self, i): return self.encs[i]

    pad_id = tok.pad_token_id or 0
    def collate(batch):
        ml = max(len(x["input_ids"]) for x in batch)
        ids = [x["input_ids"] + [pad_id] * (ml - len(x["input_ids"])) for x in batch]
        msk = [x["attention_mask"] + [0] * (ml - len(x["attention_mask"])) for x in batch]
        lbl = [x["label"] for x in batch]
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "attention_mask": torch.tensor(msk, dtype=torch.long),
            "labels": torch.tensor(lbl, dtype=torch.long),
        }

    def predict(mod, items, dev):
        mod.eval()
        ps = []
        with torch.no_grad():
            for i in range(0, len(items), 8):
                ch = items[i:i+8]
                ctxs, curs = zip(*(format_pair_v25(x) for x in ch))
                enc = tok(list(ctxs), list(curs), padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt")
                lg = mod(input_ids=enc["input_ids"].to(dev), attention_mask=enc["attention_mask"].to(dev)).logits
                ps.extend(float(v) for v in torch.softmax(lg, dim=-1)[:, 1].cpu().numpy())
        return ps

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    bs, gacc = 2, 8
    tr_ds = PairDS(train_items)

    def train_on(dev):
        nonlocal model
        model = model.to(dev)
        dl = DataLoader(tr_ds, batch_size=bs, shuffle=True, collate_fn=collate)
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
        crit = nn.CrossEntropyLoss(weight=torch.tensor([2.5, 1.0], dtype=torch.float32, device=dev))
        y_val = [int(x["label"]) for x in val_items]
        best_auc, best_st = -1.0, None
        for ep in range(1, epochs + 1):
            model.train()
            opt.zero_grad()
            tot_loss = 0.0
            t0 = time.perf_counter()
            for step, batch in enumerate(dl, 1):
                lg = model(input_ids=batch["input_ids"].to(dev), attention_mask=batch["attention_mask"].to(dev)).logits
                loss = crit(lg, batch["labels"].to(dev))
                if not torch.isfinite(loss).item():
                    opt.zero_grad()
                    continue
                (loss / gacc).backward()
                tot_loss += float(loss.item())
                if step % gacc == 0 or step == len(dl):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    opt.zero_grad()
            vp = predict(model, val_items, dev)
            va = roc_auc_exact(y_val, vp)
            print(f"  [{dev.type}] ep {ep}/{epochs} ({time.perf_counter()-t0:.1f}s) loss={tot_loss/max(1,len(dl)):.4f} val_AUC={va:.4f}", flush=True)
            if va > best_auc:
                best_auc = va
                best_st = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(best_st)
        return best_auc

    try:
        train_on(device)
    except RuntimeError as e:
        if device.type == "mps" and "out of memory" in str(e).lower():
            print("[retrain] MPS OOM detected; falling back to CPU.")
            gc.collect()
            torch.mps.empty_cache()
            model = _load_model()
            device = torch.device("cpu")
            train_on(device)
        else:
            raise

    model = model.to("cpu").eval()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()

    y_test = [int(x["label"]) for x in test_items]
    pt_probs = predict(model, test_items, torch.device("cpu"))
    pt_auc = roc_auc_exact(y_test, pt_probs)
    print(f"[retrain] Candidate PyTorch Test AUC={pt_auc:.4f}")

    # Export ONNX FP32 -> dynamic INT8 (full)
    stage_dir = os.path.join(BASE_DIR, "training", "candidate_export")
    os.makedirs(stage_dir, exist_ok=True)
    fp32_path = os.path.join(stage_dir, "model_fp32.onnx")
    int8_path = os.path.join(stage_dir, "model.onnx")

    class Wrapper(torch.nn.Module):
        def __init__(self, m): super().__init__(); self.m = m
        def forward(self, input_ids, attention_mask):
            return self.m(input_ids=input_ids, attention_mask=attention_mask).logits

    enc0 = tok(*format_pair_v25(test_items[0]), truncation=True, max_length=MAX_LEN, return_tensors="pt")
    wrapper = Wrapper(model).eval()
    exported = False
    for opset in (14, 17):
        try:
            torch.onnx.export(
                wrapper,
                (enc0["input_ids"], enc0["attention_mask"]),
                fp32_path,
                input_names=["input_ids", "attention_mask"],
                output_names=["logits"],
                dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "attention_mask": {0: "batch", 1: "seq"}, "logits": {0: "batch"}},
                opset_version=opset,
                dynamo=False,
            )
            exported = True
            break
        except Exception as e:
            print(f"[retrain] opset {opset} failed: {e}")
    if not exported:
        raise RuntimeError("ONNX export failed")
    onnx.checker.check_model(onnx.load(fp32_path))
    quantize_dynamic(fp32_path, int8_path, weight_type=QuantType.QUInt8)

    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(int8_path, sess_options=so, providers=["CPUExecutionProvider"])
    in_names = [i.name for i in sess.get_inputs()]
    onnx_probs = []
    lat_ms = []
    for i, x in enumerate(test_items):
        enc = tok(*format_pair_v25(x), truncation=True, max_length=MAX_LEN, return_tensors="np")
        feed = {"input_ids": enc["input_ids"].astype(np.int64), "attention_mask": enc["attention_mask"].astype(np.int64)}
        if "token_type_ids" in in_names:
            feed["token_type_ids"] = np.zeros_like(feed["input_ids"])
        t0 = time.perf_counter()
        lg = sess.run(None, feed)[0][0]
        dt = (time.perf_counter() - t0) * 1000.0
        if 5 <= i < 45:
            lat_ms.append(dt)
        m = max(lg[0], lg[1])
        onnx_probs.append(float(np.exp(lg[1] - m) / (np.exp(lg[0] - m) + np.exp(lg[1] - m))))

    onnx_auc = roc_auc_exact(y_test, onnx_probs)
    med_ms = float(np.median(lat_ms)) if lat_ms else 0.0
    if standalone_first_run:
        min_auc = 0.70 if standalone else 0.78
        print(f"[retrain] Candidate ONNX INT8 Test AUC={onnx_auc:.4f} (min >={min_auc:.2f}) | CPU4T med={med_ms:.2f}ms")
        if onnx_auc < min_auc or med_ms > 65.0:
            print(f"[retrain] Initial threshold check failed; keeping existing model (AUC <{min_auc:.2f} or latency >65ms).")
            return False
    else:
        prev_onnx_auc = float(state.get("last_onnx_auc", 0.8395))
        print(f"[retrain] Candidate ONNX INT8 Test AUC={onnx_auc:.4f} (prev {prev_onnx_auc:.4f}) | CPU4T med={med_ms:.2f}ms")
        if onnx_auc < prev_onnx_auc - 0.005 or med_ms > 65.0:
            print("[retrain] Regression guard failed; keeping existing model (AUC drop >0.005 or latency >65ms).")
            return False

    # Backup existing model and deploy atomically
    prev_dir = deploy_dir + ".prev"
    if os.path.exists(prev_dir):
        shutil.rmtree(prev_dir)
    if os.path.exists(deploy_dir):
        shutil.copytree(deploy_dir, prev_dir)
    os.makedirs(deploy_dir, exist_ok=True)
    os.makedirs(init_pt_dir, exist_ok=True)
    shutil.copy2(int8_path, os.path.join(deploy_dir, "model.onnx"))
    model.save_pretrained(init_pt_dir)
    tok.save_pretrained(init_pt_dir)
    if pending_standalone_splits is not None:
        os.makedirs(os.path.dirname(standalone_splits_path), exist_ok=True)
        with open(standalone_splits_path, "w", encoding="utf-8") as f:
            json.dump(pending_standalone_splits, f, ensure_ascii=False)
        print(f"[retrain] Saved frozen standalone split: {standalone_splits_path} (future runs use incremental mode)")
    for fn in ("tokenizer.json", "config.json"):
        src = os.path.join(init_pt_dir, fn)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(deploy_dir, fn))
    meta = {
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "pt_test_auc": round(pt_auc, 4),
        "onnx_test_auc": round(onnx_auc, 4),
        "cpu4t_med_ms": round(med_ms, 2),
        "live_labeled_total": len(live_items),
    }
    with open(os.path.join(deploy_dir, "export_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"[retrain] Deployed to {deploy_dir} (previous backup: {prev_dir})")
    state["last_test_auc"] = round(pt_auc, 4)
    state["last_onnx_auc"] = round(onnx_auc, 4)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--hard-pairs", default=DEFAULT_HARD_PAIRS)
    ap.add_argument("--state-file", default=DEFAULT_STATE_FILE)
    ap.add_argument("--base-splits", default=DEFAULT_BASE_SPLITS)
    ap.add_argument("--init-pt", default=DEFAULT_LATEST_PT)
    ap.add_argument("--live-labeled", default=DEFAULT_LIVE_LABELED)
    ap.add_argument("--import-path", default=DEFAULT_IMPORT_LABELED)
    ap.add_argument("--deploy-dir", default=DEFAULT_DEPLOY_DIR)
    ap.add_argument("--threshold", type=int, default=100)
    ap.add_argument("--label-mode", choices=["interactive", "auto", "import"], default=None)
    ap.add_argument("--standalone", action="store_true", help="Train from public HF base using only your collected labeled pairs (no private base split needed); subsequent runs automatically switch to leak-free incremental fine-tuning")
    ap.add_argument("--standalone-splits", default=DEFAULT_STANDALONE_SPLITS, help="Frozen split file saved after the first --standalone run")
    ap.add_argument("--min-standalone", type=int, default=300, help="Minimum total labeled pairs required for the first --standalone run")
    ap.add_argument("--min-class-count", type=int, default=60, help="Minimum labeled pairs per class (PROGRESS/LOOP) for the first --standalone run")
    ap.add_argument("--base-model", default=DEFAULT_BASE_MODEL, help="Hugging Face base model ID for --standalone training")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--mark-done", action="store_true")
    args = ap.parse_args()

    st = compute_status(args.hard_pairs, args.state_file, args.threshold)
    if args.status:
        print(
            f"NEW_GOOD={st['NEW_GOOD']} NEW_TOTAL={st['NEW_TOTAL']} "
            f"NEW_UNCERTAIN={st['NEW_UNCERTAIN']} NEW_INTERVENTION={st['NEW_INTERVENTION']} "
            f"NEW_HIGHREV={st['NEW_HIGHREV']} THRESHOLD={st['THRESHOLD']} "
            f"SHOULD_RETRAIN={st['SHOULD_RETRAIN']}"
        )
        return

    print("===========================================================")
    print(" sophia-gate DeBERTa-v3 loop verifier retraining")
    print(f" New candidate pairs: {st['NEW_GOOD']} (threshold {st['THRESHOLD']}) | uncertain={st['NEW_UNCERTAIN']} intervention={st['NEW_INTERVENTION']} high_rev={st['NEW_HIGHREV']}")
    print("===========================================================")

    if st["NEW_GOOD"] == 0 and not args.mark_done and not args.dry_run:
        print("[retrain] No new candidate pairs available yet.")
        return

    state = st["state"]
    if args.mark_done:
        keys = set(state.get("trained_pair_keys") or [])
        for r in st["all_new_recs"]:
            keys.add(pair_key(r))
        state["trained_pair_keys"] = sorted(keys)[-5000:]
        state["trained_pair_count"] = st["TOTAL_LINES"]
        state["last_retrain_ts"] = datetime.now(timezone.utc).isoformat()
        save_state(args.state_file, state)
        print(f"[retrain] State updated (trained_pair_count={state['trained_pair_count']})")
        return

    mode = args.label_mode
    if mode is None:
        print("  1) Semi-auto labeling (recommended: auto high-confidence, review borderline)")
        print("  2) Weak-supervision auto-labeling (unattended rule-based)")
        print("  3) Import external labeled file (sophia_hard_pairs_labeled.jsonl)")
        print("  q) Cancel")
        choice = input("Choice [1/2/3/q, default 1]: ").strip().lower()
        if choice == "q":
            print("[retrain] Cancelled.")
            return
        mode = {"2": "auto", "3": "import"}.get(choice, "interactive")

    labeled = label_pairs(st["good_recs"], mode, args.import_path)
    if not labeled and not args.dry_run:
        print("[retrain] No labeled pairs available; aborting.")
        return

    if not args.dry_run and labeled:
        os.makedirs(os.path.dirname(args.live_labeled), exist_ok=True)
        existing_keys = set()
        if os.path.exists(args.live_labeled):
            with open(args.live_labeled, encoding="utf-8") as ef:
                for line in ef:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        existing_keys.add(pair_key(json.loads(line)))
                    except Exception:
                        continue
        appended = 0
        with open(args.live_labeled, "a", encoding="utf-8") as f:
            for item in labeled:
                pk = pair_key(item)
                if pk != ":-1" and pk in existing_keys:
                    continue
                if pk != ":-1":
                    existing_keys.add(pk)
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
                appended += 1
        print(f"[retrain] Appended {appended} new deduplicated records to {args.live_labeled} (skipped {len(labeled) - appended} duplicates)")

    ok = run_incremental_train(
        args.base_splits, args.init_pt, args.live_labeled,
        args.deploy_dir, state, args.state_file,
        dry_run=args.dry_run,
        standalone=args.standalone,
        base_model=args.base_model,
        standalone_splits_path=args.standalone_splits,
        min_standalone=args.min_standalone,
        min_class_count=args.min_class_count,
    )
    if ok and not args.dry_run:
        keys = set(state.get("trained_pair_keys") or [])
        for r in st["all_new_recs"]:
            keys.add(pair_key(r))
        state["trained_pair_keys"] = sorted(keys)[-5000:]
        state["trained_pair_count"] = st["TOTAL_LINES"]
        state["last_retrain_ts"] = datetime.now(timezone.utc).isoformat()
        save_state(args.state_file, state)
        print(f"[retrain] Done. Updated retrain_state.json (trained_pair_count={state['trained_pair_count']}).")
    elif not ok:
        print("[retrain] Model was not deployed; retrain_state.json left unchanged.")


if __name__ == "__main__":
    main()
