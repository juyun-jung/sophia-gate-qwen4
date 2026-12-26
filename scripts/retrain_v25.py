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
DEFAULT_HARD_PAIRS = os.path.join(BASE_DIR, "sophia_hard_pairs.jsonl")
DEFAULT_STATE_FILE = os.path.join(BASE_DIR, "retrain_state.json")
DEFAULT_BASE_SPLITS = os.path.join(BASE_DIR, "training", "splits_v25_base.json")
DEFAULT_LATEST_PT = os.path.join(BASE_DIR, "training", "latest_pt")
DEFAULT_LIVE_LABELED = os.path.join(BASE_DIR, "sophia_live_labeled.jsonl")
DEFAULT_IMPORT_LABELED = os.path.join(BASE_DIR, "sophia_hard_pairs_labeled.jsonl")
DEFAULT_DEPLOY_DIR = os.path.join(BASE_DIR, "models", "deberta-v3-loop-v25")

GOOD_REASONS = {"uncertain_band", "intervention", "high_rev_low_p"}
MAX_LEN = 512


def pair_key(rec: dict) -> str:
    return f"{rec.get('session_id', '')}:{rec.get('block_idx', -1)}"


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
            print(f"[retrain] 외부 라벨 파일이 없습니다: {import_path}", file=sys.stderr)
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
        print(f"[retrain] 외부 라벨 파일에서 {len(out)}건 로드: {import_path}")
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
        print(f"[retrain] 약지도 자동 라벨링 완료: {len(labeled)}/{len(good_recs)}건 (pos={sum(x['label'] for x in labeled)})")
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

    print(f"[retrain] 고확신 자동 라벨링: {len(labeled)}건 / 수동 검토 대상: {len(needs_review)}건")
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
            ans = input("  판정 [1=루프 / 0=정상 / s=건너뛰기 / q=여기까지 저장 후 학습]: ").strip().lower()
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


def run_incremental_train(base_splits_path, init_pt_dir, live_labeled_path, deploy_dir, state, state_path, dry_run=False):
    import numpy as np
    import onnx
    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    splits = json.load(open(base_splits_path, encoding="utf-8"))
    live_items = []
    if os.path.exists(live_labeled_path):
        with open(live_labeled_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if obj.get("label") in (0, 1):
                    live_items.append(obj)

    # 2x upsample real live labeled pairs; keep frozen val/test untouched
    train_items = list(splits["train"]) + live_items + live_items
    val_items = splits["val"]
    test_items = splits["test"]
    print(f"[retrain] 학습 데이터: base={len(splits['train'])} + live={len(live_items)}×2 -> {len(train_items)} | 동결 val={len(val_items)}, test={len(test_items)}")

    if dry_run:
        print("[retrain] DRY_RUN=1: 실제 학습/ONNX 변환/배포는 건너뜁니다.")
        return True

    if check_splash_running():
        print("[retrain] 경고: Splash(:8001)가 실행 중입니다. 메모리 여유를 위해 bs=2/grad_accum=8 및 OOM 시 CPU 폴백을 사용합니다.")

    tok = AutoTokenizer.from_pretrained(init_pt_dir, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(init_pt_dir, local_files_only=True)

    # Freeze embeddings + bottom 4 layers (top 8 trainable, matching v25_xs_top8)
    for p in model.deberta.embeddings.parameters():
        p.requires_grad = False
    for layer in model.deberta.encoder.layer[:4]:
        for p in layer.parameters():
            p.requires_grad = False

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
    epochs = 2
    lr = 1.5e-5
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
            print("[retrain] MPS OOM -> CPU로 자동 폴백해 학습합니다.")
            gc.collect()
            torch.mps.empty_cache()
            model = AutoModelForSequenceClassification.from_pretrained(init_pt_dir, local_files_only=True)
            for p in model.deberta.embeddings.parameters():
                p.requires_grad = False
            for layer in model.deberta.encoder.layer[:4]:
                for p in layer.parameters():
                    p.requires_grad = False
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
    print(f"[retrain] 후보 PyTorch Test AUC={pt_auc:.4f}")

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
    prev_onnx_auc = float(state.get("last_onnx_auc", 0.8395))
    print(f"[retrain] 후보 ONNX INT8 Test AUC={onnx_auc:.4f} (기존 {prev_onnx_auc:.4f}) | CPU4T med={med_ms:.2f}ms")

    if onnx_auc < prev_onnx_auc - 0.005 or med_ms > 65.0:
        print("[retrain] 회귀 가드 미통과! 기존 배포 모델을 유지합니다. (AUC 하락 >0.005 또는 지연 >65ms)")
        return False

    # Backup existing model and deploy atomically
    prev_dir = deploy_dir + ".prev"
    if os.path.exists(prev_dir):
        shutil.rmtree(prev_dir)
    if os.path.exists(deploy_dir):
        shutil.copytree(deploy_dir, prev_dir)
    os.makedirs(deploy_dir, exist_ok=True)
    shutil.copy2(int8_path, os.path.join(deploy_dir, "model.onnx"))
    model.save_pretrained(init_pt_dir)
    tok.save_pretrained(init_pt_dir)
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
    print(f"[retrain] 배포 완료! {deploy_dir} (기존 백업: {prev_dir})")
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
    print(" sophia-gate DeBERTa-v3 v2.5 증분 재학습")
    print(f" 신규 양질 사례: {st['NEW_GOOD']}건 (임계치 {st['THRESHOLD']}건) | 불확실={st['NEW_UNCERTAIN']} 개입={st['NEW_INTERVENTION']} 고재방문={st['NEW_HIGHREV']}")
    print("===========================================================")

    if st["NEW_GOOD"] == 0 and not args.mark_done and not args.dry_run:
        print("[retrain] 아직 새로 수집된 양질 사례가 없습니다.")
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
        print(f"[retrain] 상태 갱신 완료 (trained_pair_count={state['trained_pair_count']})")
        return

    mode = args.label_mode
    if mode is None:
        print("  1) 반자동 라벨링 (추천 · 고확신 자동 + 애매한 건만 확인)")
        print("  2) 약지도 자동 라벨링 (무인 · 암묵 피드백 + 마진 규칙)")
        print("  3) 외부 라벨 파일 병합 (sophia_hard_pairs_labeled.jsonl)")
        print("  q) 취소")
        choice = input("선택 [1/2/3/q, 기본 1]: ").strip().lower()
        if choice == "q":
            print("[retrain] 취소했습니다. 다음 실행 시에도 재학습 안내가 계속 표시됩니다.")
            return
        mode = {"2": "auto", "3": "import"}.get(choice, "interactive")

    labeled = label_pairs(st["good_recs"], mode, args.import_path)
    if not labeled and not args.dry_run:
        print("[retrain] 라벨링된 신규 사례가 없어 재학습을 중단합니다.")
        return

    if not args.dry_run:
        os.makedirs(os.path.dirname(args.live_labeled), exist_ok=True)
        with open(args.live_labeled, "a", encoding="utf-8") as f:
            for item in labeled:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

    ok = run_incremental_train(
        args.base_splits, args.init_pt, args.live_labeled,
        args.deploy_dir, state, args.state_file, dry_run=args.dry_run,
    )
    if ok and not args.dry_run:
        keys = set(state.get("trained_pair_keys") or [])
        for r in st["all_new_recs"]:
            keys.add(pair_key(r))
        state["trained_pair_keys"] = sorted(keys)[-5000:]
        state["trained_pair_count"] = st["TOTAL_LINES"]
        state["last_retrain_ts"] = datetime.now(timezone.utc).isoformat()
        save_state(args.state_file, state)
        print(f"[retrain] 완료! retrain_state.json 갱신됨 (trained_pair_count={state['trained_pair_count']}).")
    elif not ok:
        print("[retrain] 재학습이 배포되지 않아 retrain_state.json은 갱신하지 않았습니다.")


if __name__ == "__main__":
    main()
