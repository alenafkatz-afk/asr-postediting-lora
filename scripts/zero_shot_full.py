# zero_shot_full.py — полный zero-shot через Ollama
# 785 детектор + 292 генератор, с прогрессом и промежуточным сохранением.

import json, re, time, requests
from pathlib import Path
from collections import Counter

BASE = Path(r"C:\Users\alena\HSE\LoRA_experiment")
DATA = BASE / "data"
RESULTS = BASE / "results"
RESULTS.mkdir(exist_ok=True)

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "qwen2.5:7b-32k"

SAVE_EVERY_DET = 50
SAVE_EVERY_GEN = 20

def ollama_generate(prompt, model=MODEL, timeout=180):
    r = requests.post(
        OLLAMA_URL,
        json={"model": model, "prompt": prompt, "stream": False,
              "options": {"temperature": 0.0, "num_predict": 256}},
        timeout=timeout,
    )
    r.raise_for_status()
    return r.json().get("response", "").strip()

def parse_yes_no(text):
    t = text.upper()
    has_da = "ДА" in t
    has_net = "НЕТ" in t
    if has_da and not has_net:
        return "ДА"
    if has_net and not has_da:
        return "НЕТ"
    if has_da and has_net:
        return "ДА" if t.index("ДА") < t.index("НЕТ") else "НЕТ"
    return None

def clean_generation(resp):
    t = resp.strip()
    if ":" in t[:80]:
        t = t.split(":", 1)[1].strip()
    t = t.strip().strip('"').strip("«»").strip("'").strip()
    m = re.search(r'[«"]([^»"]+)[»"]', t)
    if m:
        t = m.group(1).strip()
    t = re.sub(r'\s+', ' ', t).strip()
    return t

def normalize(text):
    text = text.lower().replace("ё", "е")
    text = re.sub(r"[^\w\s]", " ", text)
    return text.split()

def wer(ref, hyp):
    ref_w, hyp_w = normalize(ref), normalize(hyp)
    if not ref_w:
        return 0.0 if not hyp_w else 1.0
    n, m = len(ref_w), len(hyp_w)
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, m + 1):
            cur = dp[j]
            cost = 0 if ref_w[i-1] == hyp_w[j-1] else 1
            dp[j] = min(dp[j] + 1, dp[j-1] + 1, prev + cost)
            prev = cur
    return dp[m] / n

def exact_match(ref, hyp):
    return normalize(ref) == normalize(hyp)

def save_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

# ---------- ДЕТЕКТОР ----------
det = json.loads((DATA / "dataset_detector.json").read_text(encoding="utf-8"))
det_test = det["test"]
print(f"\n=== ДЕТЕКТОР: {len(det_test)} примеров ===")

det_path = RESULTS / "zero_shot_full_detector.json"
# если есть сохранённое — продолжим
det_preds = json.loads(det_path.read_text(encoding="utf-8")) if det_path.exists() else []
start_idx = len(det_preds)
print(f"  уже обработано: {start_idx}")

for i in range(start_idx, len(det_test)):
    ex = det_test[i]
    t0 = time.time()
    resp = ollama_generate(ex["instruction"])
    pred = parse_yes_no(resp)
    gold = ex["output"]
    det_preds.append({
        "i": i, "file": ex.get("file"), "type": ex.get("type"),
        "gold": gold, "pred": pred, "ok": (pred == gold),
        "raw_response": resp,
    })
    if (i + 1) % SAVE_EVERY_DET == 0 or i == len(det_test) - 1:
        save_json(det_path, det_preds)
        done = i + 1
        acc = sum(p["ok"] for p in det_preds) / len(det_preds)
        print(f"  {done}/{len(det_test)} | acc={acc:.3f} | {time.time()-t0:.1f}s")

# метрики детектора
tp = sum(1 for p in det_preds if p["gold"] == "ДА" and p["pred"] == "ДА")
fp = sum(1 for p in det_preds if p["gold"] == "НЕТ" and p["pred"] == "ДА")
fn = sum(1 for p in det_preds if p["gold"] == "ДА" and p["pred"] != "ДА")
tn = sum(1 for p in det_preds if p["gold"] == "НЕТ" and p["pred"] != "ДА")
acc = sum(p["ok"] for p in det_preds) / len(det_preds)
prec = tp / (tp + fp) if (tp + fp) else 0.0
rec = tp / (tp + fn) if (tp + fn) else 0.0
f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
unparsed = sum(1 for p in det_preds if p["pred"] is None)

det_metrics = {
    "n": len(det_preds), "accuracy": acc,
    "precision": prec, "recall": rec, "f1": f1,
    "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    "unparsed": unparsed,
}
save_json(RESULTS / "zero_shot_full_detector_metrics.json", det_metrics)
print(f"\n  ИТОГО детектор: acc={acc:.3f} P={prec:.3f} R={rec:.3f} F1={f1:.3f} unparsed={unparsed}")

# ---------- ГЕНЕРАТОР ----------
gen = json.loads((DATA / "dataset_generator.json").read_text(encoding="utf-8"))
gen_test = gen["test"]
print(f"\n=== ГЕНЕРАТОР: {len(gen_test)} примеров ===")

gen_path = RESULTS / "zero_shot_full_generator.json"
gen_preds = json.loads(gen_path.read_text(encoding="utf-8")) if gen_path.exists() else []
start_idx = len(gen_preds)
print(f"  уже обработано: {start_idx}")

for i in range(start_idx, len(gen_test)):
    ex = gen_test[i]
    t0 = time.time()
    resp = ollama_generate(ex["instruction"], timeout=180)
    clean = clean_generation(resp)
    w = wer(ex["output"], clean)
    em = exact_match(ex["output"], clean)
    gen_preds.append({
        "i": i, "file": ex.get("file"), "type": ex.get("type"),
        "gold": ex["output"], "pred": clean, "raw_response": resp,
        "wer": w, "exact_match": em,
    })
    if (i + 1) % SAVE_EVERY_GEN == 0 or i == len(gen_test) - 1:
        save_json(gen_path, gen_preds)
        done = i + 1
        avg_wer = sum(p["wer"] for p in gen_preds) / len(gen_preds)
        em_rate = sum(p["exact_match"] for p in gen_preds) / len(gen_preds)
        print(f"  {done}/{len(gen_test)} | avgWER={avg_wer:.3f} EM={em_rate:.3f} | {time.time()-t0:.1f}s")

avg_wer = sum(p["wer"] for p in gen_preds) / len(gen_preds)
em_rate = sum(p["exact_match"] for p in gen_preds) / len(gen_preds)
gen_metrics = {"n": len(gen_preds), "avg_wer": avg_wer, "exact_match_rate": em_rate}
save_json(RESULTS / "zero_shot_full_generator_metrics.json", gen_metrics)
print(f"\n  ИТОГО генератор: avgWER={avg_wer:.3f} EM={em_rate:.3f}")

print("\nГотово.")