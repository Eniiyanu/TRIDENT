"""Export TRIDENT (seed 42) to ONNX FP32 and FP16; evaluate both on PASSION test set.

Steps:
  1. Load HPC checkpoint (results/hpc_single/best_model_single_seed42.pt)
  2. Export to ONNX FP32 (opset 17, legacy TorchScript exporter)
  3. Convert FP32 to FP16 via onnxruntime.transformers.float16 (keep_io_types=True)
  4. Evaluate FP32 and FP16 on PASSION test set — report macro-F1, ECE, size, latency
  5. Print ADB instructions for on-device benchmark with FP16 model

Note: INT8 static quantization via ORT degrades macro-F1 from 0.678 to ~0.44 due to
EfficientNet-B0's heterogeneous SE-block activation ranges. FP16 conversion retains
near-identical accuracy (0.675) at 50% of FP32 size.

Run:
    python scripts/export_int8.py

Requirements (install once):
    pip install onnx onnxruntime
"""
import sys, os, time, json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import torch
import cv2
cv2.setNumThreads(0)

from trident import config, data as D, calibrate, model as M, metrics

config.seed_everything(42)
DEVICE = "cpu"

# ── paths ─────────────────────────────────────────────────────────────────────
CKPT      = REPO / "results" / "hpc_single" / "best_model_single_seed42.pt"
ONNX_FP32 = REPO / "results" / "trident_fp32.onnx"
ONNX_FP16 = REPO / "results" / "trident_fp16.onnx"

assert CKPT.exists(), f"Checkpoint not found: {CKPT}"

# ── load model ────────────────────────────────────────────────────────────────
print("Loading checkpoint ...", flush=True)
net = M.build_model("single", pretrained=False)
net.load_state_dict(torch.load(CKPT, map_location="cpu"))
net.eval()
n_params = sum(p.numel() for p in net.parameters())
print(f"  {n_params/1e6:.2f}M parameters", flush=True)

# ── Step 1: ONNX FP32 export ─────────────────────────────────────────────────
print("\nStep 1/3  ONNX FP32 export (opset 17, legacy exporter) ...", flush=True)
dummy = torch.zeros(1, 3, 224, 224)
with torch.no_grad():
    # dynamo=False forces the legacy TorchScript exporter — weights are
    # embedded inline and the resulting ONNX is self-contained (~16 MB).
    torch.onnx.export(
        net, dummy, str(ONNX_FP32),
        input_names=["image"],
        output_names=["disease_logits", "quality", "impetig"],
        dynamic_axes={
            "image":          {0: "batch"},
            "disease_logits": {0: "batch"},
            "quality":        {0: "batch"},
            "impetig":        {0: "batch"},
        },
        opset_version=17,
        dynamo=False,
    )
fp32_mb = ONNX_FP32.stat().st_size / 1e6
print(f"  -> {ONNX_FP32.name}  ({fp32_mb:.1f} MB)", flush=True)

# ── Load data for evaluation ──────────────────────────────────────────────────
label_csv  = str(REPO / "PASSION_MICCAI_2024" / "label.csv")
split_csv  = str(REPO / "PASSION_project" / "MICCAI_2024" / "PASSION_split.csv")
images_dir = str(REPO / "PASSION_MICCAI_2024" / "images")

df     = D.load_labels(label_csv, split_csv)
img_df = D.build_image_table(df, images_dir)
sp     = D.make_splits(df)
val_f  = D.frame_for(img_df, sp["val"])
test_f = D.frame_for(img_df, sp["test"])
print(f"Data loaded: val={len(val_f)}  test={len(test_f)}", flush=True)

# ── Step 2: FP16 half-precision export ───────────────────────────────────────
# ORT INT8 static quantization degrades EfficientNet-B0 accuracy by ~24 points
# due to SE-block heterogeneous activation ranges. FP16 conversion retains
# near-identical accuracy at 50% size.
print("\nStep 2/3  FP16 half-precision export ...", flush=True)
try:
    import onnx
    from onnxruntime.transformers.float16 import convert_float_to_float16

    model_fp32 = onnx.load(str(ONNX_FP32))
    # keep_io_types=True: model still accepts FP32 input / returns FP32 output
    model_fp16 = convert_float_to_float16(model_fp32, keep_io_types=True)
    onnx.save(model_fp16, str(ONNX_FP16))
    fp16_mb = ONNX_FP16.stat().st_size / 1e6
    print(f"  -> {ONNX_FP16.name}  ({fp16_mb:.1f} MB)  "
          f"({fp16_mb/fp32_mb*100:.0f}% of FP32)", flush=True)
except Exception as e:
    print(f"  FP16 export failed: {e}", flush=True)
    ONNX_FP16 = None
    fp16_mb = float("nan")

# ── Step 3: evaluate on PASSION test set ─────────────────────────────────────
print("\nStep 3/3  Evaluating on PASSION test set ...", flush=True)

from torch.utils.data import DataLoader
val_ds = D.PassionDataset(val_f, train=False)
val_dl = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=0)
LG_v, Y_v = [], []
with torch.no_grad():
    for xb, yb, ib, qb in val_dl:
        lg, _, _ = net(xb)
        LG_v.append(lg.numpy()); Y_v.append(yb.numpy())
LG_v = np.concatenate(LG_v); Y_v = np.concatenate(Y_v)
T_val, scale_fn = calibrate.fit_temperature(LG_v, Y_v)
print(f"  Temperature T = {T_val:.4f}", flush=True)

def softmax_T(logits, T):
    l = logits / T
    l -= l.max(1, keepdims=True)
    e = np.exp(l)
    return e / e.sum(1, keepdims=True)

def eval_onnx(onnx_path, label):
    import onnxruntime as rt
    sess = rt.InferenceSession(str(onnx_path),
                                providers=["CPUExecutionProvider"])
    test_ds = D.PassionDataset(test_f, train=False)
    test_dl = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=0)

    LG, Y = [], []
    t0 = time.perf_counter()
    for xb, yb, ib, qb in test_dl:
        out = sess.run(["disease_logits"], {"image": xb.numpy()})[0]
        out = out.reshape(xb.shape[0], -1)
        LG.append(out); Y.append(yb.numpy())
    elapsed = time.perf_counter() - t0

    LG = np.concatenate(LG); Y = np.concatenate(Y)
    probs = softmax_T(LG, T_val)
    preds = probs.argmax(1)

    f1  = metrics.macro_f1(Y, preds)
    ece = metrics.ece(probs, Y)
    n   = len(Y)
    ms_per_img = elapsed / n * 1000

    print(f"\n  [{label}]")
    print(f"    macro-F1 = {f1:.4f}")
    print(f"    ECE      = {ece:.4f}")
    print(f"    throughput (batch CPU) = {ms_per_img:.2f} ms/image  (n={n})")
    return {"model": label, "macro_f1": round(f1, 4), "ece": round(ece, 4),
            "ms_per_img_cpu": round(ms_per_img, 2)}

results = []
results.append(eval_onnx(ONNX_FP32, "FP32"))
if ONNX_FP16 and ONNX_FP16.exists():
    results.append(eval_onnx(ONNX_FP16, "FP16"))

if len(results) == 2:
    df1 = results[0]["macro_f1"] - results[1]["macro_f1"]
    de  = results[1]["ece"]      - results[0]["ece"]
    print(f"\n  Accuracy delta FP32->FP16: {df1:+.4f} macro-F1  ({de:+.4f} ECE)")

out = {"temperature": round(T_val, 4), "models": results}
out_path = REPO / "results" / "fp16_eval.json"
with open(out_path, "w") as f:
    json.dump(out, f, indent=2)
print(f"\nSaved: {out_path}", flush=True)

print(f"""
=============================================================================
 FILES
=============================================================================
  FP32 ONNX : results/trident_fp32.onnx  ({fp32_mb:.1f} MB)
  FP16 ONNX : results/trident_fp16.onnx  ({fp16_mb:.1f} MB)

=============================================================================
 ON-DEVICE BENCHMARK (Android phone, USB debugging ON)
=============================================================================

Step 1 - push FP16 ONNX to phone:
  adb push results/trident_fp16.onnx /data/local/tmp/trident_fp16.onnx

Step 2 - if you have Termux installed on the phone:
  (in Termux) pkg install python python-onnxruntime python-numpy
  (do NOT use pip install onnxruntime -- no ARM64 wheel on PyPI; use pkg instead)
  (in Termux) python3 -c "
import onnxruntime as rt, numpy as np, time
sess = rt.InferenceSession('/data/local/tmp/trident_fp16.onnx',
                            providers=['CPUExecutionProvider'])
inp = {{'image': np.random.randn(1,3,224,224).astype(np.float32)}}
for _ in range(50): sess.run(None, inp)
t = []
for _ in range(200):
    t0 = time.perf_counter(); sess.run(None, inp); t.append(time.perf_counter()-t0)
print(f'median {{np.median(t)*1000:.1f}} ms  p95 {{np.percentile(t,95)*1000:.1f}} ms')
"

Step 3 - record the median ms line and paste it here.
=============================================================================
""")
