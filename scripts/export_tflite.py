"""Export TRIDENT to TFLite INT8 for on-device Android benchmarking.

Steps this script performs:
  1. Load best_model.pt -> export to ONNX (FP32, opset 12)
  2. Convert ONNX -> TensorFlow SavedModel (via onnx-tf)
  3. Quantize SavedModel -> TFLite INT8 (dynamic-range quantization, no calibration data needed)
  4. Write results/trident_int8.tflite

After running this script, follow the ADB instructions printed at the end to benchmark
on your Android phone connected in developer mode.

Requirements (run once):
    pip install onnx onnx-tf tensorflow

Run:
    python scripts/export_tflite.py
"""
import sys, os, time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np
import torch

from trident import model as M, config

config.seed_everything()

ckpt     = REPO / "results" / "best_model.pt"
onnx_fp  = REPO / "results" / "trident.onnx"
tf_dir   = REPO / "results" / "trident_tf"
tflite_fp = REPO / "results" / "trident_int8.tflite"

# ── Step 1: ONNX export ───────────────────────────────────────────────────────
print("Step 1 / 3  ONNX export ...")
net = M.build_model("single", pretrained=False)
net.load_state_dict(torch.load(ckpt, map_location="cpu"))
net.eval()

dummy = torch.zeros(1, 3, 224, 224)
with torch.no_grad():
    torch.onnx.export(
        net, dummy, str(onnx_fp),
        input_names=["image"],
        output_names=["disease_logits", "quality", "impetig"],
        dynamic_axes={"image": {0: "batch"}},
        opset_version=12,
    )
print(f"   -> {onnx_fp}  ({onnx_fp.stat().st_size / 1e6:.1f} MB)")

# ── Step 2: ONNX -> TF SavedModel ────────────────────────────────────────────
print("Step 2 / 3  ONNX -> TF SavedModel (requires onnx-tf) ...")
try:
    import onnx
    from onnx_tf.backend import prepare

    onnx_model = onnx.load(str(onnx_fp))
    tf_rep = prepare(onnx_model)
    tf_rep.export_graph(str(tf_dir))
    print(f"   -> {tf_dir}/")
except ImportError:
    print("   onnx-tf not installed. Run: pip install onnx-tf tensorflow")
    print("   Skipping TFLite conversion. See ADB section for ONNX Runtime alternative.")
    tf_dir = None

# ── Step 3: SavedModel -> TFLite INT8 ────────────────────────────────────────
if tf_dir and tf_dir.exists():
    print("Step 3 / 3  TFLite INT8 quantization ...")
    try:
        import tensorflow as tf

        converter = tf.lite.TFLiteConverter.from_saved_model(str(tf_dir))
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        # Dynamic-range quantization: weights INT8, activations float (no calibration data needed)
        tflite_model = converter.convert()
        tflite_fp.write_bytes(tflite_model)
        print(f"   -> {tflite_fp}  ({tflite_fp.stat().st_size / 1e3:.0f} KB)")
    except ImportError:
        print("   tensorflow not installed. Run: pip install tensorflow")

# ── ADB benchmark instructions ────────────────────────────────────────────────
print("""
=============================================================================
 ADB BENCHMARK INSTRUCTIONS (Android phone in developer mode)
=============================================================================

Option A — TFLite Benchmark Tool (recommended, no code needed)
-----------------------------------------------------------------
1. Download the pre-built benchmark APK:
     https://storage.googleapis.com/tensorflow-nightly-public/prod/tensorflow/release/lite/tools/nightly/android_aarch64/benchmark_model
   Save as: results/benchmark_model_android

2. With your phone connected via USB (USB debugging ON):

   # push model to phone
   adb push results/trident_int8.tflite /data/local/tmp/trident_int8.tflite

   # push the benchmark binary
   adb push results/benchmark_model_android /data/local/tmp/benchmark_model
   adb shell chmod +x /data/local/tmp/benchmark_model

   # run 50 warm-up + 200 timed inferences on the CPU (single thread)
   adb shell /data/local/tmp/benchmark_model \\
       --graph=/data/local/tmp/trident_int8.tflite \\
       --num_threads=1 \\
       --num_runs=200 \\
       --warmup_runs=50 \\
       --use_gpu=false

3. Look for the "Inference (avg)" line in the output — that is the number
   to replace "50-80 ms" in the paper.

Option B — ONNX Runtime (if TFLite conversion fails)
-----------------------------------------------------------------
1. Install ONNX Runtime for Android from:
     https://mvnrepository.com/artifact/com.microsoft.onnxruntime/onnxruntime-android
   OR use Termux on the phone:
     pkg install python
     pip install onnxruntime
     adb push results/trident.onnx /data/local/tmp/trident.onnx

2. Benchmark script (run via adb shell + termux, or copy to phone):

   python3 - <<'EOF'
   import onnxruntime as rt, numpy as np, time
   sess = rt.InferenceSession("/data/local/tmp/trident.onnx",
                               providers=["CPUExecutionProvider"])
   inp = {"image": np.random.randn(1,3,224,224).astype(np.float32)}
   for _ in range(50): sess.run(None, inp)         # warm-up
   t = []
   for _ in range(200):
       t0 = time.perf_counter(); sess.run(None, inp); t.append(time.perf_counter()-t0)
   print(f"median {np.median(t)*1000:.1f} ms  p95 {np.percentile(t,95)*1000:.1f} ms")
   EOF

=============================================================================
""")
