"""On-device export: PyTorch -> ONNX -> TF SavedModel -> TFLite INT8, + latency benchmark.

The ONNX->TF step (onnx-tf) is the fragile link; the notebook documents the fallback.
"""
import numpy as np


def to_onnx(model, path="trident.onnx", img_size=224, device="cpu"):
    """Export TridentNet to ONNX (3 named outputs, dynamic batch)."""
    import torch
    model.eval().to(device)
    dummy = torch.randn(1, 3, img_size, img_size, device=device)
    torch.onnx.export(
        model, dummy, path,
        input_names=["input"], output_names=["disease", "quality", "impetig"],
        dynamic_axes={"input": {0: "batch"}}, opset_version=13,
    )
    return path


def onnx_to_savedmodel(onnx_path="trident.onnx", out_dir="trident_tf"):
    """ONNX -> TF SavedModel via onnx-tf. (pip install onnx onnx-tf)"""
    import onnx
    from onnx_tf.backend import prepare
    prepare(onnx.load(onnx_path)).export_graph(out_dir)
    return out_dir


def tflite_int8(saved_model_dir, rep_images, out="trident_int8.tflite"):
    """Post-training INT8 quantization. rep_images: iterable of (1,H,W,3) or (1,3,H,W) float arrays
    matching the SavedModel's expected input layout (~100-200 representative images)."""
    import tensorflow as tf
    conv = tf.lite.TFLiteConverter.from_saved_model(saved_model_dir)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8

    def rep():
        for img in rep_images:
            yield [np.asarray(img, dtype=np.float32)]

    conv.representative_dataset = rep
    tfl = conv.convert()
    with open(out, "wb") as f:
        f.write(tfl)
    return out, len(tfl) / 1e6   # path, size in MB


def benchmark_latency(tflite_path, n=50):
    """Median single-image inference latency (ms) on the host CPU (proxy for edge ARM)."""
    import tensorflow as tf
    import time
    it = tf.lite.Interpreter(model_path=tflite_path)
    it.allocate_tensors()
    inp = it.get_input_details()[0]
    x = np.zeros(inp["shape"], dtype=inp["dtype"])
    ts = []
    for _ in range(n):
        it.set_tensor(inp["index"], x)
        t = time.time()
        it.invoke()
        ts.append((time.time() - t) * 1000.0)
    return float(np.median(ts))
