"""Generates notebooks 02/03/04 from cell sources (imports the tested src/trident package)."""
import json, os

def mkcell(kind, src):
    base = {"metadata": {}, "source": src.splitlines(keepends=True)}
    if kind == "code":
        base.update({"cell_type": "code", "execution_count": None, "outputs": []})
    else:
        base["cell_type"] = "markdown"
    return base

def write_nb(cells, path):
    nb = {"cells": [mkcell(k, s) for k, s in cells],
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python", "version": "3.10"}},
          "nbformat": 4, "nbformat_minor": 5}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1)
    print("wrote", path, "—", len(cells), "cells")

HERE = os.path.dirname(__file__)

# common setup + data-loading cells (shared text, defined once) --------------
SETUP = r'''# --- setup: install missing deps, add package to path, device, seed ---------
import sys, subprocess, importlib.util as iu
def _ensure(pkgs):
    miss = [pip for pip, mod in pkgs if iu.find_spec(mod) is None]
    if miss:
        print("installing:", miss); subprocess.run([sys.executable,"-m","pip","install","-q",*miss], check=False)
_ensure([("torch","torch"),("torchvision","torchvision"),("timm","timm"),
         ("opencv-python-headless","cv2"),("scikit-image","skimage"),("pillow","PIL"),("matplotlib","matplotlib")])

from pathlib import Path
here = Path.cwd()
REPO = next((c for c in [here, *here.parents] if (c/"src"/"trident").exists()), here)
sys.path.insert(0, str(REPO))
import numpy as np, pandas as pd, torch, matplotlib.pyplot as plt
from src.trident import config, data, metrics, triage, calibrate, train as T
from src.trident import model as M
config.seed_everything(); DEVICE = config.get_device()
(REPO/"results").mkdir(exist_ok=True)
print("repo:", REPO, "| device:", DEVICE)'''

DATA = r'''# --- load labels + official split + leakage-free frames ---------------------
label_csv, split_csv, images_dir = config.resolve_paths(str(REPO))
df = data.load_labels(label_csv, split_csv)
img_df = data.build_image_table(df, images_dir)
sp = data.make_splits(df)
train_f = data.frame_for(img_df, sp["train"])
val_f   = data.frame_for(img_df, sp["val"])
test_f  = data.frame_for(img_df, sp["test"])
print("images — train", len(train_f), "| val", len(val_f), "| test", len(test_f))'''

# =====================================================================  NB 02
nb02 = []
nb02.append(("md", r'''# TRIDENT — Notebook 02: Training + the Learnable Triage Head  *(Phases 5–6)*

Trains the shared trunk (EfficientNet-B0 + 3 heads) with on-the-fly degradation, then trains the
**learnable triage head** on programmatic **oracle actions** and previews the headline ablation
**T6 (cost rule vs learned head)**. Logic lives in the tested `src/trident` package.

> **Compute:** full training needs a GPU (local or the **MIRASOL / Digital Research Alliance** grant).
> On a CPU this notebook auto-switches to **SMOKE mode** — a tiny subset / 1 epoch — to validate the
> whole pipeline end-to-end before you run the real study on the cluster.'''))
nb02.append(("code", SETUP))
nb02.append(("code", DATA))
nb02.append(("md", r'''## 1. Train the shared trunk (multi-task)

`SMOKE` is on automatically when there is no GPU. Real runs: `epochs=50`, `bs=32`, early-stop on
val macro-F1, `>=3` seeds, and (for RQ4) one model per LOCO fold.'''))
nb02.append(("code", r'''SMOKE = (DEVICE == "cpu")
net = M.TridentNet(pretrained=True).to(DEVICE)
if SMOKE:
    print("SMOKE mode: 1 epoch on a 256-image subset (pipeline check only).")
    tf, vf = train_f.sample(256, random_state=42), val_f.sample(128, random_state=42)
    net, best = T.train_model(net, tf, vf, DEVICE, epochs=1, bs=16, patience=1,
                              num_workers=0, ckpt=str(REPO/"results"/"smoke.pt"))
else:
    tf, vf = train_f, val_f
    net, best = T.train_model(net, train_f, val_f, DEVICE, epochs=50, bs=32, patience=10,
                              num_workers=4, ckpt=str(REPO/"results"/"best_model.pt"))
print("best val macro-F1:", round(best, 4))'''))
nb02.append(("md", r'''## 2. Learnable triage head — teacher pass -> oracle actions -> fit

PASSION has no triage labels, so we derive the **cost-optimal action per training image** from
ground truth + the *applied* degradation (`q_true` = 1-SSIM) + a **teacher pass** (the trunk's own
predictions here; a cleaner version uses a held-out/cross-val teacher to fully de-circularise).'''))
nb02.append(("code", r'''tr = T.predict(net, tf, DEVICE, num_workers=0 if SMOKE else 4, return_feat=True)
probs = calibrate.softmax_np(tr["logits"]); u = 1 - probs.max(1)
oracle = triage.oracle_action(tr["y"], tr["impetig"], tr["q_true"], probs.argmax(1), probs.max(1))
print("oracle action mix:", {config.ACTIONS[i]: int((oracle == i).sum()) for i in range(3)})

head = triage.build_triage_head(net.feat_dim).to(DEVICE)
tens = lambda a, dt=torch.float32: torch.tensor(a, dtype=dt)
ds = torch.utils.data.TensorDataset(tens(tr["z"]), tens(u), tens(tr["q"]), tens(tr["p_imp"]), tens(oracle, torch.long))
dl = torch.utils.data.DataLoader(ds, batch_size=64, shuffle=True)
opt = torch.optim.AdamW(head.parameters(), lr=1e-3); ce = torch.nn.CrossEntropyLoss()
for ep in range(3 if SMOKE else 20):
    for z, u_, q_, pi_, y_ in dl:
        z,u_,q_,pi_,y_ = [t.to(DEVICE) for t in (z,u_,q_,pi_,y_)]
        opt.zero_grad(); loss = ce(head(z,u_,q_,pi_), y_); loss.backward(); opt.step()
torch.save(head.state_dict(), str(REPO/"results"/("triage_head_smoke.pt" if SMOKE else "triage_head.pt")))
print("triage head trained | final loss", round(float(loss), 3))'''))
nb02.append(("md", r'''## 3. T6 preview — cost rule vs learned head (lower mean clinical cost wins)

If the learned head does not beat the deterministic cost rule, **the cost rule is the reported
method** (the paper still stands — see methodology §5).'''))
nb02.append(("code", r'''vp = T.predict(net, vf, DEVICE, num_workers=0 if SMOKE else 4, return_feat=True)
vprobs = calibrate.softmax_np(vp["logits"]); pred = vprobs.argmax(1)
rule_act = triage.cost_rule(vprobs, vp["q"], vp["p_imp"])
with torch.no_grad():
    head_act = head(tens(vp["z"]).to(DEVICE), tens(1-vprobs.max(1)).to(DEVICE),
                    tens(vp["q"]).to(DEVICE), tens(vp["p_imp"]).to(DEVICE)).argmax(1).cpu().numpy()
c_rule = triage.total_cost(rule_act, vp["y"], pred, vp["impetig"])
c_head = triage.total_cost(head_act, vp["y"], pred, vp["impetig"])
print(f"mean clinical cost  —  cost rule {c_rule:.3f}  |  learned head {c_head:.3f}")
print("winner:", "learned head" if c_head < c_rule else "cost rule", "(this is T6)")'''))
nb02.append(("md", r'''## Next
Run **03_calibrate_eval.ipynb** for the full metric tables/figures, then **04_export_tflite.ipynb**
for the on-device model. On the cluster, loop §1 over seeds and LOCO folds, saving one checkpoint each.'''))
write_nb(nb02, os.path.join(HERE, "02_train.ipynb"))

# =====================================================================  NB 03
nb03 = []
nb03.append(("md", r'''# TRIDENT — Notebook 03: Calibration & Evaluation  *(Phases 4, 7, 8)*

Loads the trained trunk and produces the paper's numbers: temperature + conformal calibration,
clean image/subject metrics (T1), the **degradation sweep** (T2, F2, F3), impetiginization safety
(T5), and referral-burden equity (T4).

> Requires `results/best_model.pt` from Notebook 02 (train on a GPU first).'''))
nb03.append(("code", SETUP))
nb03.append(("code", DATA))
nb03.append(("md", "## 1. Load trained trunk + calibrate (temperature + conformal) on val"))
nb03.append(("code", r'''ckpt = REPO/"results"/"best_model.pt"
assert ckpt.exists(), "No checkpoint — run Notebook 02 on a GPU to produce results/best_model.pt"
net = M.TridentNet(pretrained=False).to(DEVICE)
net.load_state_dict(torch.load(ckpt, map_location=DEVICE)); net.eval()

vp = T.predict(net, val_f, DEVICE)
Tval, scale = calibrate.fit_temperature(vp["logits"], vp["y"])
qhat = calibrate.conformal_qhat(scale(vp["logits"]), vp["y"], alpha=0.1)
print(f"temperature T = {Tval:.3f} | conformal q-hat = {qhat:.3f}")'''))
nb03.append(("md", "## 2. Clean test metrics — image- and subject-level (T1)"))
nb03.append(("code", r'''tp = T.predict(net, test_f, DEVICE); tprobs = scale(tp["logits"]); pred = tprobs.argmax(1)
print("IMAGE  : macroF1 {:.3f} | balAcc {:.3f} | ECE {:.3f} | Brier {:.3f}".format(
    metrics.macro_f1(tp["y"], pred), metrics.bal_acc(tp["y"], pred),
    metrics.ece(tprobs, tp["y"]), metrics.brier_multiclass(tprobs, tp["y"])))
sprobs, sids = metrics.subject_aggregate(tp["subject_id"], tprobs)
slab = test_f.groupby("subject_id")["disease_idx"].first().reindex(sids).values
print("SUBJECT: macroF1 {:.3f} | balAcc {:.3f}".format(
    metrics.macro_f1(slab, sprobs.argmax(1)), metrics.bal_acc(slab, sprobs.argmax(1))))'''))
nb03.append(("md", "## 3. Degradation sweep — referrals / retakes / safety vs QF (T2, F2, F3)"))
nb03.append(("code", r'''rows = []
sweep = {}
for qf in config.QF_SWEEP:
    pq = T.predict(net, test_f, DEVICE, fixed_qf=qf); pr = scale(pq["logits"])
    act = triage.cost_rule(pr, pq["q"], pq["p_imp"]); sweep[qf] = act
    rows.append({"QF": qf, "macroF1": metrics.macro_f1(pq["y"], pr.argmax(1)),
                 "ECE": metrics.ece(pr, pq["y"]),
                 "refer/100": metrics.referrals_per_100(act),
                 "retake/100": 100*(act == config.ACT2IDX["retake"]).mean(),
                 "treat/100": 100*(act == config.ACT2IDX["treat"]).mean()})
qdf = pd.DataFrame(rows); display(qdf.round(2))

fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
ax[0].plot(qdf.QF, qdf["refer/100"], "o-", label="refer"); ax[0].plot(qdf.QF, qdf["retake/100"], "s-", label="retake")
ax[0].invert_xaxis(); ax[0].set_xlabel("JPEG QF"); ax[0].set_ylabel("per 100"); ax[0].legend(); ax[0].set_title("F2: action vs degradation")
bottom = np.zeros(len(qdf))
for name, col in [("retake","retake/100"),("treat","treat/100"),("refer","refer/100")]:
    ax[1].bar(qdf.QF.astype(str), qdf[col], bottom=bottom, label=name); bottom += qdf[col].values
ax[1].set_title("F3: action mix vs QF"); ax[1].set_xlabel("JPEG QF"); ax[1].legend()
plt.tight_layout(); plt.show()'''))
nb03.append(("md", "## 4. Impetiginization safety (T5) + risk–coverage (F2) + equity (T4)"))
nb03.append(("code", r'''im = metrics.impetig_metrics(tp["p_imp"], tp["impetig"])
print("Impetig (T5):", {k: round(v,3) for k,v in im.items()})

correct = (pred == tp["y"]).astype(float); conf = tprobs.max(1)
cov, risk, aurc = metrics.risk_coverage(conf, correct)
print(f"AURC {aurc:.3f} | selective risk @ cov 0.8 = {metrics.selective_risk_at_coverage(conf, correct, 0.8):.3f}"
      f" | coverage @ risk<=0.1 = {metrics.coverage_at_risk(conf, correct, 0.1):.2f}")
plt.figure(figsize=(4.5,3)); plt.plot(cov, risk); plt.xlabel("coverage"); plt.ylabel("selective risk")
plt.title("F2: risk–coverage"); plt.tight_layout(); plt.show()

act_clean = triage.cost_rule(tprobs, tp["q"], tp["p_imp"])
fitz = test_f["fitzpatrick"].values
eq = metrics.equity_referral_burden(act_clean, fitz)
print("Equity referral burden by Fitzpatrick (T4):", {k: round(v,3) for k,v in eq["per_group"].items()},
      "| disparity", round(eq["disparity"],3))'''))
nb03.append(("md", r'''## 5. LOCO (T3) — note
Run Notebook 02 once per held-out country (saving `results/loco_<country>.pt`), then loop the §2–§4
evaluation per fold here. **Tanzania (23 subjects) is reported with wide CIs**; the headline uses the
three larger folds (see project_plan §3.1).'''))
write_nb(nb03, os.path.join(HERE, "03_calibrate_eval.ipynb"))

# =====================================================================  NB 04
nb04 = []
nb04.append(("md", r'''# TRIDENT — Notebook 04: On-Device Export (TFLite INT8)  *(Phase 9)*

PyTorch -> ONNX -> TF SavedModel -> **TFLite INT8**, then report model size and single-pass latency.

> The `onnx-tf` bridge is the fragile step. If it fails on your TF version, the modern alternative is
> Google's **`ai-edge-torch`** (`pip install ai-edge-torch`) which converts PyTorch->TFLite directly —
> swap it in at step 2.'''))
nb04.append(("code", SETUP))
nb04.append(("code", DATA))
nb04.append(("code", r'''ARCH = "single"   # "single" | "dual" — must match the checkpoint
ckpt = REPO/"results"/"best_model.pt"
assert ckpt.exists(), "Train first (Notebook 02) to produce results/best_model.pt"
net = M.build_model(ARCH, pretrained=False).to("cpu")
net.load_state_dict(torch.load(ckpt, map_location="cpu")); net.eval()
n_params = sum(p.numel() for p in net.parameters())/1e6
print(f"[{ARCH}] params: {n_params:.2f}M")'''))
nb04.append(("md", "## 1. Export to ONNX, then SavedModel, then INT8 TFLite"))
nb04.append(("code", r'''from src.trident import export as X
_ensure([("onnx","onnx"),("onnx-tf","onnx_tf"),("tensorflow","tensorflow")])

onnx_path = X.to_onnx(net, path=str(REPO/"results"/"trident.onnx"))
print("ONNX:", onnx_path)
sm = X.onnx_to_savedmodel(onnx_path, out_dir=str(REPO/"results"/"trident_tf"))

# ~100-200 representative images (reuse the test frame, model input layout (1,3,224,224))
import cv2
reps = []
for p in test_f["path"].sample(min(150, len(test_f)), random_state=0):
    im = cv2.cvtColor(cv2.resize(cv2.imread(p), (224,224)), cv2.COLOR_BGR2RGB).astype("float32")/255.0
    reps.append(im.transpose(2,0,1)[None])   # (1,3,224,224) — match SavedModel layout
out, size_mb = X.tflite_int8(sm, reps, out=str(REPO/"results"/"trident_int8.tflite"))
print(f"TFLite INT8: {out}  ({size_mb:.2f} MB)")'''))
nb04.append(("md", "## 2. Latency benchmark (host CPU as ARM proxy)"))
nb04.append(("code", r'''import json, platform
lat = X.benchmark_latency(str(REPO/"results"/"trident_int8.tflite"), n=50)
deploy = {"arch": ARCH, "params_millions": round(float(n_params), 3),
          "tflite_int8_size_mb": round(float(size_mb), 3),
          "median_latency_ms": round(float(lat), 2),
          "host_cpu": platform.processor() or platform.machine()}
with open(REPO/"results"/"deploy_profile.json", "w") as fh:
    json.dump(deploy, fh, indent=2)
print(f"median single-image latency: {lat:.1f} ms  | size {size_mb:.2f} MB | params {n_params:.2f}M")
print("Saved results/deploy_profile.json -> use for Table in Sect. 6 (Impact in RCS).")
print("NB: host CPU is an upper-bound proxy; a Cortex-A55 will differ — report the host and note this.")'''))
write_nb(nb04, os.path.join(HERE, "04_export_tflite.ipynb"))

print("DONE")
