"""Local eval-only run from the existing single-branch checkpoint (CPU).

Produces the NEW numbers the paper needs without a Kaggle round-trip:
  - confidence-only deferral baseline cost (T6)         <- key anti-prior-art experiment
  - val-tuned cost-rule cost (T6)
  - per-country macro-F1 (distribution-shift probe)
  - sanity check of headline T1/T5 numbers

Does NOT retrain. The dual-branch + multi-seed runs are the Kaggle job.
Run:  python scripts/local_eval.py
"""
import sys, os, json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np
import torch
from trident import config, data, metrics, triage, calibrate
from trident import train as T, model as M

config.seed_everything()
DEVICE = "cpu"

label_csv = str(REPO / "PASSION_MICCAI_2024" / "label.csv")
split_csv = str(REPO / "PASSION_project" / "MICCAI_2024" / "PASSION_split.csv")
images_dir = str(REPO / "PASSION_MICCAI_2024" / "images")
ckpt = str(REPO / "results" / "best_model.pt")
print("label:", label_csv, os.path.exists(label_csv))
print("split:", split_csv, os.path.exists(split_csv))
print("ckpt :", ckpt, os.path.exists(ckpt))

df = data.load_labels(label_csv, split_csv)
img_df = data.build_image_table(df, images_dir)
sp = data.make_splits(df)
val_f = data.frame_for(img_df, sp["val"])
test_f = data.frame_for(img_df, sp["test"])
print(f"val {len(val_f)} | test {len(test_f)} images")

net = M.build_model("single", pretrained=False).to(DEVICE)
net.load_state_dict(torch.load(ckpt, map_location=DEVICE))
net.eval()

# Calibrate on val
vp = T.predict(net, val_f, DEVICE, num_workers=0)
T_val, scale = calibrate.fit_temperature(vp["logits"], vp["y"])
vprob = scale(vp["logits"]); vpred = vprob.argmax(1)

# Test predictions
tp = T.predict(net, test_f, DEVICE, num_workers=0)
tprob = scale(tp["logits"]); pred = tprob.argmax(1)

# --- T6: triage policy comparison ---
# Tuning with two safety floors (0.05 strict, 0.10 relaxed) — 0.05 may be infeasible.
best = triage.select_thresholds(vprob, vp["q"], vp["p_imp"], vp["y"], vp["impetig"], vpred)
best_relaxed = triage.select_thresholds(vprob, vp["q"], vp["p_imp"], vp["y"], vp["impetig"], vpred,
                                        safety_floor=0.10)
best_cu = triage.select_tau_u_confidence(vprob, vp["y"], vp["impetig"], vpred)

act_default = triage.cost_rule(tprob, tp["q"], tp["p_imp"])
_b = best or best_relaxed
act_tuned = triage.cost_rule(tprob, tp["q"], tp["p_imp"],
                             tau_imp=_b["tau_imp"], tau_q=_b["tau_q"], tau_u=_b["tau_u"]) if _b else act_default
act_conf = triage.confidence_only_rule(tprob, tau_u=(best_cu or {}).get("tau_u", 0.3))

triage_costs_test = {
    "cost_rule_default": round(float(triage.total_cost(act_default, tp["y"], pred, tp["impetig"])), 4),
    "cost_rule_tuned": round(float(triage.total_cost(act_tuned, tp["y"], pred, tp["impetig"])), 4),
    "confidence_only_baseline": round(float(triage.total_cost(act_conf, tp["y"], pred, tp["impetig"])), 4),
}

# --- T6 on the VAL split (consistent triple incl. the learnable head) ---
vfeat = T.predict(net, val_f, DEVICE, num_workers=0, return_feat=True)
vfp = scale(vfeat["logits"]); vfpred = vfp.argmax(1)
v_rule = triage.cost_rule(vfp, vfeat["q"], vfeat["p_imp"])
v_conf = triage.confidence_only_rule(vfp, tau_u=(best_cu or {}).get("tau_u", 0.3))
triage_costs_val = {
    "cost_rule": round(float(triage.total_cost(v_rule, vfeat["y"], vfpred, vfeat["impetig"])), 4),
    "confidence_only_baseline": round(float(triage.total_cost(v_conf, vfeat["y"], vfpred, vfeat["impetig"])), 4),
}
head_path = REPO / "results" / "triage_head.pt"
if head_path.exists():
    head = triage.build_triage_head(net.feat_dim).to(DEVICE)
    head.load_state_dict(torch.load(head_path, map_location=DEVICE)); head.eval()
    u = 1 - vfp.max(1)
    with torch.no_grad():
        logit = head(torch.tensor(vfeat["z"]).float(), torch.tensor(u).float(),
                     torch.tensor(vfeat["q"]).float(), torch.tensor(vfeat["p_imp"]).float())
    v_head = logit.argmax(1).cpu().numpy()
    triage_costs_val["learnable_head"] = round(float(
        triage.total_cost(v_head, vfeat["y"], vfpred, vfeat["impetig"])), 4)

# --- per-country macro-F1 ---
country = test_f["country"].values
per_country_f1 = {}
for c in sorted(set(country)):
    m = country == c
    per_country_f1[str(c)] = round(float(metrics.macro_f1(tp["y"][m], pred[m])), 4)

# --- sanity: T1 / T5 ---
out = {
    "temperature": round(float(T_val), 4),
    "test_image_macro_f1": round(float(metrics.macro_f1(tp["y"], pred)), 4),
    "test_image_bal_acc": round(float(metrics.bal_acc(tp["y"], pred)), 4),
    "impetig": {k: round(float(v), 4) for k, v in metrics.impetig_metrics(tp["p_imp"], tp["impetig"]).items()},
    "tuned_thresholds_floor005": best,
    "tuned_thresholds_floor010": best_relaxed,
    "tuned_tau_u_confidence": best_cu,
    "triage_costs_test": triage_costs_test,
    "triage_costs_val": triage_costs_val,
    "per_country_macro_f1": per_country_f1,
}
print(json.dumps(out, indent=2))
with open(REPO / "results" / "local_eval_extra.json", "w") as fh:
    json.dump(out, fh, indent=2)
print("\nwrote results/local_eval_extra.json")
