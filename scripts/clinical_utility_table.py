"""Clinical utility simulation for TRIDENT paper.

Sweeps the impetiginization threshold tau_imp and reports the trade-off between
impetigo sensitivity (safety) and specialist referral savings (efficiency).

Run:
    python scripts/clinical_utility_table.py

Outputs:
    results/clinical_utility.json
    Prints LaTeX table row-by-row for copy-paste into paper.
"""
import sys, json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np
import torch
from trident import config, data, calibrate, triage
from trident import train as T, model as M

config.seed_everything()
DEVICE = "cpu"

label_csv  = str(REPO / "PASSION_MICCAI_2024" / "label.csv")
split_csv  = str(REPO / "PASSION_project"     / "MICCAI_2024" / "PASSION_split.csv")
images_dir = str(REPO / "PASSION_MICCAI_2024" / "images")
ckpt       = str(REPO / "results"             / "best_model.pt")

df     = data.load_labels(label_csv, split_csv)
img_df = data.build_image_table(df, images_dir)
sp     = data.make_splits(df)
val_f  = data.frame_for(img_df, sp["val"])
test_f = data.frame_for(img_df, sp["test"])
print(f"val {len(val_f)} | test {len(test_f)}")

net = M.build_model("single", pretrained=False).to(DEVICE)
net.load_state_dict(torch.load(ckpt, map_location=DEVICE))
net.eval()

vp     = T.predict(net, val_f, DEVICE, num_workers=0)
_, scale = calibrate.fit_temperature(vp["logits"], vp["y"])

tp    = T.predict(net, test_f, DEVICE, num_workers=0)
tprob = scale(tp["logits"])
pred  = tprob.argmax(1)

# Ground-truth impetigo labels
imp_true = tp["impetig"].astype(int)
p_imp    = tp["p_imp"]
n_pos    = imp_true.sum()
n_total  = len(imp_true)

print(f"\nTest set: {n_total} images, {n_pos} impetiginized ({100*n_pos/n_total:.1f}%)")

TAU_IMP_GRID = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
TAU_U   = 0.3   # default (fixed)
TAU_Q   = 0.5   # default (fixed)

rows = []
for ti in TAU_IMP_GRID:
    # Impetigo sensitivity & specificity at this threshold
    predicted_pos = (p_imp >= ti).astype(int)
    tp_count = int(((imp_true == 1) & (predicted_pos == 1)).sum())
    fn_count = int(((imp_true == 1) & (predicted_pos == 0)).sum())
    fp_count = int(((imp_true == 0) & (predicted_pos == 1)).sum())
    tn_count = int(((imp_true == 0) & (predicted_pos == 0)).sum())

    sensitivity = tp_count / max(n_pos, 1)
    specificity = tn_count / max((n_total - n_pos), 1)
    precision   = tp_count / max(tp_count + fp_count, 1)
    f1          = 2 * precision * sensitivity / max(precision + sensitivity, 1e-9)

    # Full triage with this threshold
    acts = triage.cost_rule(tprob, tp["q"], p_imp,
                            tau_imp=ti, tau_q=TAU_Q, tau_u=TAU_U)
    refer_rate  = float((acts == 2).mean())          # 2 = refer index
    treat_rate  = float((acts == 1).mean())
    retake_rate = float((acts == 0).mean())
    mean_cost   = triage.total_cost(acts, tp["y"], pred, imp_true)

    # Savings vs. naive refer-all baseline
    savings_vs_refer_all = (1.0 - refer_rate) * 100   # % of cases NOT referred

    # Missed impetiginized cases sent to TREAT (the dangerous action)
    imp_treated = int(((imp_true == 1) & (acts == 1)).sum())

    rows.append({
        "tau_imp":               float(ti),
        "sensitivity":           round(sensitivity,   3),
        "specificity":           round(specificity,   3),
        "precision":             round(precision,     3),
        "f1":                    round(f1,            3),
        "refer_rate":            round(refer_rate,    3),
        "treat_rate":            round(treat_rate,    3),
        "retake_rate":           round(retake_rate,   3),
        "savings_vs_refer_all":  round(savings_vs_refer_all, 1),
        "mean_clinical_cost":    round(mean_cost,     4),
        "impetig_treated_count": imp_treated,
    })

# ── print results ─────────────────────────────────────────────────────────────
print("\n" + "="*90)
print(f"{'tau_imp':>8}  {'Sensitivity':>11}  {'Referral%':>9}  {'Savings%':>8}  {'Cost':>6}  {'Imp→treat':>9}")
print("-"*90)
for r in rows:
    print(f"  {r['tau_imp']:.1f}    {r['sensitivity']:>10.3f}   {100*r['refer_rate']:>8.1f}%"
          f"  {r['savings_vs_refer_all']:>7.1f}%   {r['mean_clinical_cost']:>5.4f}"
          f"  {r['impetig_treated_count']:>5} / {n_pos}")

# ── LaTeX table ───────────────────────────────────────────────────────────────
print("\n\n% ── Copy-paste into paper/main.tex ────────────────────────────────────────")
print(r"""\begin{table}[h]
\caption{Clinical utility simulation: sweeping the impetiginization threshold $\tau_\mathrm{imp}$
(other thresholds fixed: $\tau_u=0.3$, $\tau_q=0.5$). Sensitivity = recall on impetiginized test
cases. Savings = reduction in specialist referrals vs.\ a naive refer-all policy.
Imp$\to$treat = impetiginized cases incorrectly routed to local treatment (highest-cost error).}
\label{tab:clinical_utility}
\centering
\begin{tabular}{cccccc}
\toprule
$\tau_\mathrm{imp}$ & Sensitivity & Referral rate & Savings vs.\ refer-all & Mean cost & Imp$\to$treat \\
\midrule""")
for r in rows:
    imp_str = f"{r['impetig_treated_count']} / {n_pos}"
    print(f"  {r['tau_imp']:.1f} & {r['sensitivity']:.3f} & {100*r['refer_rate']:.1f}\\% & "
          f"{r['savings_vs_refer_all']:.1f}\\% & {r['mean_clinical_cost']:.4f} & {imp_str} \\\\")
print(r"""\bottomrule
\end{tabular}
\end{table}""")

# ── save ──────────────────────────────────────────────────────────────────────
out = {"tau_u": TAU_U, "tau_q": TAU_Q, "n_total": n_total, "n_impetig": int(n_pos), "rows": rows}
out_path = REPO / "results" / "clinical_utility.json"
with open(out_path, "w") as f:
    json.dump(out, f, indent=2)
print(f"\nSaved {out_path}")
