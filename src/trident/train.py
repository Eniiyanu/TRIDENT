"""Training loop (multi-task, early stopping) and batched prediction. Needs torch."""
import numpy as np


def train_model(model, train_frame, val_frame, device, epochs=50, bs=32, lr=1e-4, wd=1e-4,
                patience=10, num_workers=4, ckpt="best_model.pt", w_imp=1.0, w_q=1.0, verbose=True):
    """Fine-tune TridentNet with the multi-task loss; early-stop on val disease macro-F1.
    Returns (model with best weights reloaded, best_val_macro_f1)."""
    import torch
    from .model import TridentLoss
    from .data import make_loader, class_weights, impetig_pos_weight
    from .metrics import macro_f1

    cw = torch.tensor(class_weights(train_frame), dtype=torch.float32, device=device)
    pw = torch.tensor([impetig_pos_weight(train_frame)], dtype=torch.float32, device=device)
    crit = TridentLoss(cw, pw, w_imp=w_imp, w_q=w_q)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-6)

    tl = make_loader(train_frame, train=True, batch_size=bs, num_workers=num_workers)
    vl = make_loader(val_frame, train=False, batch_size=bs, num_workers=num_workers)

    best, bad = -1.0, 0
    for ep in range(epochs):
        model.train()
        for xb, yb, ib, qb in tl:
            xb, yb, ib, qb = xb.to(device), yb.to(device), ib.to(device), qb.to(device)
            opt.zero_grad()
            loss = crit(model(xb), yb, ib, qb)
            loss.backward()
            opt.step()
        sched.step()

        model.eval()
        preds, gts = [], []
        with torch.no_grad():
            for xb, yb, ib, qb in vl:
                dl, _, _ = model(xb.to(device))
                preds.append(dl.argmax(1).cpu().numpy())
                gts.append(yb.numpy())
        f1 = macro_f1(np.concatenate(gts), np.concatenate(preds))
        if verbose:
            print(f"epoch {ep + 1}/{epochs}  val_macroF1 {f1:.4f}")
        if f1 > best:
            best, bad = f1, 0
            torch.save(model.state_dict(), ckpt)
        else:
            bad += 1
            if bad >= patience:
                if verbose:
                    print(f"early stop @ epoch {ep + 1}")
                break

    model.load_state_dict(torch.load(ckpt, map_location=device))
    return model, best


def predict(model, frame, device, bs=32, fixed_qf=None, fixed_resize=1.0,
            num_workers=4, return_feat=False):
    """Batched inference. Returns dict with logits, q (sigmoid), p_imp (sigmoid), y, impetig,
    q_true, subject_id (and z if return_feat)."""
    import torch
    from .data import make_loader

    dl = make_loader(frame, train=False, batch_size=bs, num_workers=num_workers,
                     fixed_qf=fixed_qf, fixed_resize=fixed_resize)
    model.eval()
    LG, QP, IL, Y, IM, QT, Z = [], [], [], [], [], [], []
    with torch.no_grad():
        for xb, yb, ib, qb in dl:
            if return_feat:
                (lg, qp, il), z = model(xb.to(device), return_feat=True)
                Z.append(z.cpu().numpy())
            else:
                lg, qp, il = model(xb.to(device))
            LG.append(lg.cpu().numpy())
            QP.append(torch.sigmoid(qp).cpu().numpy())
            IL.append(torch.sigmoid(il).cpu().numpy())
            Y.append(yb.numpy())
            IM.append(ib.numpy())
            QT.append(qb.numpy())
    out = {
        "logits": np.concatenate(LG), "q": np.concatenate(QP), "p_imp": np.concatenate(IL),
        "y": np.concatenate(Y), "impetig": np.concatenate(IM), "q_true": np.concatenate(QT),
        "subject_id": frame["subject_id"].values,
    }
    if return_feat:
        out["z"] = np.concatenate(Z)
    return out
