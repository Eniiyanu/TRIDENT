# Abstract Draft (annotated, for understanding)

**Project:** TRIDENT — uncertainty-source-aware triage for pigmented paediatric teledermatology (concept v2).
**Purpose of this file:** a polished draft abstract you can react to, plus a plain-language breakdown of *every sentence* so the whole project clicks. Nothing here is final — numbers shown as `[X]` are placeholders to fill after experiments.

---

## A. The draft abstract (LNCS style, ~210 words)

> **Background.** In resource-constrained settings (RCS) such as Sub-Saharan Africa, there is roughly one dermatologist per million people, so an AI teledermatology tool's value lies less in labelling every rash than in *safely deciding which cases a frontline worker can manage and which must reach a scarce specialist*. Yet dermatology AI is still evaluated as a forced-choice classifier on near-clinical images, and its confidence becomes unreliable precisely under the conditions of real deployment — messaging-app image degradation and unfamiliar patient populations.
>
> **Method.** We present TRIDENT, a lightweight, on-device model for pigmented paediatric skin that adds a *learnable triage head*: it fuses three signals — diagnostic uncertainty, image-quality uncertainty, and secondary-infection (impetiginization) risk — into a single action: **retake**, **treat**, or **refer**. Trained on the open PASSION dataset with simulated WhatsApp JPEG degradation (which doubly supervises the image-quality head), the model distinguishes *"I cannot see the lesion"* (a free retake) from *"I do not know the lesion"* (a costly referral), and forces referral on suspected secondary infection as a prescribing-safety gate.
>
> **Results.** Under degradation down to JPEG quality `[30]`, TRIDENT preserves diagnostic safety by deferring appropriately, referring `[X]%` fewer cases than a naive classifier at matched safety, maintaining impetiginization recall of `[Y]`, and keeping referral burden equitable across Fitzpatrick types and held-out countries. The learnable triage head outperforms fixed-threshold deferral.
>
> **Conclusion.** Routing by *source* of uncertainty — not just its magnitude — yields safer, more resource-efficient teledermatology deployable on a 2 GB phone.

**Keywords:** teledermatology · resource-constrained settings · selective prediction · uncertainty calibration · pigmented skin · on-device AI · PASSION.

---

## B. Sentence-by-sentence, in plain language

**1. "One dermatologist per million… value lies in deciding who to refer."**
The whole premise. Because specialists are almost absent, the tool's job is *triage*, not perfect diagnosis. This reframes success from "accuracy" to "how much specialist time we save safely." → ties to the MIRASOL "human resources" theme.

**2. "Evaluated as a forced-choice classifier… confidence unreliable under deployment."**
The problem with current work: models must guess on every image and their confidence is untrustworthy exactly when images are degraded (WhatsApp) or from a new population. (Backed by Snoek/Ovadia 2019; the *Medicina* smartphone-setting drop to 0.81.)

**3. "TRIDENT… learnable triage head fusing three signals into retake/treat/refer."**
The core contribution and the one new component. Instead of one "refer if unsure" rule, a small learned module weighs *three* things and picks an *action*. This is the SharpXR-style "one crisp mechanism."

**4. "Distinguishes 'cannot see' (retake) from 'do not know' (refer)."**
The intellectual novelty, in one line. *Aleatoric/image-quality* uncertainty → ask for a better photo (free). *Epistemic/diagnostic* uncertainty → send to a human (costly). No teledermatology system separates these. (Builds on Kendall & Gal 2017; TrueImage 2021.)

**5. "Simulated WhatsApp degradation… doubly supervises the image-quality head."**
The method + a neat trick: because *we* apply the JPEG compression, we *know* the quality level, so we get free training labels for the "is this image readable?" head. (SharpXR did the same with simulated noise.)

**6. "Forces referral on suspected impetiginization — a prescribing-safety gate."**
The pristine, unexplored contribution: a safety rule that never lets a secondary bacterial infection be treated locally (steroid-on-infection harm). Uses PASSION's unused label.

**7. "Refers X% fewer at matched safety… equitable across skin tone and country."**
The headline result, stated as a *clinical/resource* number, benchmarked against the ~41–47% human referral rate (Africa Teledermatology Project). Equity here = equal *referral burden*, not equal coverage (per Cresswell 2025).

**8. "Learnable head beats fixed thresholds."**
The key ablation (the SharpXR fusion-ablation analogue): proves the *learned* fusion adds value over hand-tuned rules.

**9. "Routing by source of uncertainty… on a 2 GB phone."**
The takeaway: the new idea (source-aware routing) + the RCS constraint (cheap, on-device) = the paper's identity.

---

## C. One-paragraph plain-English version (for talks / explaining to family)

> Skin disease is common in Nigeria but dermatologists are almost nonexistent, so people send phone photos for advice. AI that just guesses a diagnosis is dangerous when the photo is blurry or the patient looks unlike its training data — it stays confident and can be wrong. We build a small app-ready model that knows the difference between *"this photo is too blurry — retake it"* and *"I genuinely can't tell — see a doctor,"* and that always flags a dangerous bacterial complication for a doctor. It runs on a cheap phone, and it sends fewer people on long trips to scarce specialists while staying safe.

---

## D. A more conservative variant (if results are modest)

If the triage head only ties fixed thresholds, reframe as a **benchmark + safety contribution** rather than a method win:

> "…We introduce the first study of uncertainty-based teledermatology triage on pigmented paediatric skin under simulated messaging-app degradation, contributing (i) a reproducible WhatsApp-degradation benchmark on PASSION, (ii) the first uncertainty-aware impetiginization safety gate, and (iii) an analysis of how image degradation and cross-country shift affect referral safety and equity. We find that calibrated, source-aware deferral preserves safety where naive confidence fails…"

This still publishes: a benchmark + a safety-first analysis is a valid MIRASOL contribution even without a method-win.

---

## E. What is *claimed* vs what must still be *shown*

| Claim in the abstract | Status | How we earn it |
|---|---|---|
| Reframing (triage > accuracy) | conceptual — safe | argument + MIRASOL theme |
| Retake/treat/refer triage head | needs building | implement + ablation (T6) |
| Degradation → correct uncertainty channel | **open question** | Fig. 3 (action-mix vs QF) |
| X% fewer referrals at matched safety | needs results | risk–coverage on PASSION |
| Impetiginization safety gate | feasible | head + cost matrix |
| Equity across tone/country | needs results | per-Fitzpatrick + LOCO |

> Honest framing rule: write the abstract in the present tense only for what the experiments will show; keep `[X]` placeholders until you have the numbers, and be ready to fall back to variant **D** if the method-win doesn't materialize.
