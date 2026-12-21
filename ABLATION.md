# Ablation study: improving the URL VAE

This branch (`improve/vae-fixes`) tests fixes to the URL VAE in the README, and asks how much a few labels add on top of it. The README's results are unchanged. Everything here was rerun from the same data (data version `08d6fa626da8`) and the same evaluation code. The original VAE reproduces at 0.818 AUROC and 0.213 recall at 1% false alarms, against the reported 0.817 and 0.210.

Run it with `python scripts/pipeline.py all` (one machine) or add `scripts/boysen_worker.sh` on a second machine that shares the folder. `--quick` runs a small smoke version. Outputs go to `results/ablation/` and `results/ablation_resplit/`.

## How it was run

- **Selection on validation, test once.** Every choice below was made on validation, seed 0. The test set was scored once, at the end, for 3 seeds. Test numbers are the mean over seeds, with 95% intervals from resampling whole test domains (1,000 resamples).
- **Objective.** Recall at 1% false alarms on validation, plus a small AUROC term to break ties. The alarm threshold comes from benign validation URLs, as in the README.
- **Search.** Optuna (TPE) under Ray Tune with ASHA early stopping. A search stops when its best result gains less than 0.005 over the last 40 trials (20 for the semi-supervised searches, which have 2 to 4 hyperparameters).

## Unsupervised fixes (no labels)

Each fix was added to the tuned VAE (A) on its own and kept only if it raised validation recall by more than a margin. Validation, seed 0:

| Variant | Recall at 1% | AUROC | Kept |
|---|---|---|---|
| A: tuned hyperparameters, negative ELBO per character | 0.303 | 0.881 | base |
| D: end-of-URL token | **0.374** | **0.905** | yes |
| B: per-character NLL score | 0.324 | 0.877 | yes |
| B: host-only NLL | 0.315 | 0.857 | no |
| B: top-k, window and path aggregates | below A | | no |
| G: domain weighting (alpha 0.5, 1) | 0.305, 0.295 | | no |
| E: fusion with floor B features | 0.295 | | no |
| C: VAE / n-gram likelihood ratio | at most 0.16 | | no |
| C0: plain 5-gram model | 0.274 | 0.869 | no |

The tuned settings are: embedding 128, GRU hidden 512, 3 layers, bidirectional encoder, latent 8, beta 0.94, learning rate 3.9e-4, batch 512, word dropout 0.04, 60 epochs with patience 5. The stack (A + end-of-URL token + per-character NLL) was then searched again from that point and the start point stayed best.

## Semi-supervised (a few labelled malicious URLs)

Every method starts from the stack VAE and sees a fixed number of labelled malicious training URLs (100, 1,000, 10,000 or all). The validation set is capped to the same budget, so validation scores are not comparable across budgets.

- **S1 stacker.** Logistic regression on every VAE score plus the floor B features.
- **S2 generative ratio.** A copy of the benign VAE fine-tuned on the labelled malicious URLs; score = benign NLL minus malicious NLL.
- **S3 hinge fine-tune.** The benign VAE fine-tuned with a hinge loss that pushes the per-character NLL of labelled malicious URLs above a margin.
- **S4 Kingma M2.** A semi-supervised VAE with a class variable; score = q(malicious | URL).
- **ref.** The supervised reference, tuned, trained on all benign training URLs plus the labelled malicious ones. Same budgets, no VAE.

Two choices in these methods are ours and affect the numbers:

- **S1 calibration fold.** S1 (and the fusion test E) is fitted on a 10% held-out fold of the benign training domains, which the VAE never trains on.
- **S4 data mix.** The benign training domains are halved. The labelled set is one half plus the labelled malicious URLs. The unlabelled pool is the other half plus unlabelled malicious training URLs, sampled to the dataset's malicious share, so the unlabelled data looks like real traffic.

## Test results, original split

Mean of 3 seeds, 95% domain-bootstrap intervals in brackets.

| Model | AUROC | Recall at 1% false alarms |
|---|---|---|
| Floor A (URL length) | 0.587 [0.584, 0.590] | 0.014 |
| Floor B (6 URL features) | 0.764 [0.761, 0.767] | 0.096 |
| Original VAE (README) | 0.818 [0.816, 0.820] | 0.213 [0.210, 0.215] |
| A: tuned VAE | 0.877 [0.876, 0.879] | 0.306 [0.304, 0.309] |
| **Stack: A + end-of-URL token + per-character NLL** | **0.906 [0.905, 0.908]** | **0.383 [0.379, 0.386]** |
| Original supervised reference (README) | 0.975 [0.974, 0.976] | 0.585 [0.583, 0.588] |

With no labels, the fixes raise recall at 1% false alarms from 0.21 to 0.38 and AUROC from 0.82 to 0.91. Most of the gain comes from tuning and the end-of-URL token.

Recall at 1% false alarms (AUROC in brackets), by number of labelled malicious URLs:

| Labels | S1 stacker | S2 ratio | S3 fine-tune | S4 M2 | ref |
|---|---|---|---|---|---|
| 100 | **0.616** (0.947) | 0.535 (0.868) | 0.409 (0.912) | 0.575 (0.936) | 0.178 (0.752) |
| 1,000 | **0.670** (0.960) | 0.585 (0.902) | 0.553 (0.946) | 0.636 (0.952) | 0.319 (0.890) |
| 10,000 | 0.593 (0.955) | 0.657 (0.935) | **0.665** (0.962) | 0.657 (0.974) | 0.499 (0.957) |
| all | 0.622 (0.959) | 0.777 (0.963) | 0.727 (0.976) | 0.645 (0.978) | **0.868 (0.988)** |

## Test results, re-split

The original split puts the largest domains in train, so validation and test hold only long-tail domains, and each class is split on its own (582 domains appear in more than one split). The re-split shuffles all domains jointly across both classes. Same hyperparameters, no new search.

| Model | AUROC | Recall at 1% false alarms |
|---|---|---|
| Floor B | 0.853 | 0.400 |
| Original VAE | 0.759 | 0.245 |
| A: tuned VAE | 0.848 | 0.368 |
| **Stack** | **0.865** | **0.464** |
| Original supervised reference | 0.995 | 0.945 |

| Labels | S1 stacker | S2 ratio | S3 fine-tune | S4 M2 | ref |
|---|---|---|---|---|---|
| 100 | 0.738 (0.963) | 0.584 (0.891) | 0.645 (0.906) | **0.852 (0.975)** | 0.488 (0.873) |
| 1,000 | 0.784 (0.972) | 0.656 (0.931) | 0.823 (0.955) | **0.877 (0.981)** | 0.694 (0.943) |
| 10,000 | 0.802 (0.974) | 0.864 (0.979) | 0.915 (0.978) | **0.920 (0.992)** | 0.872 (0.989) |
| all | 0.807 (0.975) | 0.933 (0.994) | 0.954 (0.991) | 0.948 (0.995) | **0.965 (0.997)** |

## What the results say

- **The unsupervised fixes hold on both splits.** The stack beats the tuned VAE, which beats the original VAE, on both. On the re-split floor B is much stronger (0.40 recall), and the stack beats it by only 0.012 AUROC and 0.06 recall. The original split, whose test set holds only long-tail domains, is the harder test of the VAE.
- **Labels help most when they are few.** With 100 labels the best VAE-based method finds 3.5 times as many malicious URLs as the supervised reference on the original split (0.62 vs 0.18) and 1.7 times as many on the re-split (0.85 vs 0.49).
- **With all labels, plain supervised wins.** The tuned reference is best on both splits. On the original split the semi-supervised methods still lead at 10,000 labels, so the crossover lies between 10,000 labels and all labels.
- **The best low-label method depends on the split.** S1 leads at 100 and 1,000 labels on the original split, and S4 leads on the re-split. Neither is best on both.

## Caveats

- **The intervals leave out training randomness, which is the larger uncertainty.** On the original split, test recall differs between seeds by up to 0.40 for one model. S3 collapsed on one seed at 10,000 and all labels (seed recalls 0.81, 0.77, 0.41 and 0.86, 0.86, 0.46); with its two good seeds alone it would rank first at 10,000 labels. ref at 10,000 labels ranges 0.42 to 0.63, S1 at 10,000 labels 0.50 to 0.67, and S4 at 100 labels 0.49 to 0.65. The stack and A vary by 0.04 or less. On the re-split no model varies by more than 0.24 (ref at 100 labels), and most by under 0.1.
- **3 seeds and one dataset.** All data is CIC-Trap4Phish. The README's caveats about shortcuts and generation artifacts apply here too.
- **Validation numbers in the search are optimistic.** They were used to choose settings. Only the test tables above are unbiased, and only for the settings chosen.
- **The re-split reuses the original split's hyperparameters.** No method was retuned on it.
