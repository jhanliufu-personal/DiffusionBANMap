# Bank geometry: convexity, composition, bank choice

Run 2026-11-22/23 (server run: embeddings on an A100, analyses on CPU). Write-up and figures revised 2026-11-25/27. Code: this folder. Numbers: `outputs/bank_geometry/{q1,q2,q3,cycle}_results.json`. Figures: `outputs/bank_geometry/figs/`. All figures can be redrawn from the saved results, without recomputing anything, using `python -m analysis.bank_geometry.q1_convexity --replot` (and the same flag for `q2_composition`).

## Definitions

**Space.** DINOv2-B/14 mean-patch embedding, reduced to 50 dimensions by PCA (z50), unless marked CLS.

**Bank vs targets.**
- **The bank** is the 15,901 train-split latents of `data/15901Stimuli` (`train_split` 0.9). These are the images the diffusion model was trained on.
- **The 500 targets** are the neural-data stimuli. They come from the held-out validation split and were never used to train the diffusion model.

**Distance unit (bank NN unit).**
1. For every bank image, find the distance to its nearest other bank image.
2. The median of those distances is one unit: 7.16 in meanpatch z50.
3. Every distance in this document (decoding error, edit size, round trip) is divided by 7.16.

"1 unit" means "as far apart as two neighbouring bank images". A schematic of these three steps is on slide 2 of the deck. Reference values in these units:

| quantity | NN units |
|---|---|
| true target → nearest bank image (median) | 0.92 |
| nearest *other* stimulus among the 500 | 1.74 |
| bank-posterior decoding error ‖pred − true‖ | 1.95 |
| diffusion round trip of a real embedding, ‖z − E(G(z))‖ | 2.04 |

**The two headline metrics.** Both are measured against held-out real embeddings.
- **C2ST AUC.** A gradient-boosted classifier (`HistGradientBoosting`, balanced classes, 5-fold cross-validation) is trained to tell a set of points from real embeddings, and the score is its cross-validated AUC. 0.5 means indistinguishable and 1 means perfectly separable. With small sets (100 vs 100) the chance baseline is about 0.54.
- **Norm ratio** = median‖q − μ‖ / median‖y − μ‖. Here μ is the bank mean, q are the points being tested and y are real embeddings. 1 means no shrinkage; below 1, the points have been pulled toward the centre.

**Why these two.** Real embeddings form a hollow shell around the bank mean: 99% of bank norms are above 0.70× the median, and none is below 0.56×. Averaging pulls points inward into that empty interior, so the norm ratio detects averaging directly. The classifier detects it however it shows up. Precision (Kynkäänniemi et al.), density (Naeem et al.) and the NN-distance ratio fail at this. An average lands in the dense interior, where it sits inside real points' neighbourhood balls, so these scores stay high (or rise). They are still computed and saved in the JSON files but are no longer plotted.

**Support radius.** This measures how spread out the averaged points are, in NN units.
- For a uniform mixture it is the RMS distance of the averaged points from their mean.
- For the bank posterior it is the weighted RMS distance, sqrt(Σ wᵢ‖zᵢ − ẑ‖²), with ẑ = Σ wᵢ zᵢ.

**Posterior mean vs MAP.**
- The bank posterior's output is its posterior mean, ẑ = Σ wᵢ zᵢ, a weighted average of bank embeddings.
- The MAP is the single highest-weight bank image.
- Ridge, kNN snap and per-dim rescale are not posterior means.

## Summary

1. **Convexity holds locally, and the bank posterior sits at the edge of that region.**
   - Averages of up to about 5 nearby bank points can barely be told from real embeddings (C2ST AUC ≤ 0.82, norm ratio ≥ 0.93).
   - The posterior averages about 46 effective candidates over a support radius of 1.7 units. A nonlinear classifier separates its outputs from real embeddings (AUC 0.93), and they are shrunk to 0.76 of the real norm.
   - The README's "nn_bank ≈ 1, as on-manifold as real images" is too strong. The outputs are inside the bank's hull but smoothed.
   - **The averaging is harmless for the generator.** Posterior means keep their content through the diffusion round trip about as well as held-out real embeddings do (cosine 0.68 vs 0.69). Their lower absolute round-trip error (1.90 vs 2.04) is an artifact of their shrunken norm, not better fidelity (see Q1-C).
2. **"One unit" is not a global direction, and novel compositions are out of the posterior's reach.**
   - Edit vectors differ from image to image (cosine between images 0.0–0.45).
   - A horizontal flip moves the embedding only 0.24 units, about 1/8 of the decoding error. Left↔right mirroring is invisible in this space, whatever the decoder.
   - Real rotations and rescalings of 3 or more steps are easy for the classifier to tell from the bank (C2ST AUC 0.87–0.99), even though they are realistic images. They lie outside what the bank covers.
   - The posterior keeps its advantage over ridge only while the bank has an image within about 1.5 units of the target. At 2 units it is no better than ridge; at 3 it collapses.
3. **Use the 16k bank.** Tiny-ImageNet (raw, grayscale or cut-out) is far worse on its own. In mixtures, cross-validation always sets the 16k weight to 0.97–1.0. A bank sampled from the diffusion model doesn't help either. Bank size matters less than bank style: identification still rises slowly with more in-style images.

---

## Q1: Do weighted averages of bank embeddings stay on the manifold?

### How it was tested

- **(A) Decoder outputs vs the bank.** Every decoder's out-of-fold predictions are compared with the true targets.
- **(B) Synthetic mixtures, no decoder.** Mixtures are built around 2,000 held-out real anchors, from one half of the bank, and judged against the other half. There are two families:
  - **Mean of k nearest:** the uniform average of the anchor's k nearest bank points, k = 2, 3, 5, 10, 20, 50, 100, 300, 1000. This tests averaging *more* points that are all close by.
  - **Pair midpoint:** always exactly two points, the anchor's 1st nearest neighbour and its r-th nearest (r = 2, 5, 17, 65, 257, 1000). The last point on the curve uses two random bank images. This tests averaging *two* points that are farther and farther apart. At r = 2 it is the same as the mean of the 2 nearest, so the two curves start at the same point (radius 0.64).
- **(C) Round trip through the diffusion model.** Generate G(z), re-embed it, and compare E(G(z)) with z.

### (B) Synthetic mixtures (meanpatch)

![mixtures](../../outputs/bank_geometry/figs/q1_mixture_curves_meanpatch.png)

The figure plots C2ST AUC and norm ratio against support radius on linear axes.
- Solid line: mean of k nearest. Dashed line: pair midpoint.
- The red star at radius 0 is real points.

| mixture | support radius (units) | C2ST AUC | norm ratio |
|---|---|---|---|
| real points | 0 | 0.50 | 1.00 |
| mean of 2 nearest | 0.64 | 0.59 | 0.96 |
| mean of 5 | 0.97 | 0.82 | 0.93 |
| mean of 10 | 1.16 | 0.94 | 0.90 |
| mean of 50 | 1.64 | 1.00 | 0.78 |
| mean of 1000 | 2.30 | 1.00 | 0.40 |
| midpoint of random pair | 2.05 | 0.98 | 0.72 |

- **Averages become recognisable once the support radius passes about 1 unit.** Below that, mixtures of nearby points are close to indistinguishable. Beyond it, they shrink steadily toward the mean.
- **Midpoints of *distant* pairs leave the manifold outright.** Precision, which is otherwise blind to averaging, falls to 0.72 for random pairs. That is the classic non-convexity, and it only shows up at large radii.
- **CLS behaves the same** (`q1_mixture_curves_cls.png`).

### (A) Where decoder outputs sit

![decoders](../../outputs/bank_geometry/figs/q1_decoder_manifold.png)

| meanpatch | C2ST AUC vs true targets | norm ratio |
|---|---|---|
| true targets | 0.50 | 1.00 |
| ridge | 1.00 | 0.48 |
| ridge, per-dim rescale | 0.93 | 0.93 |
| kNN snap | 0.98 | 0.77 |
| GMM-32 posterior | 0.96 | 0.73 |
| **bank posterior (mean)** | 0.93 | 0.76 |
| bank posterior (MAP) | 0.52 | 0.98 |

The figure shows only true targets, ridge and the bank posterior mean. Dark bars are meanpatch, light bars are CLS.
- **Posterior means are smoothed averages.** They are detectable (AUC 0.93) and shrunk (0.76), but much less so than ridge.
- **Ridge outputs collapse toward the mean** (norm ratio 0.48).
- **The MAP is a real bank image**, so it is indistinguishable from real embeddings by construction.
- The linear C2ST gives AUC below 0.5 for ridge, because a linear classifier can't separate a cloud nested inside another. Ignore it.

![posterior diagnostics](../../outputs/bank_geometry/figs/q1_posterior_diag_meanpatch.png)

The posterior weights explain these numbers:
- **Meanpatch:** the median effective number of candidates (ESS = 1/Σwᵢ²) is 46 (IQR 18–107). The median support radius is 1.70 units (IQR 1.25–2.04). That is comparable to a mean of 20–50 neighbours, which is past the point where averages become detectable in (B).
- **Per stimulus:** a wide posterior means a far-off output (Spearman ρ = 0.94 between support radius and NN ratio). The spread matters more than the ESS (ρ = 0.26).
- **CLS is much broader:** ESS 239, radius 2.3, norm ratio 0.55. Its outputs are clearly less on-manifold than meanpatch's.

### (C) Round trip through the diffusion model (ground truth)

| conditions z | round-trip error (units) | round-trip cosine |
|---|---|---|
| real: bank (diffusion training set) | 2.04 | 0.74 |
| real: 500 targets (held out) | 2.20 | 0.69 |
| **bank posterior** | 1.90 | **0.68** |
| ridge | 2.21 | 0.40 |
| mean of 2 / 10 / 50 / 300 neighbours | 1.95 / 1.89 / 1.89 / 1.99 | 0.75 / 0.75 / 0.71 / 0.61 |
| z₀ + k·(mean rotation step), k = 1 / 3 / 5 | 2.16 / 3.16 / 4.09 | 0.71 / 0.50 / 0.40 |

**Read the cosine, not the error.**
- **The generator pulls every output to about the same norm.** Whatever the input, outputs re-embed at about 0.8–0.9 of the typical real norm. Real inputs (norm 1.0) come back pulled inward. Posterior means (0.76) come back pushed slightly outward.
- **That is why posterior means have the smallest absolute error.** They already sit near the output norm. Relative to their distance from the mean, their error is *larger* than for real embeddings (0.91 vs 0.72–0.75).
- **The cosine compares content fairly.** Posterior means keep their content direction about as well as held-out targets (0.68 vs 0.69), no better.
- **Bank vs targets.** The bank does slightly better than the targets (0.74 vs 0.69) because the generator was trained on the bank.

Beyond the posterior:
- Uniform averages stay renderable up to about 50 neighbours; only around 300 does the cosine drop.
- Ridge outputs lose most of their direction (cosine 0.40).
- Linear extrapolation past one unit can't be rendered.

**Q1 answer.**
- *Can it be verified?* Yes, with two complementary tests:
  - an embedding-space check, the gradient-boosted C2ST AUC plus the norm ratio, against a held-out half of the bank;
  - a generator round trip, judged by cosine, which decides whether an average is usable.
- **Result:** convexity holds strictly up to about 1 NN unit. In practice, as far as this generator can tell, it holds up to about 2 units. The bank posterior (1.7 units) is in the practical regime but not the strict one.
- **Caveat:** the generator's own round-trip error is large (2 units, cosine 0.74; see caveats), so this test can't resolve finer differences.

---

## Q2: Composition and units of change

These are controlled one-factor edits of 100 of the 500 stimuli, each applied as a chain of k units. They are programmatic PIL transforms, geometric and photometric, not semantic:
- 15° rotation
- ×0.85 scale
- 8% shift
- ×0.8 contrast fade toward white
- horizontal flip

Semantic edits (pose, viewpoint, attributes) need the NanoBanana pipeline, which has not been run yet (see below). The same analysis picks those edits up automatically.

### What is one unit?

![units](../../outputs/bank_geometry/figs/q2_unit_size_linearity.png)

The figure has three panels, each plotted against the number of units k:
- **Left: edit size**, ‖z_k − z₀‖ in NN units. The dashed line is the decoding error (1.95) and the dotted line the nearest-other-stimulus distance (1.74).
- **Middle: direction consistency**, cos(d_k, d₁) with d_k = z_k − z₀. It shows whether later steps keep going in the first step's direction.
- **Right: C2ST AUC of the real edited images vs the bank** (see the next section).

| edit | size of 1 unit (NN units) | after K units | cosine of d₁ between images | vector-arithmetic error (1 = no help) |
|---|---|---|---|---|
| hflip | 0.24 | – | 0.00 | 1.01 |
| fade ×0.8 | 0.09 | 0.43 (k=5) | 0.07 | 0.91–0.98 |
| shift 8% | 0.31 | 1.15 (k=5) | 0.01 | 0.81–1.00 |
| scale ×0.85 | 0.71 | 2.20 (k=5) | 0.45 | 0.65–0.73 |
| rotate 15° | 1.04 | peak 1.80 at 60°, back to 1.38 at 90° | 0.27 | 0.85–0.99 |

- **An edit's direction depends on the image.** The one-step vector d₁ for the same transform points in nearly unrelated directions on different images: cosine ≈ 0 for shift, fade and flip, and only 0.27 for rotation and 0.45 for scale. Because of this, adding the average edit vector to a new image barely beats doing nothing (last column). That result is still saved but no longer plotted.
- **Trajectories curve.** For rotation, cos(d_k, d₁) falls to 0.32 and ‖d_k‖ / (k‖d₁‖) to 0.24. Chained steps don't add up linearly.
- **The horizontal flip is almost invisible to DINO.** DINO was trained with flip augmentation, so a mirrored image moves only 0.24 units, about 1/8 of the decoding error. A left-facing → right-facing change cannot be decoded through this embedding with *any* decoder.
- **Recommended definition:** measure a unit per image, as its displacement in bank NN units (or in decoding-error units). It is not a fixed vector. An edit is only decodable if its size is around the decoding error (about 2 units) or more. Among the edits tested, only rotation ≥ 45° and scale ≥ 3 steps get close.

### Do k units stay on the manifold?

![manifold vs k](../../outputs/bank_geometry/figs/q2_manifold_vs_k.png)

For each k, the 100 edited embeddings are compared with 100 random bank embeddings: C2ST AUC averaged over 5 bank draws, plus the convex-hull residual. The k = 0 AUC (0.54) is the small-sample baseline for the unedited stimuli.

| edit | C2ST AUC vs bank, real edits, k = 1 → max k | hull residual at max k (units; 0.55 at k = 0) |
|---|---|---|
| hflip | 0.53 | 0.57 |
| fade | 0.52 → 0.61 | 0.60 |
| shift | 0.56 → 0.88 | 0.88 |
| scale | 0.69 → 0.87 (k=2) → 0.99 | 1.33 |
| rotate | 0.75 → 0.87 (k=3–4) → 0.69 at 90° | 0.81 (peak 0.93) |

- **Real edited images leave the bank's coverage as k grows**, even though they are real images. Rotation and scale at k ≥ 3 reach AUC 0.87–0.99. At 90° the rotation comes back closer to the bank (AUC 0.69). Fade and flip stay at the baseline. Because the edited images are realistic but unlike anything in the bank, these metrics measure *bank coverage*, not realism.
- **Linear extrapolation leaves the manifold quickly.** For z₀ + k·mean d₁ with rotation, AUC is 0.96 by k = 2 and ≥ 0.995 from k = 3, and the hull residual reaches 3.2 units. The generator round trip agrees: errors of 3–4 units for k ≥ 3.

### Could the bank posterior produce them?

![leave region out](../../outputs/bank_geometry/figs/q2_leave_region_out.png)

**Leave-region-out on real neural data.** For each target, remove every bank image within radius r of the true embedding and rerun the 10-fold posterior:

| exclusion radius (units) | cos | r²_tot | top-1 | top-5 | candidates removed per target |
|---|---|---|---|---|---|
| 0 | 0.693 | 0.494 | 13.2% | 45.4% | 0 |
| 1 | 0.689 | 0.484 | 12.6% | 42.2% | 33 |
| 1.5 | 0.662 | 0.438 | 9.0% | 37.8% | 81 |
| 2 | 0.608 | 0.355 | 4.6% | 29.6% | 141 |
| 3 | 0.398 | 0.046 | 0.2% | 6.4% | 946 |
| ridge (unaffected) | 0.602 | 0.367 | 13.0% | 40.6% | – |

- **The posterior is robust while nearby images remain within about 1 unit.**
- **At 2 units it is no better than ridge.** That is roughly one inter-stimulus spacing. It matches ridge on cosine and is worse on identification.
- **At 3 units it fails.**

Real 3–5-unit edits already sit 0.9–1.3 units from the bank's hull. So the bank posterior can reach *small* variants of things in the bank. It cannot reach genuinely new compositions, such as a green cow when the bank has no green cows (and the stimulus style is grayscale anyway).

![simulated decoding](../../outputs/bank_geometry/figs/q2_simulated_decoding.png)

**Simulated decoding.** For each edited embedding, firing rates are drawn from the encoding model plus its residual noise, then decoded with the bank posterior (bank only, solid line) and with ridge (dashed line). The figure shows the cosine between the decoded edit and the true edit, averaged over noise draws. The decoded edit is decoded z_k − decoded z₀; the true edit is z_k − z₀. A cosine of 1 means the decoded change points exactly the right way. The cosine ignores how much of the edit comes through.

| edit | bank posterior, k = 1 → max k | ridge, k = 1 → max k |
|---|---|---|
| rotate | 0.52 → 0.70 (peak) | 0.49 → 0.66 |
| scale | 0.47 → 0.65 | 0.44 → 0.68 |
| shift | 0.20 → 0.56 | 0.16 → 0.54 |
| fade | 0.08 → 0.35 | 0.08 → 0.28 |
| hflip | 0.15 | 0.15 |

- **Large edits come through in roughly the right direction.** Rotation and scale reach cosine 0.45–0.70.
- **Small edits are mostly lost in noise.** Fade and flip stay at 0.08–0.35.
- **The two decoders are close.** The posterior is slightly ahead for shift and fade.
- **Little of the edit's size comes through:** both decoders recover only 14–42% of the edit vector's length.
- **Telling k apart within a chain is near chance after k = 1.**

The simulated noise is matched to the model, because the encoder was fit on all 500 stimuli, so the absolute values are optimistic: posterior cosine to target is 0.94 here vs 0.69 out-of-fold. The comparison between methods still holds.

**Q2 answer.** Treat a unit of change as a per-image displacement, measured in NN or decoding-error units. With that measure:
1. Most single-step edits are smaller than the decoding error. A flip is about 1/8 of it.
2. Edited images stay realistic but leave the bank's coverage after a few units, and linear extrapolation doesn't produce realistic embeddings.
3. The bank posterior generalises only within about 1–1.5 units of existing bank images.

Compositional novelty needs a generative prior instead: neural-likelihood guidance inside the sampler, or a learned z50 prior, as the decoder bench README suggests.

---

## Q3: Which bank?

All conditions use bank-only candidates, so the training stimuli are not added and only the bank differs.

![bank size and content](../../outputs/bank_geometry/figs/q3_bank_size_and_content.png)

The figure shows cosine and top-5 identification against bank size. Random 16k subsets are drawn as a line with error bars; each of the other banks is a single marker.

| bank | size | cos | top-5 | NN ratio | in-style fraction | oracle top-1 |
|---|---|---|---|---|---|---|
| 16k subset (mean of 3 seeds) | 300 | 0.634 | 34.6% | 1.19 | 1.00 | 29% |
| 16k subset | 1,000 | 0.673 | 39.2% | 1.21 | 1.00 | 54% |
| 16k subset | 3,000 | 0.684 | 42.5% | 1.22 | 1.00 | 71% |
| 16k subset | 8,000 | 0.688 | 44.2% | 1.08 | 1.00 | 84% |
| **16k** | 15,901 | **0.695** | **46.8%** | **1.05** | 1.00 | 89% |
| Tiny-ImageNet raw | 3,000 | 0.329 | 16.8% | 2.19 | 0.12 | 19% |
| Tiny-ImageNet grayscale | 3,000 | 0.337 | 17.4% | 2.17 | 0.12 | 18% |
| Tiny-ImageNet cut-out (gray, white background, centred) | 3,000 | 0.434 | 18.2% | 1.76 | 0.56 | 24% |
| 16k + ImageNet, any variant, mixture prior | 18,901 | 0.695 | 46.8–47.0% | 1.05 | – | 89% |
| 16k + ImageNet cut-outs inside the 16k manifold (1,687 kept) | 17,588 | 0.695 | 47.4% | 1.05 | 1.00 | 89% |
| diffusion-model samples (E(G(z)) of 5k bank z) | 5,000 | 0.610 | 38.6% | 1.47 | 0.61 | 52% |
| 16k + diffusion-model samples, mixture prior | 20,901 | 0.696 | 47.4% | 1.06 | – | 89% |

Column definitions:
- **In-style fraction:** the share of a bank's images that fall inside the 16k bank's manifold (precision against the 16k).
- **NN ratio:** the median distance from the decoded outputs to their nearest image in the bank, divided by the same median for the true targets. 1 means the outputs sit as close to the bank as the real stimuli do.

![bank PC scatter](../../outputs/bank_geometry/figs/q3_bank_pc_scatter.png)

- **Bank size:** cosine saturates by about 3k, but top-5 still gains about 3 points per doubling.
- **ImageNet occupies a different region:**
  - A classifier separates the ImageNet variants from the 16k almost perfectly: AUC 0.999 for raw and grayscale, 0.998 for cut-outs. It separates the 500 targets from the 16k only at chance level (AUC 0.54).
  - Grayscale alone changes nothing.
  - Cut-outs help (in-style fraction 0.12 → 0.56) but are still far below a same-size 16k subset (cosine 0.43 vs 0.68). Low-resolution 64 px sources and imperfect segmentation are partly to blame.
- **Mixtures:** cross-validation sets the 16k weight to 0.97–1.0 in every fold, so ImageNet is effectively ignored. Filtering to in-style ImageNet images gives top-5 47.4% vs 46.8%, within noise (standard error ±2.2 pts).
- **Diffusion-model samples** are better than ImageNet but worse than real stimulus-set images, partly because this checkpoint is imprecise (round-trip error 2 units).

**Q3 answer.** Use the 16k bank.
- **It already covers the 500 viewing stimuli.** The target-to-bank distance equals the bank's own spacing, and the nearest bank image identifies the stimulus 89% of the time.
- **Off-style candidates only dilute the posterior**, and the CV-tuned prior learns to ignore them.
- **If you grow the bank, only in-style images help:** more stimulus-set-style images, or filtered and stylised high-resolution ImageNet. The gain will be small for viewing data.
- **Imagery is untested.** Whether imagery needs a broader prior can't be tested with these files.

---

## Caveats

- **Diffusion checkpoint:** `ckpt_step_0002500` of the meanpatch finetune (EMA), halfway through the 5,000-step run. Real embeddings come back with error 2.0 units and cosine 0.74, so the generator is coarse. That limits how finely the round-trip test can tell conditions apart and handicaps the diffusion-sampled bank. Rerun `dbm_cycle.py` with the final checkpoint.
- **Round-trip error is affected by the input's norm** (see Q1-C). Compare conditions by cosine, or by error relative to distance from the mean.
- **"ImageNet" here is Tiny-ImageNet:** 3,000 images at 64 px, with u2netp cut-outs that sometimes fail. `data/imagenet64` on the server would be the better source, at larger N.
- **The Q2 edits are PIL transforms, not semantic edits.**
- **Simulated decoding is model-matched** (see Q2). Use it to compare methods, not as absolute numbers.
- **Single seeds throughout.** Top-1 standard error is about ±1.6 pts and top-5 about ±2.2 pts.

## Not run yet: semantic edits (NanoBanana)

`nanobanana_edits.py` + `nanobanana_edits.json` cover 4 generic families: viewpoint yaw, elongation, stripes, add-a-copy. A `face_yaw` family is also included; fill its `bases` with face stimulus indices. Each family is a chain of k edits on the same 100 bases, converted to grayscale at 224 px, then embedded to `sets/edits_nb.npz`. `q2_composition.py` then includes them automatically.

**API key:** `export GEMINI_API_KEY=...`, or put the key alone in `outputs/bank_geometry/GEMINI_API_KEY` (git-ignored).

```bash
python -m analysis.bank_geometry.nanobanana_edits --dry-run        # list requests, no calls
python -m analysis.bank_geometry.nanobanana_edits --max-bases 5    # small paid test; check the images
python -m analysis.bank_geometry.nanobanana_edits                  # full spec: 100 bases x 14 units
python -m analysis.bank_geometry.q2_composition
```

The model id (`gemini-2.5-flash-image`) and the REST format in `edit_image()` were written from memory of the Gemini API and haven't been called yet. Run the 5-base test first.

## Reproduce

`PYTHON=python DBM_CKPT=latest ./analysis/bank_geometry/run_all.sh` (resumable). Its steps:
- decoder-bench predictions
- embeddings
- diffusion round trip and diffusion-sampled bank
- Q1–Q3

To redraw the figures only, from the saved results: `python -m analysis.bank_geometry.q1_convexity --replot` and `python -m analysis.bank_geometry.q2_composition --replot`. The Q2 replot computes the C2ST AUC vs bank if it is missing from `q2_results.json`.

Files:
- `embed.py`: image → z50, with the PCA recovered from the saved latents
- `geometry.py`: metrics
- `posterior.py`: generalised bank posterior with mixture priors, region exclusion and weight diagnostics; it reproduces `bayes_bank` to 1e-6
- `build_imagesets.py`
- `q1_convexity.py`, `q2_composition.py`, `q3_bank_choice.py`
- `dbm_cycle.py`
- `nanobanana_edits.py`
