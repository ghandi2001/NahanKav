# NahanKav · نهان‌کاو

A local Persian RTL laboratory for investigating the geometry of a variational autoencoder trained on MNIST. The Python research modules work independently of the React dashboard.

## Open the existing experiment

Run from the repository root. The following serves the built UI and read-only API without downloading, training or changing experiments.

```sh
.venv/bin/python -m uvicorn backend.nahankav.api:app --host 127.0.0.1 --port 8013
```

Open [the dashboard](http://127.0.0.1:8013) or [the API schema](http://127.0.0.1:8013/docs). The model menu lists analyzed runs. The browser reads the selected run. Restart the server after replacing existing artifacts to clear the in-memory cache.

- **مجموعه داده** shows training and validation histograms and an indexed validation gallery. Choose a digit and inspect its original and reconstructed images.
- **آموزش مدل** shows the recorded training history. The overview metrics use the selected checkpoint. The lines show every epoch. Training is a separate CLI action.
- **فضای نهفته** allows pan, zoom, class selection, point inspection and switching between means and one seeded draw per posterior. Use the frame control to zoom out. The optional contours describe the fitted spread of validation means in the displayed original axes.
- **تحلیل ریاضی** shows sample covariance, encoder uncertainty, aggregate covariance, centroid distances, neighborhood mixing and validation coverage of training-fitted Gaussian regions.
- **تولید تصویر** decodes hand-selected coordinates or samples. The interactive random control clips independent Gaussian coordinates to the slider range. The report's seeded prior draws are unclipped.
- **درون‌یابی** decodes the segment between validation means. The strip runs from right to left. The portable report's strips run left to right as labeled.
- **گزارش آزمایش‌ها** offers a self-contained Persian HTML report, run JSON, metrics CSV, centroid distances CSV and interpolation paths with original source IDs. The HTML report can be printed from a browser.

## Matched 2D and 3D comparison

Open [مقایسهٔ مدل‌ها](http://127.0.0.1:8013/#comparison) to see both selected checkpoints, aligned validation curves, reconstructions of the same digits, per-class results, latent sensitivity and path lengths. On the latent page choose MNIST · VAE-3D, then چرخش سه‌بعدی and drag or focus the canvas and use arrow keys to rotate the posterior means. The PCA option projects onto two components learned on training codes. Neither view changes the coordinates used in the analysis.

From the repository root, recompute the comparison from the saved runs without retraining or downloading anything.

```sh
.venv/bin/python -m backend.nahankav.compare experiments/vae-20261229-085902 experiments/vae-20261229-153320
```

The two arguments must point to the completed 2D and 3D runs respectively. Both require analysis and individual report artifacts. Regenerate the comparison after regenerating a single report. This command checks the configurations, software, split, model source, checkpoints, validation IDs, labels and interpolation endpoints. It replays validation and writes a paired study to both research.html files and to experiments/comparison/. Only local experiment outputs are updated.

- comparison.html is the portable Persian report. comparison.json contains run provenance, metric histories, diagnostics and sampling settings.
- paired.csv holds validation MNIST source indices, digit labels and per-image mean-code pixel MSE for both checkpoints. Changes are 3D minus 2D. The percentile interval uses 2,000 paired resamples of validation images with fixed checkpoints. It excludes training and checkpoint selection variability.
- distances.csv contains all 45 centroid pairs in their native spaces. Compare rank correlations because dimensionality changes the distance scale.
- The Monte Carlo check averages 16 fresh draws per image, sharing the first two Gaussian noise coordinates across runs. Shuffling a single mean coordinate probes decoder sensitivity and can move a code off the learned distribution. The learned axes of different models are not aligned.
- For each requested digit transition, the same 25 pairs of source IDs define ten equal steps between posterior means. Pixel path length sums consecutive Euclidean distances in the 784-dimensional output. It does not measure perceptual quality.

The best 2D epoch was 19 and the best 3D epoch was 20. Both training runs used seed 42. The comparisons are descriptive validation results. Generalization across seeds and performance on the reserved official test data remain unmeasured.

## Install on a fresh machine

The validated runtime used CPython 3.13 on macOS ARM64 and Node 26. The baseline uses CPU. Untracked data and experiment artifacts stay on the original machine.

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install -r backend/requirements.txt
npm --prefix frontend ci
npm --prefix frontend run build
```

For hot reload, start the API as above and run `npm --prefix frontend run dev` in another terminal. Vite proxies /api to the local server. Fonts are bundled locally. The shadcn/ui button comes from the [new-york-v4 registry](https://ui.shadcn.com/r/styles/new-york-v4/button.json).

## Research workflow

Only download or train with explicit approval. The 2D and 3D runs are already complete. Do not repeat them when opening the dashboard.

| Operation | Command |
| --- | --- |
| Download MNIST and prepare the split | `.venv/bin/python -m backend.nahankav.dataset --download` |
| Revalidate and prepare from local MNIST | `.venv/bin/python -m backend.nahankav.dataset` |
| Train one new baseline | `.venv/bin/python -m backend.nahankav.train --train --config configs/baseline.json` |
| Train one new 3D comparison | `.venv/bin/python -m backend.nahankav.train --train --config configs/three-dimensional.json` |
| Analyze the most recent training directory | `.venv/bin/python -m backend.nahankav.analysis` |
| Export the latest analyzed experiment | `.venv/bin/python -m backend.nahankav.report` |

For a specific prior run, pass its directory as a pathlib.Path to `analysis.analyze` and `report.report`. These operations regenerate local analysis artifacts. Keep the matching data manifest and split. Each run contains a snapshot of the training sources, dependencies and configuration. best.pt contains the selected model weights, while last.pt includes optimizer and generator state at the final epoch. Only load trusted local checkpoints.

The prepared data split uses seed 42. For controlled repetitions vary the model seed independently while keeping the split seed fixed. Record epochs and optimizer updates when comparing batch sizes. Compare one variable at a time and repeat promising configurations with independent seeds. Device and dependency changes may affect results.

## Mathematical conventions

Let B be the actual batch size and d the latent dimension, either 2 or 3. Input tensors are float32 of shape [B,1,28,28] scaled by 255. The encoder flattens each sample, uses widths 256 and 128, and produces two [B,d] outputs. Labels are excluded from the objective.

```text
q(z | x) = N(μ, diag(exp(ℓ)))
z = μ + exp(ℓ / 2) ⊙ ε,    ε ~ N(0,I)
KL per coordinate = (μ² + expm1(ℓ) − ℓ) / 2
loss per image = sum over 784 BCE-with-logits terms + sum over d KL terms
```

The KL follows from taking the expected log density ratio and substituting E[(z−μ)²] = σ² and E[z²] = μ² + σ² coordinate by coordinate. Average over images, including smaller final batches. The grayscale soft-target reconstruction loss is a surrogate. Avoid interpreting it as an exact Bernoulli log likelihood for continuous intensities. Validation uses fixed noise across epochs. Displayed deterministic reconstructions use the posterior mean.

For class k, let A be the covariance of centers with divisor n. Sample covariance is nA/(n−1). The exact covariance of the equally weighted posterior mixture is A plus the average diagonal encoder variance. A diagonal per-image covariance permits correlated class centers. Classes can be non-Gaussian or multimodal.

Distances use full posterior means in the native coordinate system. Mahalanobis distance whitens by the pooled within-class sample covariance. Silhouette uses known digit labels. Neighborhood mixing excludes each query from its ten neighbors. The 95% ellipses show probability regions, not confidence intervals for centroids. Report coverage uses training-fitted Gaussians and validation observations. Q–Q plots diagnose radial deviations. Neither statistic proves multivariate normality.

The 2D dashboard shows native coordinates. For d=3 the API also provides a two-component PCA view fitted to training means. t-SNE is intentionally omitted for this low-dimensional baseline. Projected coordinates never enter the distance calculations. The official test split remains reserved for a future final evaluation, accessible via dataset.test_loader().

## Verification

```sh
.venv/bin/python -m pytest -q backend/tests
.venv/bin/ruff check backend
npm --prefix frontend run build
node frontend/check.mjs
```

Unit tests use synthetic inputs and make no network requests. The browser check requires a running local server, an analyzed experiment with generated report and installed Google Chrome. It visits all ten views when both runs are available at desktop and mobile widths, checks report assets and exercises downloads. It writes temporary screenshots outside the repository.
