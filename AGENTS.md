# NahanKav — نهان‌کاو

## Working agreements
- Inspect the workspace and applicable instructions before changing files. Preserve user edits.
- Work in isolated, testable features. Explain mathematical assumptions and identify the evidence for conclusions.
- Obtain explicit user approval before downloading MNIST or starting a training run. Approval for one run does not authorize later runs. Keep app startup, reads and tests offline. Never invent results or show sample metrics as measurements.
- Keep datasets, checkpoints, virtual environments, generated results and secrets out of Git. Do not publish or push without authorization.

## Research
- Use PyTorch and torchvision. Retain original source indices. Stratify validation from the official training set. Reserve official test data for final evaluation.
- Record data fingerprints, indices, seeds, software versions, model settings, device and metric definitions for each run. Validate tensors, losses and gradients. Use per-image sums averaged over examples.
- Distinguish posterior means, posterior samples and prior draws. Compute distances in original coordinates, never t-SNE. Separate fitted Gaussian probability regions from confidence intervals for means.
- Label assumptions and limits of inference. Track checkpoint identity and sampling parameters. Compare matched experiments.

## Development
- Keep the Python research code independent of FastAPI. Prefer offline unit tests with synthetic fixtures. Run .venv/bin/python -m pytest backend/tests and npm --prefix frontend run build after relevant changes.
- Use React, TypeScript, shadcn/ui and a dark gray Persian interface. Use RTL layout, LTR mathematical notation, standard Cartesian orientation and accessible keyboard controls. Verify responsive layouts and empty/error states.
- See README.md for the local workflow. Use explicit CLI operations for downloads and training.
