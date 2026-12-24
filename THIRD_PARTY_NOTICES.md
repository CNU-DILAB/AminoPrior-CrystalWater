# Third-party code

This repository redistributes three existing predictors with the changes listed in
[docs/DETAILS.md](docs/DETAILS.md#third-party-code-and-changes).
Their authors hold the copyright of the original code; please cite their papers when using it.

## SuperWater

- Location: `tools/superwater/source/`
- Source: https://github.com/xiaohan-kuang/SuperWater
- Licence: MIT, Copyright (c) 2025 Xiaohan Kuang. The licence text is in `tools/superwater/source/LICENSE`.

## WatGNN

- Location: `tools/watgnn_upstream/`
- Source: https://github.com/shadow1229/WatGNN
- Licence: declared as "MIT License" in `tools/watgnn_upstream/pyproject.toml`. The copy used here
  did not include a separate licence file.
- Reference: S. Park, "Water position prediction with SE(3)-Graph Neural Network", bioRxiv (2024).
- Requires the SE3Transformer fork at https://github.com/shadow1229/SE3Transformer (not included).

## WaterFlow

- Location: `tools/waterflow/WaterFlow-main/` (four files patched; the diffs are in
  `tools/waterflow_native/patches/`). The unmodified archive is not included.
- Version: archive of commit `8fe20d965b20abb631560d75d3499d2ade489f1a`
- Licence: the archive contains no licence file or licence statement.
- Reference: Srivastava V, Mai H, Collins M, Holton JM, Wall ME, Wankowicz SA. "WaterFlow:
  Prediction of Ordered Water Molecule Positions on Protein Structures". bioRxiv,
  doi: 10.64898/2026.08.26.747373.
- The four `checkpoints/*/*.pt` files in the archive are Git LFS pointer files, not model weights.
- The ESM3-open encoder weights are not included; they are downloaded through the `esm` package
  under their own licence.
