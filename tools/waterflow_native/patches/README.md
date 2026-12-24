# Official Code Patches

The supplied ZIP remains the upstream reference. Its two training entry
points accept an optional `epoch_end` callback. A true return
breaks the epoch loop normally, preserving cleanup and checkpoint selection.
The flow loop also writes a periodic-format checkpoint at the stopping epoch.
With the callback of this repository, it overwrites `last.pt` after every completed epoch.
Flow checkpoint writes use a temporary file and atomic replacement so a failed
write cannot destroy the previous saved checkpoint.
The flow entrypoint also accepts an optional `forward_check` batch callback.
This repository supplies a single-process preview of the same dataset/batch sampler;
direct official execution retains its original startup-check implementation.

The launcher of this repository supplies the validation-loss callback; direct official
training without a callback retains its original checkpoint schedule. Model, loss,
optimizer and scheduler implementations are unchanged. The adjacent patches
record every difference from the ZIP and are checked by the integrity test.

The ESM3 embedding generator also uses the same sanitized Biotite residue
segmentation as the training/inference graphs. A global deduplication of
chain/residue/insertion IDs incorrectly merges distinct residue variants at
the same position. Only the expected sequence/count calculation is corrected;
no atoms, samples or ESM3 output rows are dropped, padded or fabricated.

The dynamic KNN builder explicitly passes one shared batch size derived from
both node sets. Isolated-water queries can omit the last graph even though
the source protein nodes still include it. Inferring separate CSR pointers
from the two maximum batch IDs then gives different pointer lengths in PyG.
The patch preserves graph IDs, nearest-neighbour direction, k, radius policy,
and graph isolation; it does not remove the confidence model's KNN fallback.

Two Git metadata files of the upstream repository, `.gitignore` and
`.gitattributes`, are left out of `tools/waterflow/WaterFlow-main/`. The first would
hide `figures/` and the second would route the Git LFS pointer files in
`checkpoints/` through LFS when this folder is placed under Git. Both remain in
the ZIP, and the integrity test checks that they are the only omitted files.
