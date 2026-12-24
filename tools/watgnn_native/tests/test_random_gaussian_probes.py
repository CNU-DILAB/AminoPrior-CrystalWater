from __future__ import annotations

import copy
import os
import random
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "watgnn_upstream"))
sys.path.insert(0, str(ROOT))
import watgnn_random_probe as rp

DATA = Path(os.environ.get("DATA_ROOT", ROOT / "data")) / "test"
CONFIG = {"probe_mode": "random_gaussian", "random_probes_per_residue": 4, "random_probe_sigma": 0.0,
          "random_probe_label_cutoff": 2.5, "crop": True, "crop_radius": 15.0, "random_rotation": True}


def synthetic(n=40):
    g = torch.Generator().manual_seed(0)
    return {"pos_list": torch.randn((n, 3), generator=g) * 6, "resno_list": torch.arange(n) // 4,
            "loss_mask_list": (torch.arange(n) % 2 == 0).float(), "water_pos": torch.randn((9, 3), generator=g) * 6}


class RandomProbeTests(unittest.TestCase):
    def test_count_anchor_and_distribution_ignore_waters(self):
        data = synthetic()
        rp.attach_random_probes(data, CONFIG, generator=torch.Generator().manual_seed(1))
        other = synthetic()
        other["water_pos"] = torch.empty((0, 3))
        rp.attach_random_probes(other, CONFIG, generator=torch.Generator().manual_seed(1))
        self.assertTrue(torch.equal(torch.nan_to_num(data[rp.KEY]), torch.nan_to_num(other[rp.KEY])))
        out = rp.build_random_probe_data(data, CONFIG)
        self.assertEqual(len(out["pos"]), 4 * 10)
        self.assertTrue((data["loss_mask_list"][out["anchor_index"]] == 1).all())
        eligible = torch.nonzero(data["loss_mask_list"] > .5).flatten()
        nearest = eligible[torch.cdist(out["pos"], data["pos_list"][eligible]).argmin(1)]
        self.assertTrue(torch.equal(nearest, out["anchor_index"]))
        self.assertEqual(int(rp.build_random_probe_data(other, CONFIG)["n_water"].sum()), 0)
        dist = torch.cdist(out["pos"], data["water_pos"]).min(1).values
        self.assertTrue(torch.equal(out["n_water"].flatten() > .5, dist <= 2.5))

    def test_fixed_sigma_and_generator_reproducibility(self):
        a, b = synthetic(), synthetic()
        cfg = dict(CONFIG, random_probe_sigma=30.0)
        rp.attach_random_probes(a, cfg, generator=rp.structure_generator("X/watgnn.pdb", 42))
        rp.attach_random_probes(b, cfg, generator=rp.structure_generator("X/watgnn.pdb", 42))
        pa, pb = rp.build_random_probe_data(a, cfg)["pos"], rp.build_random_probe_data(b, cfg)["pos"]
        self.assertTrue(torch.equal(pa, pb))
        self.assertGreater(float((pa - a["pos_list"].mean(0)).std()), 20.0)

    def test_missing_offsets_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "attach_random_probes"):
            rp.build_random_probe_data(synthetic(), CONFIG)

    @unittest.skipUnless(DATA.is_dir(), "native RED30 data unavailable")
    def test_offsets_follow_upstream_crop_rotation_and_probe_graph(self):
        from watgnn_input import read_paths
        from watgnn_input_preprocess import get_probe, merge_pdb_dicts, transform

        path = sorted(DATA.glob("*/watgnn.pdb"))[0]
        full = read_paths([[str(path), None]], water_cutoff=4.5, grid_start=-4.5, interval=4.5, n_grid=2)
        rp.attach_random_probes(full, CONFIG, generator=torch.Generator().manual_seed(3))
        whole = get_probe(full, config=CONFIG)
        n_res = int(torch.unique(full["resno_list"]).numel())
        self.assertEqual(int(whole["probe_mask_list"].sum()), 4 * n_res)
        random.seed(0); np.random.seed(0); torch.manual_seed(0)
        crop = transform(copy.deepcopy(full), config=CONFIG)
        merged = merge_pdb_dicts([crop])
        probe = get_probe(merged, config=CONFIG)
        n_atm = len(merged["pos_list"])
        n_prb = int(probe["probe_mask_list"].sum())
        self.assertGreater(n_prb, 0)
        self.assertLess(n_prb, 4 * n_res)
        links = probe["probe_link_list"].reshape(-1, 2, 2)[:, 0]
        self.assertTrue((merged["loss_mask_list"][links[:, 0]] == 1).all())
        # rotation preserves the probe-anchor distance and the probe-water labels
        pos = probe["pos_list"][n_atm:]
        dist = torch.cdist(pos, merged["water_pos"]).min(1).values
        self.assertTrue(torch.equal(probe["n_water_list"][n_atm:].flatten() > .5, dist <= 2.5))
        offsets = (pos - merged["pos_list"][links[:, 0]]).norm(dim=1)
        valid = torch.isfinite(full[rp.KEY]).all(-1)
        self.assertLessEqual(float(offsets.max()), float(full[rp.KEY][valid].norm(dim=1).max()) + 1e-3)


if __name__ == "__main__":
    unittest.main()
