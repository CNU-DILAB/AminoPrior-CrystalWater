from __future__ import annotations

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "watgnn_upstream"))
sys.path.insert(0, str(ROOT))

import watgnn_native.train_watgnn_pdb as training
from watgnn_input import read_paths
from watgnn_input_preprocess import get_probe, merge_pdb_dicts
from watgnn_residue_grid import GridProbeBudgetError, select_residue_probes


CONFIG = {"probe_mode": "grid_residue", "grid_probes_per_residue": 4, "n_grid": 2}


def native_fixture(directory, n_grid=2):
    path = directory / "two_alanines.pdb"
    lines = []
    serial = 1
    for residue, offset in ((1, 0.), (2, 4.)):
        for name, element, xyz in (("N", "N", (0., 0., 0.)), ("CA", "C", (1.4, .2, 0.)),
                                  ("C", "C", (2.4, 1., 0.)), ("O", "O", (2.5, 2.2, 0.)),
                                  ("CB", "C", (1.5, -1.2, .2))):
            x, y, z = xyz
            lines.append(f"ATOM  {serial:5d} {name:^4s} ALA A{residue:4d}    "
                         f"{x+offset:8.3f}{y:8.3f}{z:8.3f}{1.:6.2f}{10.:6.2f}          {element:>2s}\n")
            serial += 1
    for residue, xyz in enumerate(((1., 3.2, 0.), (4., 4., .2)), 1):
        x, y, z = xyz
        lines.append(f"HETATM{serial:5d}  O   HOH W{residue:4d}    "
                     f"{x:8.3f}{y:8.3f}{z:8.3f}{1.:6.2f}{10.:6.2f}           O  \n")
        serial += 1
    path.write_text("".join(lines) + "END\n")
    return read_paths([[str(path), None]], grid_start=-4.5, interval=4.5, n_grid=n_grid)


class ResidueGridTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.native = native_fixture(Path(self.folder.name))

    def assert_values_equal(self, a, b):
        self.assertEqual(set(a), set(b))
        for key in a:
            if torch.is_tensor(a[key]):
                self.assertTrue(torch.equal(a[key], b[key]), key)
            else:
                self.assertEqual(a[key], b[key], key)

    def test_four_per_active_residue_not_per_atom(self):
        full = get_probe(self.native, config={"probe_mode": "grid"})
        reduced = get_probe(self.native, config=CONFIG)
        self.assertEqual(int(full["probe_mask_list"].sum()), 16)
        self.assertEqual(int(reduced["probe_mask_list"].sum()), 8)
        for residue in self.native["resno_list"].unique():
            self.assertEqual(int(((reduced["resno_list"] == residue) &
                                 (reduced["probe_mask_list"] > .5)).sum()), 4)

    def test_coordinates_features_and_both_label_channels_are_original_subsets(self):
        full = get_probe(self.native, config={"probe_mode": "grid"})
        chosen = select_residue_probes(full, 4)
        self.assertEqual(chosen.tolist(), [10, 12, 14, 17, 18, 20, 22, 25])
        reduced = get_probe(self.native, config=CONFIG)
        keep = torch.cat((torch.arange(10), chosen))
        for key in ("pos_list", "grid_diff", "resno_list", "polar_vec_list", "axis_list", "charge_list",
                    "hyb_list", "n_water_list", "n_water_int_list", "n_water_analysis_int", "neigh_water_diff",
                    "n_water_ww_list", "n_water_ww_int_list", "n_water_analysis_ww_int", "neigh_water_diff_ww"):
            self.assertTrue(torch.equal(reduced[key], full[key][keep]), key)
        self.assertTrue(torch.equal(reduced["bond_list"], self.native["bond_list"]))
        self.assertTrue(torch.equal(reduced["water_pos"], self.native["water_pos"]))
        self.assertEqual(reduced["atmname_list"], [full["atmname_list"][i] for i in keep])

    def test_links_are_remapped_bidirectionally_to_original_anchors(self):
        full = get_probe(self.native, config={"probe_mode": "grid"})
        chosen = select_residue_probes(full)
        reduced = get_probe(self.native, config=CONFIG)
        links = {tuple(edge) for edge in reduced["probe_link_list"].tolist()}
        for offset, old_node in enumerate(chosen.tolist()):
            incoming = full["probe_link_list"][full["probe_link_list"][:, 1] == old_node]
            anchor = int(incoming[0, 0])
            new_node = 10 + offset
            self.assertIn((anchor, new_node), links)
            self.assertIn((new_node, anchor), links)
        self.assertEqual(len(links), 16)
        self.assertLess(int(reduced["probe_link_list"].max()), len(reduced["pos_list"]))

    def test_selection_does_not_use_native_waters_or_labels(self):
        other = copy.deepcopy(self.native)
        other["water_pos"] = torch.empty((0, 3))
        for key in ("n_water_list", "n_water_int_list", "n_water_analysis_int", "neigh_water_diff",
                    "n_water_ww_list", "n_water_ww_int_list", "n_water_analysis_ww_int", "neigh_water_diff_ww"):
            other[key].zero_()
        a, b = get_probe(self.native, CONFIG), get_probe(other, CONFIG)
        self.assertTrue(torch.equal(a["pos_list"], b["pos_list"]))
        self.assertTrue(torch.equal(a["probe_link_list"], b["probe_link_list"]))

    def test_context_only_residue_gets_no_probes(self):
        self.native["loss_mask_list"][:5] = 0
        reduced = get_probe(self.native, CONFIG)
        mask = reduced["probe_mask_list"] > .5
        self.assertEqual(int(mask.sum()), 4)
        self.assertEqual(reduced["resno_list"][mask].unique().tolist(), [1])

    def test_zero_active_atoms_keeps_protein_and_empty_edge_shape(self):
        self.native["loss_mask_list"].zero_()
        reduced = get_probe(self.native, CONFIG)
        self.assertTrue(torch.equal(reduced["pos_list"], self.native["pos_list"]))
        self.assertEqual(reduced["probe_link_list"].shape, (0, 2))
        self.assertEqual(int(reduced["probe_mask_list"].sum()), 0)

    def test_merged_proteins_keep_separate_residue_budgets_and_entities(self):
        data = merge_pdb_dicts([copy.deepcopy(self.native), copy.deepcopy(self.native)])
        reduced = get_probe(data, CONFIG)
        mask = reduced["probe_mask_list"] > .5
        self.assertEqual(int(mask.sum()), 16)
        for residue in data["resno_list"].unique():
            self.assertEqual(int(((reduced["resno_list"] == residue) & mask).sum()), 4)
        self.assertEqual(len(reduced["ent_list"]), len(reduced["pos_list"]))

    def test_nondefault_grid_size_still_keeps_four(self):
        data = native_fixture(Path(self.folder.name), n_grid=3)
        self.assertEqual(data["grid_diff"].shape[1], 18)
        self.assertEqual(int(get_probe(data, CONFIG)["probe_mask_list"].sum()), 8)

    def test_alternate_quota_and_insufficient_budget(self):
        self.assertEqual(int(get_probe(self.native, dict(CONFIG, grid_probes_per_residue=3))["probe_mask_list"].sum()), 6)
        for quota in (0, -1, 2.5, 9):
            with self.subTest(quota=quota), self.assertRaises(GridProbeBudgetError):
                get_probe(self.native, dict(CONFIG, grid_probes_per_residue=quota))

    def test_nonbinary_mask_is_rejected(self):
        self.native["loss_mask_list"][0] = .5
        with self.assertRaisesRegex(GridProbeBudgetError, "binary"):
            get_probe(self.native, CONFIG)

    def test_existing_grid_behavior_and_inputs_remain_unchanged(self):
        before = copy.deepcopy(self.native)
        old = get_probe(self.native)
        with patch("watgnn_amino_prior.get_amino_prior_generator", side_effect=AssertionError("No amino model allowed")):
            get_probe(self.native, CONFIG)
        self.assert_values_equal(self.native, before)
        self.assert_values_equal(old, get_probe(self.native, {"probe_mode": "grid"}))

    def test_rotation_does_not_change_selected_original_grid_indices(self):
        rotated = copy.deepcopy(self.native)
        rot = torch.tensor([[0., 1., 0.], [-1., 0., 0.], [0., 0., 1.]])
        for key in ("pos_list", "water_pos", "grid_diff", "polar_vec_list", "axis_list",
                    "neigh_water_diff", "neigh_water_diff_ww"):
            rotated[key] = torch.matmul(rotated[key], rot)
        a, b = get_probe(self.native, CONFIG), get_probe(rotated, CONFIG)
        self.assertTrue(torch.allclose(torch.matmul(a["pos_list"], rot), b["pos_list"]))
        self.assertTrue(torch.equal(a["probe_link_list"], b["probe_link_list"]))

    def test_cli_config_needs_no_amino_checkpoint(self):
        with patch.object(sys, "argv", ["train", "--probe-mode", "grid_residue", "--device", "cpu"]):
            args = training.parse_args()
        config = training.configure({}, args, torch.device("cpu"))
        self.assertEqual(config["grid_probes_per_residue"], 4)
        self.assertIsNone(config["amino_model_path"])
        self.assertEqual(config["probe_mode"], "grid_residue")

    def test_checkpoint_protocol_cannot_switch_mode_or_grid_budget(self):
        training.validate_probe_count_config(CONFIG, CONFIG)
        for previous in ({}, dict(CONFIG, grid_probes_per_residue=3), dict(CONFIG, n_grid=3),
                         {"probe_mode": "amino_prior"}):
            with self.subTest(previous=previous), self.assertRaisesRegex(ValueError, "new RUN_DIR"):
                training.validate_probe_count_config(previous, CONFIG)
        training.validate_probe_count_config({}, {"probe_mode": "grid"})

    def test_bare_checkpoint_and_incompatible_run_are_rejected(self):
        model = torch.nn.Linear(1, 1)
        optimizer = torch.optim.Adam(model.parameters())
        scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, .99)
        path = Path(self.folder.name) / "bare.dict"
        torch.save(model.state_dict(), path)
        with self.assertRaisesRegex(ValueError, "full .pt checkpoint"):
            training.load_state(path, model, optimizer, scheduler, torch.device("cpu"), CONFIG)
        protocol = Path(self.folder.name) / "protocol.json"
        text = json.dumps({"config": {"probe_mode": "grid"}})
        protocol.write_text(text)
        with patch.object(sys, "argv", ["train", "--run-dir", self.folder.name, "--device", "cpu", "--probe-mode", "grid_residue"]):
            args = training.parse_args()
        with patch.object(training, "parse_args", return_value=args), \
             patch.object(training, "import_upstream", return_value=({}, None, None, None, None)):
            with self.assertRaisesRegex(ValueError, "new RUN_DIR"):
                training.main()
        self.assertEqual(protocol.read_text(), text)

    def test_budget_errors_are_not_silently_skipped(self):
        with self.assertRaises(GridProbeBudgetError):
            training.propagate_probe_budget_error(GridProbeBudgetError("budget"), CONFIG)
        training.propagate_probe_budget_error(ValueError("malformed unrelated input"), CONFIG)

    def test_native_model_forward_backward_and_optimizer_step(self):
        from watgnn_config import config
        from watgnn_models import Model

        settings = dict(copy.deepcopy(config), **CONFIG, device=torch.device("cpu"), debug=False)
        model = Model(settings)
        optimizer = torch.optim.Adam(model.parameters(), lr=.001)
        pred, loss, _ = model(self.native, pdb_path="temporary-test.pdb", save_input=False)
        self.assertTrue(torch.isfinite(loss).item())
        self.assertEqual(pred["n_water_pred"].shape, (18, 2))
        loss.backward()
        gradients = [p.grad for p in model.parameters() if p.grad is not None]
        self.assertTrue(gradients)
        self.assertTrue(all(torch.isfinite(g).all().item() for g in gradients))
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        model.eval()
        with torch.no_grad():
            pred, loss, _ = model(self.native, pdb_path="temporary-test.pdb", save_input=False)
        self.assertTrue(torch.isfinite(loss).item())
        self.assertTrue(torch.isfinite(pred["pred_vecs"]).all().item())


if __name__ == "__main__":
    unittest.main()
