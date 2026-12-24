from __future__ import annotations

import copy
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "watgnn_upstream"))
sys.path.insert(0, str(ROOT))
import watgnn_amino_prior as prior
import watgnn_native.train_watgnn_pdb as training
from watgnn_native.train_watgnn_pdb import propagate_probe_budget_error, validate_probe_count_config


class FakeFrozenModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.offset = torch.nn.Parameter(torch.tensor(0.))
        self.calls = 0
        self.eval().requires_grad_(False)

    def forward(self, atoms, atom_mask, aa_type, candidates, candidate_mask):
        if torch.is_grad_enabled() or self.training:
            raise AssertionError("Amino model must remain frozen during WatGNN training")
        self.calls += 1
        logits = torch.linspace(-2., 2., candidates.shape[1]).expand(len(atoms), -1)
        return {"coords": candidates + self.offset, "logits": logits}


def fake_generator(mode="match_grid", queries=128):
    g = prior.AminoPriorProbeGenerator.__new__(prior.AminoPriorProbeGenerator)
    g.device = torch.device("cpu")
    g.batch_size = 2
    g.probes_per_residue = 4
    g.count_mode = mode
    g.label_cutoff = 2.5
    g.config = SimpleNamespace(max_atoms=64, aa_vocab_size=20)
    g.candidate_config = {"num_candidates": queries, "directions_per_atom": 16,
                          "shell_radii": [2.4, 2.8, 3.2, 3.8], "min_atom_distance": .5}
    g._directions = {}
    g.model = FakeFrozenModel()
    return g


def synthetic_atoms(grid_points=4):
    return {"pos_list": torch.tensor([[float(i % 4), float(i // 4) * 5., 0.] for i in range(9)]),
            "resno_list": torch.tensor([0, 0, 0, 0, 1, 1, 1, 2, 2]),
            "res_list": torch.zeros(9, dtype=torch.long),
            "loss_mask_list": torch.tensor([1., 0., 1., 1., 0., 1., 0., 0., 0.]),
            "atmname_list": ["N", "CA", "O", "O", "CA", "N", "C", "CA", "C"],
            "grid_diff": torch.zeros(9, grid_points, 3),
            "water_pos": torch.tensor([[0., 3., 0.]])}


class ProbeCountTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_matches_grid_budget_per_residue(self):
        data = synthetic_atoms()
        gen = fake_generator()
        out = gen.generate_probe_data(data)
        self.assertEqual(len(out["pos"]), int(data["loss_mask_list"].sum()) * 4)
        self.assertEqual(torch.bincount(data["resno_list"][out["anchor_index"]], minlength=3).tolist(), [12, 4, 0])
        self.assertTrue((data["loss_mask_list"][out["anchor_index"]] == 1).all())
        self.assertFalse(out["pos"].requires_grad)
        self.assertTrue(all(p.grad is None and not p.requires_grad for p in gen.model.parameters()))

    def test_legacy_residue_count_and_nonpolar_fallback_preserved(self):
        data = synthetic_atoms()
        out = fake_generator("residue").generate_probe_data(data)
        self.assertEqual(len(out["pos"]), 12)
        self.assertEqual(torch.bincount(data["resno_list"][out["anchor_index"]], minlength=3).tolist(), [4, 4, 4])

    def test_crop_context_atoms_do_not_create_extra_probes(self):
        data = synthetic_atoms()
        data["loss_mask_list"][2:] = 0
        out = fake_generator().generate_probe_data(data)
        self.assertEqual(len(out["pos"]), 4)
        self.assertTrue((out["anchor_index"] == 0).all())

    def test_zero_eligible_atoms_skips_frozen_forward(self):
        data = synthetic_atoms()
        data["loss_mask_list"].zero_()
        gen = fake_generator()
        out = gen.generate_probe_data(data)
        self.assertEqual(out["pos"].shape, (0, 3))
        self.assertEqual(gen.model.calls, 0)

    def test_grid_size_is_derived_from_original_tensor(self):
        out = fake_generator().generate_probe_data(synthetic_atoms(grid_points=18))
        self.assertEqual(len(out["pos"]), 4 * 18)

    def test_missing_or_nonbinary_mask_is_rejected(self):
        for mode in ("missing", "fractional"):
            data = synthetic_atoms()
            if mode == "missing":
                del data["loss_mask_list"]
            else:
                data["loss_mask_list"][0] = .5
            with self.assertRaises(prior.ProbeBudgetError):
                fake_generator().generate_probe_data(data)

    def test_insufficient_query_slots_fail_without_truncation(self):
        with self.assertRaisesRegex(prior.ProbeBudgetError, "refusing to truncate or duplicate"):
            fake_generator(queries=2).generate_probe_data(synthetic_atoms())

    def test_insufficient_valid_predictions_fail(self):
        gen = fake_generator()
        prepare = gen._residue_inputs

        def masked(data):
            x = prepare(data)
            x["candidate_mask"][0, 2:] = 0
            return x

        gen._residue_inputs = masked
        with self.assertRaisesRegex(prior.ProbeBudgetError, "only 2 survived"):
            gen.generate_probe_data(synthetic_atoms())

    def test_empty_reference_does_not_change_budget(self):
        data = synthetic_atoms()
        data["water_pos"] = torch.empty(0, 3)
        out = fake_generator().generate_probe_data(data)
        self.assertEqual(len(out["pos"]), 16)
        self.assertEqual(int(out["n_water"].sum()), 0)

    def test_generator_cache_separates_modes_and_defaults_to_legacy(self):
        config = {"amino_model_path": "fake.pt", "device": "cpu"}
        with patch.dict(prior._GENERATOR_CACHE, {}, clear=True), patch.object(prior, "AminoPriorProbeGenerator", side_effect=[object(), object()]) as ctor:
            old = prior.get_amino_prior_generator(config)
            new = prior.get_amino_prior_generator(dict(config, amino_prior_count_mode="match_grid"))
            self.assertIsNot(old, new)
            self.assertIs(prior.get_amino_prior_generator(config), old)
            self.assertEqual([c.kwargs["count_mode"] for c in ctor.call_args_list], ["residue", "match_grid"])

    def test_old_protocol_cannot_silently_resume_as_matched(self):
        old = {"probe_mode": "amino_prior", "amino_prior_probes_per_residue": 4}
        new = dict(old, amino_prior_count_mode="match_grid", n_grid=2)
        with self.assertRaisesRegex(ValueError, "use a new RUN_DIR"):
            validate_probe_count_config(old, new)
        validate_probe_count_config(old, dict(old, amino_prior_count_mode="residue"))
        validate_probe_count_config(new, new)
        validate_probe_count_config({}, {"probe_mode": "grid"})

    def test_budget_errors_are_not_silently_skipped(self):
        config = {"probe_mode": "amino_prior", "amino_prior_count_mode": "match_grid"}
        with self.assertRaises(prior.ProbeBudgetError):
            propagate_probe_budget_error(prior.ProbeBudgetError("budget"), config)
        propagate_probe_budget_error(ValueError("other malformed input"), config)

    def test_checkpoint_metadata_checked_before_loading_weights(self):
        model = torch.nn.Linear(1, 1)
        optimizer = torch.optim.Adam(model.parameters())
        scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, .99)
        original = {k: v.clone() for k, v in model.state_dict().items()}
        config = {"probe_mode": "amino_prior", "amino_prior_count_mode": "match_grid", "n_grid": 2}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "old.pt"
            torch.save({"model": {k: torch.zeros_like(v) for k, v in original.items()},
                        "config": {"probe_mode": "amino_prior"}}, path)
            with self.assertRaisesRegex(ValueError, "count mode changed"):
                training.load_state(path, model, optimizer, scheduler, torch.device("cpu"), config)
            self.assertTrue(all(torch.equal(original[k], v) for k, v in model.state_dict().items()))
            torch.save(original, path)
            with self.assertRaisesRegex(ValueError, "full .pt checkpoint"):
                training.load_state(path, model, optimizer, scheduler, torch.device("cpu"), config)

    def test_existing_legacy_protocol_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "protocol.json"
            saved = '{"config": {"probe_mode": "amino_prior"}}\n'
            path.write_text(saved)
            argv = ["train", "--run-dir", folder, "--device", "cpu", "--probe-mode", "amino_prior",
                    "--amino-model-path", str(ROOT / "amino_prior" / "amino_model_md.pt")]
            with patch.object(sys, "argv", argv):
                args = training.parse_args()
            self.assertEqual(args.amino_prior_count_mode, "match_grid")
            with patch.object(training, "parse_args", return_value=args), patch.object(training, "import_upstream", return_value=({}, None, None, None, None)):
                with self.assertRaisesRegex(ValueError, "use a new RUN_DIR"):
                    training.main()
            self.assertEqual(path.read_text(), saved)

    def test_native_probe_graph_count_matches_original(self):
        from watgnn_input import read_paths
        from watgnn_input_preprocess import get_probe, merge_pdb_dicts

        with tempfile.TemporaryDirectory() as folder:
            pdb = Path(folder) / "tiny.pdb"
            rows = []
            serial = 1
            for resid, offset in ((1, 0.), (2, 4.)):
                for name, element, xyz in (("N", "N", (0., 0., 0.)), ("CA", "C", (1.4, .2, 0.)),
                    ("C", "C", (2.4, 1., 0.)), ("O", "O", (2.5, 2.2, 0.)), ("CB", "C", (1.5, -1.2, .2))):
                    x, y, z = xyz
                    rows.append(f"ATOM  {serial:5d} {name:^4s} ALA A{resid:4d}    "
                                f"{x+offset:8.3f}{y:8.3f}{z:8.3f}{1.:6.2f}{10.:6.2f}          {element:>2s}\n")
                    serial += 1
            rows.append(f"HETATM{serial:5d}  O   HOH W{1:4d}    {1.:8.3f}{3.2:8.3f}{0.:8.3f}{1.:6.2f}{10.:6.2f}           O  \nEND\n")
            pdb.write_text("".join(rows))
            native = read_paths([[str(pdb), None]], grid_start=-4.5, interval=4.5, n_grid=2)
            for data in (native, merge_pdb_dicts([copy.deepcopy(native), copy.deepcopy(native)])):
                old = get_probe(data, config={"probe_mode": "grid"})
                with patch.object(prior, "get_amino_prior_generator", return_value=fake_generator()):
                    new = get_probe(data, config={"probe_mode": "amino_prior"})
                self.assertEqual(int(old["probe_mask_list"].sum()), int(new["probe_mask_list"].sum()))
                for resid in data["resno_list"].unique():
                    a = int(((old["resno_list"] == resid) & (old["probe_mask_list"] > .5)).sum())
                    b = int(((new["resno_list"] == resid) & (new["probe_mask_list"] > .5)).sum())
                    self.assertEqual(a, b)

    @unittest.skipUnless((ROOT / "amino_prior" / "amino_model_md.pt").is_file(), "Real frozen checkpoint unavailable")
    def test_real_frozen_checkpoint_matches_budget_without_updates(self):
        gen = prior.AminoPriorProbeGenerator(ROOT / "amino_prior" / "amino_model_md.pt", ROOT / "amino_prior" / "amino_model.py", device="cpu", count_mode="match_grid")
        before = {k: v.clone() for k, v in gen.model.state_dict().items()}
        out = gen.generate_probe_data(synthetic_atoms())
        self.assertEqual(len(out["pos"]), 16)
        self.assertTrue(torch.isfinite(out["pos"]).all())
        self.assertFalse(gen.model.training)
        self.assertTrue(all(not p.requires_grad and p.grad is None for p in gen.model.parameters()))
        self.assertTrue(all(torch.equal(before[k], v) for k, v in gen.model.state_dict().items()))


if __name__ == "__main__":
    unittest.main()
