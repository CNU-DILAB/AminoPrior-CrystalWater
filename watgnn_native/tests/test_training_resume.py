from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

import watgnn_native.train_watgnn_pdb as training


EARLY_STOPPING = {"best_val_loss": 1.599236764563875, "best_epoch": 123, "early_stop_wait": 2}
CONFIG = {"probe_mode": "amino_prior", "amino_prior_count_mode": "match_grid", "n_grid": 2}


class TinyModel(torch.nn.Module):
    def __init__(self, config=None):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1))

    def forward(self, data, **kwargs):
        return None, self.weight.square().sum(), {}


def components():
    model = TinyModel()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.99)
    return model, optimizer, scheduler


class TrainingResumeTests(unittest.TestCase):
    def test_fresh_run_starts_with_empty_counters(self):
        self.assertEqual(training.restore_early_stopping(None, 0, {}), (float("inf"), 0, 0))

    def test_legacy_log_restores_exact_checkpoint_epoch(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "last.pt"
            rows = [{"epoch": 125, **EARLY_STOPPING},
                    {"epoch": 126, "best_val_loss": 1.4, "best_epoch": 126, "early_stop_wait": 0}]
            (path.parent / "train.jsonl").write_text(
                "\n".join(json.dumps(row) for row in rows) + '\n{"epoch":127'
            )
            self.assertEqual(training.restore_early_stopping(path, 125, {}),
                             (EARLY_STOPPING["best_val_loss"], 123, 2))

    def test_checkpoint_counters_work_without_log(self):
        self.assertEqual(training.restore_early_stopping(Path("unused/last.pt"), 125, EARLY_STOPPING),
                         (EARLY_STOPPING["best_val_loss"], 123, 2))

    def test_checkpoint_counters_take_precedence_over_log(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "last.pt"
            (path.parent / "train.jsonl").write_text(json.dumps({
                "epoch": 125, "best_val_loss": 9., "best_epoch": 100, "early_stop_wait": 25,
            }) + "\n")
            self.assertEqual(training.restore_early_stopping(path, 125, EARLY_STOPPING),
                             (EARLY_STOPPING["best_val_loss"], 123, 2))

    def test_missing_legacy_record_fails_instead_of_resetting_best(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "last.pt"
            (path.parent / "train.jsonl").write_text(json.dumps({"epoch": 124, **EARLY_STOPPING}) + "\n")
            with self.assertRaisesRegex(ValueError, "no matching record"):
                training.restore_early_stopping(path, 125, {})

    def test_invalid_counters_are_rejected(self):
        for change in ({"best_val_loss": float("nan")}, {"best_epoch": 126}, {"early_stop_wait": -1}):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "Invalid early-stopping"):
                training.restore_early_stopping(None, 125, dict(EARLY_STOPPING, **change))

    def test_checkpoint_round_trip_restores_optimizer_scheduler_and_counters(self):
        model, optimizer, scheduler = components()
        model(None)[1].backward()
        optimizer.step()
        scheduler.step()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            training.save_state(path, 125, model, optimizer, scheduler, CONFIG,
                                early_stopping=EARLY_STOPPING)
            restored, new_optimizer, new_scheduler = components()
            counters = {}
            epoch = training.load_state(path / "last.pt", restored, new_optimizer, new_scheduler,
                                        torch.device("cpu"), CONFIG, early_stopping=counters)
            self.assertEqual(epoch, 125)
            self.assertEqual(counters, EARLY_STOPPING)
            self.assertTrue(torch.equal(model.weight, restored.weight))
            self.assertEqual(new_optimizer.param_groups[0]["lr"], optimizer.param_groups[0]["lr"])
            self.assertEqual(new_scheduler.state_dict(), scheduler.state_dict())
            self.assertEqual(new_optimizer.state[restored.weight]["step"].item(), 1)

    def test_automatic_legacy_resume_preserves_best_and_continues_with_epoch_126(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            model, optimizer, scheduler = components()
            training.save_state(path, 123, model, optimizer, scheduler, CONFIG, is_best=True)
            training.save_state(path, 125, model, optimizer, scheduler, CONFIG)
            best_before = (path / "best.pt").read_bytes()
            best_dict_before = (path / "best.dict").read_bytes()
            (path / "train.jsonl").write_text(json.dumps({"epoch": 125, **EARLY_STOPPING}) + "\n")
            argv = ["train", "--run-dir", folder, "--device", "cpu", "--epochs", "126",
                    "--batch-size", "1", "--probe-mode", "amino_prior", "--amino-model-path", "unused.pt",
                    "--skip-eval"]
            with patch("sys.argv", argv):
                args = training.parse_args()
            validation = {"val_loss": 1.7, "val_batches": 1, "val_skipped": 0}
            with patch.object(training, "parse_args", return_value=args), \
                 patch.object(training, "import_upstream", return_value=({}, None, None, None, TinyModel)), \
                 patch.object(training, "load_ids", return_value=[Path("unused.pdb")]), \
                 patch.object(training, "make_batch", return_value=({}, [Path("unused.pdb")], [])), \
                 patch.object(training, "validation_loss", return_value=validation), \
                 patch("builtins.print"):
                self.assertEqual(training.main(), 0)
            self.assertEqual((path / "best.pt").read_bytes(), best_before)
            self.assertEqual((path / "best.dict").read_bytes(), best_dict_before)
            last = torch.load(path / "last.pt", map_location="cpu", weights_only=False)
            self.assertEqual(last["epoch"], 126)
            self.assertEqual(last["early_stopping"], dict(EARLY_STOPPING, early_stop_wait=3))
            rows = [json.loads(line) for line in (path / "train.jsonl").read_text().splitlines()]
            self.assertEqual([row["epoch"] for row in rows], [125, 126])
            self.assertEqual(rows[-1]["early_stop_wait"], 3)
            self.assertEqual(rows[-1]["best_epoch"], 123)


if __name__ == "__main__":
    unittest.main()
