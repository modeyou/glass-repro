"""CPU regression for the locked v4 replication and final evaluation."""

import hashlib
import json
import runpy
import shutil
import sys

import numpy as np
import pandas as pd
import pytest
import test_v4_phase2 as phase2
import torch
import yaml
from test_v4_phase2 import (
    BASE,
    BASE_BEAM,
    EXPS,
    NAMES,
    NOTEBOOK,
    RAW,
    ROOT,
    SMALL,
    STAGE3,
    WIDE,
)

from src.data.kuairec import UserSequenceStore
from src.models.baselines import SASRec
from src.models.glass import GLASS
from src.tokenizer.vocab import SIDVocab, build_sid_to_items
from src.utils.io import load_config, load_json, save_json

drive, frozen, one_thread = phase2.drive, phase2.frozen, phase2.one_thread
P0, P1, _, P3, P4, _ = NAMES
S3, S4 = P3 + "_s2026", P4 + "_s2026"
C2, D, E = "c2_b2_tiger", "d_glass_centered", "e_seed2026"
TEXT = (P0, P1, P3, P4, S3, S4)
B2 = (C2, D, E)
VAL = [(S4, S3), (S3, P0), (S4, P1), (S3, P3), (S4, P4), (S3, "sasrec"), (S4, "sasrec")]
FINAL = [
    (P1, P0),
    (P3, P0),
    (P4, P1),
    (P4, P3),
    (S4, S3),
    (S3, P3),
    (S4, P4),
    (D, C2),
    (E, C2),
    (D, P1),
    (E, P1),
    (P1, "sasrec"),
    (P3, "sasrec"),
    (P4, "sasrec"),
    (S4, "sasrec"),
    (D, "sasrec"),
    (E, "sasrec"),
]
REPORTS = (
    "v4_phase0_probe_report.json",
    "v4_phase0_search_curve.csv",
    "v4_phase0_step2_breakdown.csv",
    "v4_phase0_summary.md",
)


def test_cell14_append_only():
    raw = NOTEBOOK.read_bytes()
    cells = json.loads(raw)["cells"]
    assert len(cells) == 14 and cells[13]["id"] == "step-14"
    prefix, sep, _ = raw.partition(
        b',\n  {\n   "cell_type": "code",\n   "id": "step-14"'
    )
    assert sep and hashlib.sha256(prefix).hexdigest() == (
        "35719ccaf93647028368414c8dcc35000c8b93a11485a853ca9a65d08a9e0234"
    )


@pytest.fixture
def workflow(drive, frozen, monkeypatch):
    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    program = drive / "step14.py"
    cell = json.loads(NOTEBOOK.read_bytes())["cells"][13]
    program.write_text("".join(cell["source"]), encoding="utf-8")
    seqs = np.array([[0, 4, 1, 2, 3, 0, 2, 8], [6, 7, 4, 3, 5, 6, 1, 0]])
    UserSequenceStore.from_sequences(list(seqs)).save(
        frozen / "stage1/user_sequences.npz"
    )
    pd.DataFrame(
        {"user_idx": [0, 1], "target_pos": 7, "target_item_idx": seqs[:, 7]}
    ).to_parquet(frozen / "stage1/test_samples.parquet")
    b2 = drive / "artifacts_v3/b2_cf_text"
    shutil.copytree(frozen, b2, ignore=shutil.ignore_patterns("test_*"))
    # Identical users, distinct item-to-SID assignments.
    stage2 = b2 / "stage2_64_128_128"
    raw = np.roll(RAW, 1, axis=0)
    tokens = SIDVocab([64, 128, 128]).encode_raw(raw)
    np.save(stage2 / "item_to_sid_raw.npy", raw)
    np.save(stage2 / "item_to_sid_tok.npy", tokens)
    save_json(
        build_sid_to_items(tokens, np.ones(len(raw), dtype=int)),
        stage2 / "sid_to_items.json",
    )

    def execute(run, force=False):
        return runpy.run_path(
            str(program),
            init_globals={
                "DRIVE_ROOT": drive,
                "CACHE": drive / "cache",
                "ARTIFACTS": frozen,
                "RUNS": drive / "runs",
                "shutil": shutil,
                "run": run,
                "FORCE_RERUN": force,
            },
        )

    return execute


def check_report(folder, split, names, pairs):
    assert all((folder / file).is_file() for file in REPORTS)
    report = load_json(folder / REPORTS[0])
    assert report["split"] == split and report["n"] == 2 and report["device"] == "cpu"
    assert report["wide_beam"] == WIDE
    assert set(report["runs"]) == {*names, "sasrec"}
    assert set(report["paired_bootstrap"]) == {f"{a}:{b}" for a, b in pairs}
    for widths in report["paired_bootstrap"].values():
        assert set(widths) == {BASE_BEAM, WIDE}
        for metrics in widths.values():
            assert len(metrics) == 6 and all(ci["n"] == 2 for ci in metrics.values())
    for name in names:
        result = report["runs"][name]
        assert set(result["search_curve"]) == {BASE_BEAM, WIDE}
        assert ("counterfactuals" in result) == (split == "val")
    return report


def test_cell14_cpu_end_to_end_and_resume(drive, frozen, workflow, monkeypatch):
    cfg = load_config(BASE)
    cfg["data"]["short_seq_len"] = 2
    cfg["features"]["max_retrieval_len"] = 3
    cfg["model"].update(SMALL)
    config = drive / "small.yaml"
    config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    p2 = drive / "runs_v4/phase2"
    replicas = drive / "runs_v4/phase2_s2026"
    final = drive / "runs_v4/final_test"
    cache = drive / "cache"
    val = cache / "v4_text_source"
    text_test, b2_test = cache / "v4_text_test", cache / "v4_b2_test"

    def save(folder, settings, model):
        folder.mkdir(parents=True)
        (folder / "config_resolved.yaml").write_text(
            yaml.safe_dump(settings), encoding="utf-8"
        )
        torch.save(model.state_dict(), folder / "best_model.pth")

    for name in (*TEXT[:4], *B2):
        base = {C2: P0, D: P1, E: P1}.get(name, name)
        settings = load_config(config, EXPS / f"{base}.yaml")
        folder = (drive / "runs_v3" if name in B2 else p2) / name
        save(folder, settings, GLASS(SIDVocab([64, 128, 128]), settings))
    params = {
        "num_items": len(RAW),
        "d_model": 8,
        "num_heads": 2,
        "num_layers": 1,
        "max_seq_len": 2,
    }
    save(drive / "runs/sasrec", cfg | {"model": params}, SASRec(**params))
    calls = []

    def run(script, *args):
        def option(key):
            return args[args.index(key) + 1]

        cmd = [str(ROOT / f"scripts/{script}.py"), *map(str, args)]
        if script == "04_build_features":
            root = option("--artifact-dir")
            calls.append(root.name)
            i = args.index("--splits") + 1
            assert tuple(x for x in args[i:] if x in ("train", "val", "test")) == (
                ("train", "val") if root == val else ("test",)
            )
            assert "--no-sn" in args and option("--sidtier-mode") == "centered_fixed"
            cmd.extend(["--config", str(config)])
        elif script == "05_train_glass":
            name = option("--save-dir").name
            calls.append(name)
            assert option("--artifact-dir") == val and "--skip-test" in args
            assert (
                option("--override")
                == f"configs/experiments/{name.removesuffix('_s2026')}.yaml"
            )
            assert option("--seed") == 2026 and "--epochs" not in args
            assert (
                option("--num-workers") == 0
                and option("--expansion-strategy") == "joint_posterior"
            )
            cmd.extend(["--config", str(config), "--device", "cpu", "--epochs", "2"])
        else:
            assert script == "11_v4_architecture_probe"
            split = option("--split")
            calls.append(split)
            test = split == "test"
            root = text_test if test else val
            assert "--skip-exact" in args and ("--skip-counterfactuals" in args) == test
            assert option("--sasrec-stage1-dir") == root / "stage1"
            assert option("--sasrec-dir") == drive / "runs/sasrec"
            i = args.index("--beam-grid")
            assert (
                args[i + 1 : i + 3] == (BASE_BEAM, WIDE)
                and option("--wide-beam") == WIDE
            )
            specs = {
                f"{n}|{root}|{(replicas if n in (S3, S4) else p2) / n}" for n in TEXT
            }
            if test:
                specs.update(f"{n}|{b2_test}|{drive / 'runs_v3' / n}" for n in B2)
            assert {
                args[j + 1] for j, key in enumerate(args) if key == "--spec"
            } == specs
            assert args.count("--compare") == (17 if test else 7)
            cmd.extend(["--device", "cpu"])
        monkeypatch.setattr(sys, "argv", cmd)
        runpy.run_path(cmd[0], run_name="__main__")

    workflow(run)
    expected = [val.name, S3, S4, "val", text_test.name, b2_test.name, "test"]
    assert calls == expected
    for name in (S3, S4):
        folder = replicas / name
        meta = load_json(folder / "train_meta.json")
        assert meta["skipped_test"] and meta["epochs_run"] == 2
        assert (
            meta["val_beam_widths"] == [64, 48, 40]
            and meta["val_secondary_beam_widths"] == [20] * 3
        )
        assert load_config(folder / "config_resolved.yaml")["train"]["seed"] == 2026
        assert (folder / "best_narrow.pth").is_file()
    report = check_report(replicas / "val_probe", "val", TEXT, VAL)
    cf = report["runs"][S4]["counterfactuals"]
    assert set(cf["shs"]) == {BASE_BEAM, WIDE}
    assert cf["sidtier_wide"]["mean_tier_source"] == "train_sidtier.npy"
    check_report(final, "test", (*TEXT, *B2), FINAL)
    assert len(pd.read_csv(final / REPORTS[1])) == 19
    for file in ("stage1/test_samples.parquet", "stage1/user_sequences.npz"):
        assert (
            (text_test / file).read_bytes()
            == (b2_test / file).read_bytes()
            == (frozen / file).read_bytes()
        )
    assert not list(val.rglob("test_*")) and not list(replicas.rglob("test_*"))
    assert not (drive / "artifacts_v3/b2_cf_text/stage1/test_samples.parquet").exists()
    calls.clear()
    workflow(run)
    assert calls == []
    workflow(run, force=True)
    assert calls == expected

    # Restore from Drive after local cache eviction, with only the last report incomplete.
    saved = drive / "artifacts_v4/text_source"
    shutil.copytree(val / STAGE3, saved / STAGE3)
    shutil.copytree(text_test / STAGE3, frozen / STAGE3)
    shutil.copytree(b2_test / STAGE3, drive / "artifacts_v3/b2_cf_text" / STAGE3)
    cache.rename(drive / "old_cache")
    (final / REPORTS[2]).unlink()
    calls.clear()
    workflow(run)
    assert calls == ["test"]
    assert not list(saved.rglob("test_*")) and not list(val.rglob("test_*"))
    assert not list(cache.rglob("*.part"))
    for file in (
        "train_sidtier.npy",
        "train_sim_tokens.npy",
        "val_sidtier.npy",
        "val_all_sim_tokens.npy",
    ):
        assert (val / STAGE3 / file).read_bytes() == (
            saved / STAGE3 / file
        ).read_bytes()


@pytest.mark.parametrize("file", ["test_samples.parquet", "user_sequences.npz"])
def test_misaligned_cohort_stops_before_test(drive, workflow, file):
    (drive / "artifacts_v3/b2_cf_text/stage1" / file).write_bytes(b"different cohort")
    calls = []

    def run(script, *args):
        calls.append(script)
        assert "test" not in args

    with pytest.raises(AssertionError, match=file):
        workflow(run)
    assert calls == [
        "04_build_features",
        "05_train_glass",
        "05_train_glass",
        "11_v4_architecture_probe",
    ]
    assert not (drive / "runs_v4/final_test").exists()


def test_partial_replication_and_failed_val_do_not_stage_test(drive, workflow):
    replicas = drive / "runs_v4/phase2_s2026"
    for name in (S3, S4):
        folder = replicas / name
        folder.mkdir(parents=True)
        for file in ("val_metrics.json", "config_resolved.yaml", "best_model.pth"):
            (folder / file).touch()
    (replicas / S3 / "train_meta.json").touch()
    probe = replicas / "val_probe"
    probe.mkdir()
    for file in REPORTS[:-1]:
        (probe / file).touch()
    trained = []

    def run(script, *args):
        if script == "05_train_glass":
            trained.append(args[args.index("--save-dir") + 1])
        elif script == "11_v4_architecture_probe":
            assert args[args.index("--split") + 1] == "val"
            raise RuntimeError("interrupted validation")

    with pytest.raises(RuntimeError, match="interrupted validation"):
        workflow(run)
    assert trained == [replicas / S4]
    assert not list((drive / "cache").glob("*_test"))
    assert not (drive / "runs_v4/final_test").exists()
