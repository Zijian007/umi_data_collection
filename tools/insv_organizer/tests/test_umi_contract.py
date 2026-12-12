"""Organizer → UMI 交接契约：用两边的真实代码验证 UMI 能正确接收新批次。

需要同级目录的 umi_data_collection（或用 UMI_ROOT 指定）；仓库不存在时跳过。
仓库存在时，模块导入失败必须报错，避免目录重构悄悄跳过交接验证。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from time import monotonic, sleep

try:
    from . import test_core  # 按模块导入，避免把其中的测试类重复收集进本模块
except ImportError:
    import test_core  # type: ignore[no-redef]
from ruamel.yaml import YAML

from insv_organizer.web.server import OrganizerApplication
from insv_organizer.workflow.commit import commit
from insv_organizer.workflow.history import archived_recordings

UMI_ROOT = Path(os.environ.get("UMI_ROOT", Path(__file__).resolve().parents[3]))
UMI_AVAILABLE = (UMI_ROOT / "umi/__init__.py").is_file()
if UMI_AVAILABLE:
    sys.path.insert(0, str(UMI_ROOT))
    from umi.config.collection_schema import EdgeTrimPolicy, apply_task_backend, normalize_collection
    from umi.config.reconstruction import load_reconstruction
    from umi.scene.collection.config_report import effective_report
    from umi.scene.collection.ingest import (
        RecordingMetadata,
        plan_tasks,
        read_capture_order,
        save_epoch_plan,
    )
    from umi.scene.collection.resolve import (
        read_scene,
        resolve_task_configuration,
    )
    from umi.scene.maps import epochs as map_epoch_selection
    from umi.store import layout as umi_layout


SERIALS = {"left": "LEFT_SERIAL", "right": "RIGHT_SERIAL"}


class ArchiveManifestTest(unittest.TestCase):
    def test_archive_recordings_come_only_from_collection_yaml(self):
        with tempfile.TemporaryDirectory() as directory:
            batch = Path(directory)
            collection = batch / "collection.yaml"
            recording = {"path": "take_001/left/camera.insv", "sha256": "0" * 64}
            tasks = {"take_001": {"recordings": {"left": recording}}}
            (batch / "import_manifest.json").write_text(json.dumps({
                "kind": "umi_insv_import", "schema_version": 1, "tasks": list(tasks.values())}))
            collection.write_text("kit: kit_001\n")
            self.assertEqual(list(archived_recordings(collection)), [])
            with collection.open("w") as stream:
                YAML().dump({"schema_version": 2, "capture": {"kit": "kit_001", "mapping": {}, "tasks": tasks}}, stream)
            self.assertEqual(list(archived_recordings(collection)), [(recording["path"], recording["sha256"])])


class UmiImportGuardTest(unittest.TestCase):
    def probe(self, root: Path) -> subprocess.CompletedProcess:
        project = Path(__file__).resolve().parents[1]
        python_path = os.pathsep.join([str(project / "src"), str(project / "tests"),
                                      os.environ.get("PYTHONPATH", "")])
        return subprocess.run(
            [sys.executable, "-c", "import test_umi_contract as contract; print(contract.UMI_AVAILABLE)"],
            cwd=project,
            env=dict(os.environ, UMI_ROOT=str(root), PYTHONPATH=python_path),
            capture_output=True, text=True, timeout=20, check=False,
        )

    def test_absent_repository_remains_optional(self):
        with tempfile.TemporaryDirectory() as directory:
            result = self.probe(Path(directory) / "missing")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "False")

    def test_present_repository_with_broken_imports_does_not_silently_skip(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "umi").mkdir()
            (root / "umi/__init__.py").write_text("")
            result = self.probe(root)
        self.assertNotEqual(result.returncode, 0)
        self.assertRegex(result.stderr, r"(ModuleNotFound|Import)Error")


@unittest.skipUnless(UMI_AVAILABLE, f"找不到 UMI 仓库：{UMI_ROOT}")
class UmiHandoffContractTest(unittest.TestCase):
    def setUp(self):
        from unittest import mock

        patcher = mock.patch("insv_organizer.recordings.scanner.probe_video", return_value=(None, None, None))
        patcher.start()
        self.addCleanup(patcher.stop)

    def commit_recordings(self, helper, root, config, recordings):
        store = helper.label_timeline(root, config, recordings)
        commit(store, config.resolved_document())
        return store

    def test_new_batch_hands_off_single_arm_takes_and_multiple_maps(self):
        helper = test_core.OrganizerCoreTest("run")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = helper.make_config(root)  # kit 序列号与 SERIALS 一致
            batch = root / "output/tasks/demo_task/batch"

            self.commit_recordings(helper, root, config, {
                "VID_20261115_095500_00_006.insv": {"role": "work", "take_id": "take_003", "arm": "right"},
                "VID_20261115_100000_00_001.insv": {"role": "mapping", "mapping_epoch": "epoch_001"},
                "VID_20261115_100500_00_002.insv": {"role": "work", "take_id": "take_001", "arm": "left"},
                "VID_20261115_100500_00_003.insv": {"role": "work", "take_id": "take_001", "arm": "right"},
                "VID_20261115_110000_00_004.insv": {"role": "mapping", "mapping_epoch": "epoch_002"},
                "VID_20261115_110500_00_005.insv": {"role": "work", "take_id": "take_002", "arm": "left"},
            })
            collection = batch / "collection.yaml"
            raw_text = collection.read_text(encoding="utf-8")
            sha_lines = [line.strip() for line in raw_text.splitlines() if "sha256:" in line]
            self.assertTrue(sha_lines)
            self.assertTrue(all(len(line.split("sha256:", 1)[1].strip()) == 64 for line in sha_lines))
            document = YAML(typ="safe").load(raw_text)
            self.assertEqual(set(document), {"schema_version", "capture"})
            self.assertEqual(document["schema_version"], 2)
            self.assertNotIn("processing", document)
            self.assertEqual(set(document["capture"]), {"kit", "arms", "description", "mapping", "tasks"})
            self.assertTrue(all(set(task) == {"sequence", "recordings"} for task in document["capture"]["tasks"].values()))
            declaration = normalize_collection(document)
            self.assertEqual((declaration.kit, list(declaration.arms)), ("kit_001", ["left", "right"]))
            self.assertEqual(declaration.description, "Demo Task")
            self.assertEqual(declaration.backend.mode, "auto")
            document["processing"] = {"backend": {"auto_order": ["scene_map", "poster_vio", "poster_independent"]}}
            declaration = normalize_collection(document)
            scene = apply_task_backend(read_scene(collection, collection=declaration),
                                       declaration.disabled_poster_switches)
            defaults_doc = YAML(typ="safe").load((UMI_ROOT / "config/collection_defaults.yaml").read_text(encoding="utf-8"))
            expected_poster = (UMI_ROOT / defaults_doc["poster"]["layout"]).resolve()
            self.assertEqual(scene.tag_layout, expected_poster)
            self.assertEqual(umi_layout.task_configuration(batch / "take_001"), {"expected_arms": ["left", "right"]})
            self.assertEqual(umi_layout.task_configuration(batch / "take_002"), {"expected_arms": ["left"]})
            plan = map_epoch_selection.parse_plan(save_epoch_plan(batch, read_capture_order(batch)))
            self.assertEqual([epoch.epoch for epoch in plan.epochs], ["epoch_001", "epoch_002"])
            early = resolve_task_configuration(batch / "take_003", scene, ("left", "right"),
                                               collection=declaration, epoch_plan=plan)
            self.assertEqual(early.map_selection["status"], "unavailable")
            task = batch / "take_002"
            selected = resolve_task_configuration(task, scene, ("left", "right"), collection=declaration, epoch_plan=plan)
            self.assertEqual(selected.map_selection["epoch"], "epoch_002")
            document["processing"]["tasks"] = {"take_002": {"map": {"epoch": "epoch_001"}}}
            with collection.open("w", encoding="utf-8") as stream:
                YAML().dump(document, stream)
            selected = resolve_task_configuration(task, scene, ("left", "right"), epoch_plan=plan)
            self.assertEqual(selected.map_selection["epoch"], "epoch_001")

            # UMI 登记原片时，单手 take 不再被当成缺另一只手
            video = (batch / "take_002/left/VID_20261115_110500_00_005.insv").resolve()
            recording = RecordingMetadata(video, SERIALS["left"], "0" * 64, None, 30.0)
            plans, pending = plan_tasks([recording], SERIALS, load_reconstruction(), batch)
            self.assertEqual(pending, [])
            self.assertEqual([(path.parent.name, sorted(arms)) for path, arms in plans], [("take_002", ["left"])])

    def test_web_handoff_without_mapping_leaves_processing_to_umi(self):
        helper = test_core.OrganizerCoreTest("run")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = helper.make_config(root)
            real_kit = sorted((UMI_ROOT / "hardware/kits").glob("dual_*/kit.yaml"))[0]
            config = test_core.load_config(config.source, overrides={"paths": {"kit": real_kit.parent.name}})
            store = helper.label_timeline(root, config, {
                "VID_20261115_100500_00_001.insv": {
                    "role": "work", "take_id": "take_001", "arm": "left"},
            })
            document = config.resolved_document()
            document["task"]["instruction"] = "Pick up the cup"
            app = OrganizerApplication(document, config.workspace, store, None)
            self.assertTrue(app.timeline()["plan"]["ready"])
            app.start_commit(("demo_task", "batch"))
            deadline = monotonic() + 10
            while app.jobs.running() and monotonic() < deadline:
                sleep(0.01)
            job = app.jobs.snapshot()
            self.assertEqual(job["state"], "done", job)
            batch = Path(job["result"]["batches"][0]["path"])
            collection = batch / "collection.yaml"
            handoff = YAML(typ="safe").load(collection)
            self.assertEqual(set(handoff), {"schema_version", "capture"})
            self.assertEqual(set(handoff["capture"]), {"kit", "arms", "description", "instruction", "mapping", "tasks"})
            self.assertEqual(handoff["capture"]["mapping"], {})
            self.assertEqual(read_capture_order(batch)["maps"], [])
            self.assertFalse((batch / ".pipeline").exists())
            self.assertEqual(umi_layout.task_configuration(batch / "take_001")["instruction"], "Pick up the cup")

            scene = read_scene(collection)
            batch_effective = effective_report([batch])[0]["effective"]
            defaults_doc = YAML(typ="safe").load((UMI_ROOT / "config/collection_defaults.yaml").read_text(encoding="utf-8"))
            default_edge_enabled = bool(defaults_doc["edge_trim"]["enabled"])
            default_edge_min = float(defaults_doc["edge_trim"]["minimum_missing_duration_s"])
            self.assertEqual(scene.reconstruction_mode, "auto")
            self.assertEqual(scene.edge_trim, EdgeTrimPolicy(enabled=default_edge_enabled, minimum_missing_duration_s=default_edge_min))
            self.assertIn("backend.mode", batch_effective["project_defaults_used"])
            self.assertIn("edge_trim.enabled", batch_effective["project_defaults_used"])
            toggled_edge_enabled = not default_edge_enabled
            updated = {
                "schema_version": 2,
                "processing": {
                    "edge_trim": {"enabled": toggled_edge_enabled},
                    "backend": {"mode": "poster_vio", "poster_vio": {"base_tag": False}},
                },
                "capture": handoff["capture"],
            }
            yaml = YAML()
            yaml.width = 4096
            with collection.open("w", encoding="utf-8") as stream:
                yaml.dump(updated, stream)
            scene = read_scene(collection)
            updated_effective = effective_report([batch])[0]["effective"]
            self.assertEqual(scene.reconstruction_mode, "poster_vio")
            self.assertFalse(scene.poster_vio_base_tag_enabled)
            self.assertEqual(scene.edge_trim, EdgeTrimPolicy(enabled=toggled_edge_enabled, minimum_missing_duration_s=default_edge_min))
            self.assertNotIn("backend.mode", updated_effective["project_defaults_used"])
            self.assertNotIn("edge_trim.enabled", updated_effective["project_defaults_used"])
            if toggled_edge_enabled:
                self.assertIn("edge_trim.minimum_missing_duration_s", updated_effective["project_defaults_used"])
            else:
                self.assertNotIn("edge_trim.minimum_missing_duration_s", updated_effective["project_defaults_used"])

            video = next((batch / "take_001/left").glob("*.insv"))
            video.write_bytes(b"modified")
            with self.assertRaisesRegex(ValueError, "SHA256"):
                read_capture_order(batch)


if __name__ == "__main__":
    unittest.main()
