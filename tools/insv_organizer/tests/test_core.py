from __future__ import annotations

import hashlib
import tempfile
import unittest
from unittest import mock
import time
from pathlib import Path

from ruamel.yaml import YAML

from insv_organizer.workflow.commit import build_plan, commit
from insv_organizer.configuration.app import load_config
from insv_organizer.recordings.scanner import scan, validate_x3_4k60
from insv_organizer.web.server import JobRunner, OrganizerApplication
from insv_organizer.workflow.timeline import build_timeline, organize
from insv_organizer.recordings.store import RecordingStore


class OrganizerCoreTest(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch("insv_organizer.recordings.scanner.probe_video", return_value=(None, None, None))
        patcher.start()
        self.addCleanup(patcher.stop)

    def make_config(self, root: Path):
        for name in ("inbox", "output", "workspace"):
            (root / name).mkdir()
        kit_yaml = root / "hardware/kits/kit_001/kit.yaml"
        kit_yaml.parent.mkdir(parents=True)
        kit_yaml.write_text("arms:\n  left:\n    serial: LEFT_SERIAL\n  right:\n    serial: RIGHT_SERIAL\n",
                            encoding="utf-8")
        (root / "config.yaml").write_text(
            f"""paths:
  inbox: {root / 'inbox'}
  output_root: {root / 'output'}
  workspace: {root / 'workspace'}
  kit: {kit_yaml}
task:
  id: demo_task
""",
            encoding="utf-8",
        )
        return load_config(root / "config.yaml")

    def test_scan_label_plan_and_commit_preserves_source(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = self.make_config(root)
            source = root / "inbox" / "VID_20261115_120000_00_001.insv"
            source.write_bytes(b"clip")
            (root / "inbox" / "VID_20261115_110000_00_000.insv").write_bytes(b"map")
            store = RecordingStore(config.workspace / "index.sqlite")
            self.assertEqual(scan(store, config.inbox)["indexed"], 2)
            mapping, recording = store.list_recordings("all")
            store.update_recording(mapping["id"], {"role": "mapping", "task_id": "demo_task", "batch_id": "batch_001", "mapping_epoch": "epoch_001"})
            store.update_recording(recording["id"], {"role": "work", "task_id": "demo_task", "batch_id": "batch_001", "take_id": "take_001", "arm": "left"})
            reviewed = store.get_recording(recording["id"])
            self.assertEqual(reviewed["role"], "work")
            self.assertEqual(reviewed["status"], "reviewed")
            document = config.resolved_document()
            self.assertTrue(build_plan(store, document)["ready"])
            self.assertEqual(commit(store, document)["committed"], 2)
            self.assertTrue(source.is_file())
            self.assertTrue((root / "output/tasks/demo_task/batch_001/take_001/left/VID_20261115_120000_00_001.insv").is_file())
            batch = root / "output/tasks/demo_task/batch_001"
            collection = YAML(typ="safe").load(batch / "collection.yaml")
            self.assertEqual(set(item.name for item in batch.iterdir()), {"collection.yaml", "mapping", "take_001"})
            self.assertEqual(collection["schema_version"], 3)
            self.assertNotIn("processing", collection)
            take = collection["capture"]["takes"]["take_001"]["recordings"]["left"]
            mapping = collection["capture"]["mapping"]["epoch_001"]["recordings"]["shared"]
            self.assertEqual(take["sha256"], hashlib.sha256(b"clip").hexdigest())
            self.assertEqual(mapping["path"], "mapping/epoch_001/VID_20261115_110000_00_000.insv")
            self.assertEqual(mapping["sha256"], hashlib.sha256(b"map").hexdigest())

    def test_incomplete_label_is_rejected_by_plan(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = self.make_config(root)
            source = root / "inbox" / "VID_20261115_120000_00_001.insv"
            source.write_bytes(b"clip")
            store = RecordingStore(config.workspace / "index.sqlite")
            scan(store, config.inbox)
            recording = store.list_recordings("all")[0]
            store.update_recording(recording["id"], {"role": "work", "task_id": "demo_task"})
            plan = build_plan(store, config.resolved_document())
            self.assertFalse(plan["ready"])
            self.assertTrue(any("批次" in error for error in plan["errors"][0]["errors"]))
            self.assertIn("batch", plan["errors"][0]["issues"])
            self.assertGreaterEqual(plan["issue_counts"]["batch"], 1)

    def test_other_task_is_rejected_by_plan(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = self.make_config(root)
            source = root / "inbox" / "VID_20261115_120000_00_001.insv"
            source.write_bytes(b"clip")
            store = RecordingStore(config.workspace / "index.sqlite")
            scan(store, config.inbox)
            recording = store.list_recordings("all")[0]
            store.update_recording(recording["id"], {
                "role": "work", "task_id": "not_in_catalog", "batch_id": "batch_001",
                "take_id": "take_001", "arm": "left",
            })
            plan = build_plan(store, config.resolved_document())
            self.assertFalse(plan["ready"])
            self.assertTrue(any("与配置的 task.id" in error for error in plan["errors"][0]["errors"]))

    def test_existing_batch_is_blocked_and_can_be_renumbered_in_web(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = self.make_config(root)
            output = config.output_root / "tasks/demo_task/20261115_001"
            output.mkdir(parents=True)
            collection = output / "collection.yaml"
            collection.write_text("# 已归档的批次\n")
            store = self.label_timeline(root, config, {
                "VID_20261115_110000_00_001.insv": {
                    "role": "work", "take_id": "take_001", "arm": "left", "batch_id": output.name},
            })
            document = config.resolved_document()
            app = OrganizerApplication(document, config.workspace, store, None)
            scope = ("demo_task", output.name)
            self.assertTrue(app.timeline()["plan"]["batches"]["demo_task/20261115_001"]["batch_conflict"])
            with self.assertRaisesRegex(ValueError, "批次目录已存在"):
                app.start_commit(scope)
            new = app.renumber(scope)
            self.assertEqual(new["batch_id"], "20261115_002")
            self.assertTrue(app.timeline()["plan"]["ready"])
            self.assertEqual(store.list_recordings("all")[0]["take_id"], "take_001")
            self.assertEqual(collection.read_text(), "# 已归档的批次\n")
            self.assertEqual(list(output.iterdir()), [collection])

    def label_timeline(self, root: Path, config, recordings: dict[str, dict]):
        for name in recordings:
            (root / "inbox" / name).write_bytes(name.encode())
        store = RecordingStore(config.workspace / "index.sqlite")
        scan(store, config.inbox)
        rows = {row["source_name"]: row for row in store.list_recordings("all")}
        for name, labels in recordings.items():
            store.update_recording(rows[name]["id"], {"task_id": "demo_task", "batch_id": "batch", **labels})
        return store

    def test_handoff_maps_and_tasks_share_one_capture_timeline(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = self.make_config(root)
            # 交接后地图与任务必须在同一条录制时间轴上可比。
            store = self.label_timeline(root, config, {
                "VID_20261115_110000_00_001.insv": {"role": "mapping", "mapping_epoch": "epoch_001"},
                "VID_20261115_110500_00_002.insv": {"role": "work", "take_id": "take_001", "arm": "left"},
                "VID_20261115_120000_00_003.insv": {"role": "mapping", "mapping_epoch": "epoch_002"},
                "VID_20261115_120500_00_004.insv": {"role": "work", "take_id": "take_002", "arm": "left"},
            })
            commit(store, config.resolved_document())
            collection = YAML(typ="safe").load(root / "output/tasks/demo_task/batch/collection.yaml")
            events = sorted((item["sequence"], name) for section in ("mapping", "takes")
                            for name, item in collection["capture"][section].items())
            self.assertEqual([name for _, name in events], ["epoch_001", "take_001", "epoch_002", "take_002"])
            self.assertEqual(events[1][0] - events[0][0], 300)

    def test_recordings_without_capture_time_block_the_plan(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = self.make_config(root)
            store = self.label_timeline(root, config, {
                "renamed.insv": {"role": "work", "take_id": "take_001", "arm": "left"},
            })
            plan = build_plan(store, config.resolved_document())
            self.assertFalse(plan["ready"])
            self.assertIn("captured_at", plan["errors"][0]["issues"])
            self.assertTrue(any("录制时间" in error for error in plan["errors"][0]["errors"]))

    def test_recovered_source_leaves_missing_status(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = self.make_config(root)
            name = "VID_20261115_110000_00_001.insv"
            store = self.label_timeline(root, config, {name: {"role": "work", "take_id": "take_001", "arm": "left"}})
            source = root / "inbox" / name
            data = source.read_bytes()
            source.unlink()
            scan(store, config.inbox)
            self.assertEqual(store.list_recordings("all")[0]["status"], "missing")
            self.assertIn("missing", build_plan(store, config.resolved_document())["errors"][0]["issues"])
            source.write_bytes(data)
            scan(store, config.inbox)
            self.assertEqual(store.list_recordings("all")[0]["status"], "reviewed")

    def test_partial_epoch_inference_never_reuses_a_batch_epoch(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = self.make_config(root)
            store = self.label_timeline(root, config, {
                "VID_20261115_100000_00_001.insv": {"role": "mapping"},
                "VID_20261115_120000_00_002.insv": {"role": "mapping"},
            })
            ids = {row["source_name"]: row["id"] for row in store.list_recordings("all")}
            store.infer_mapping_epochs()
            store.infer_mapping_epochs([ids["VID_20261115_120000_00_002.insv"]])
            epochs = {row["source_name"]: row["mapping_epoch"] for row in store.list_recordings("all")}
            self.assertEqual(epochs["VID_20261115_100000_00_001.insv"], "epoch_001")
            self.assertEqual(epochs["VID_20261115_120000_00_002.insv"], "epoch_002")

    def test_committed_epochs_are_kept_and_new_ones_continue_numbering(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = self.make_config(root)
            store = self.label_timeline(root, config, {"VID_20261115_100000_00_001.insv": {"role": "mapping"}})
            store.infer_mapping_epochs()
            commit(store, config.resolved_document())
            later = "VID_20261115_120000_00_002.insv"
            (root / "inbox" / later).write_bytes(b"later")
            scan(store, config.inbox)
            store.update_recording(next(row["id"] for row in store.list_recordings("all") if row["source_name"] == later),
                                   {"role": "mapping", "task_id": "demo_task", "batch_id": "batch"})
            store.infer_mapping_epochs()
            epochs = {row["source_name"]: row["mapping_epoch"] for row in store.list_recordings("all")}
            self.assertEqual(epochs, {"VID_20261115_100000_00_001.insv": "epoch_001", later: "epoch_002"})

    def test_missing_source_aborts_commit_before_copying_anything(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = self.make_config(root)
            store = self.label_timeline(root, config, {
                "VID_20261115_100000_00_001.insv": {"role": "mapping", "mapping_epoch": "epoch_001"},
                "VID_20261115_110000_00_002.insv": {"role": "work", "take_id": "take_001", "arm": "left"},
            })
            (root / "inbox" / "VID_20261115_110000_00_002.insv").unlink()  # 未重新扫描，索引仍认为它在
            with self.assertRaisesRegex(ValueError, "原片不存在"):
                commit(store, config.resolved_document())
            self.assertFalse((root / "output/tasks").exists())
            self.assertTrue(all(row["status"] != "committed" for row in store.list_recordings("all")))

    def test_failure_midway_publishes_no_batch_and_allows_retry(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = self.make_config(root)
            store = self.label_timeline(root, config, {
                "VID_20261115_100000_00_001.insv": {"role": "mapping", "mapping_epoch": "epoch_001"},
                "VID_20261115_110000_00_002.insv": {"role": "work", "take_id": "take_001", "arm": "left"},
            })
            import insv_organizer.workflow.commit as commit_module
            real_copy = commit_module.copy_with_hash
            def copy_then_fail(source, target):
                if "110000" in str(source):
                    raise OSError("磁盘已满")
                return real_copy(source, target)
            commit_module.copy_with_hash = copy_then_fail
            try:
                with self.assertRaisesRegex(OSError, "磁盘已满"):
                    commit(store, config.resolved_document())
            finally:
                commit_module.copy_with_hash = real_copy
            self.assertEqual(list((root / "output/tasks/demo_task").iterdir()), [])
            self.assertTrue(all(row["status"] == "reviewed" for row in store.list_recordings("all")))
            self.assertEqual(commit(store, config.resolved_document())["committed"], 2)

    def test_batch_created_during_copy_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = self.make_config(root)
            store = self.label_timeline(root, config, {
                "VID_20261115_100000_00_001.insv": {"role": "mapping", "mapping_epoch": "epoch_001"},
            })
            batch = config.output_root / "tasks/demo_task/batch"
            marker = batch / "collection.yaml"

            def competing_publish(done, total, message):
                if done == 0:
                    batch.mkdir()
                    marker.write_text("# 其他进程已创建的批次\n")

            with self.assertRaisesRegex(ValueError, "批次目录已存在"):
                commit(store, config.resolved_document(), progress=competing_publish)
            self.assertEqual(list(batch.iterdir()), [marker])
            self.assertEqual(marker.read_text(), "# 其他进程已创建的批次\n")
            self.assertEqual(list(batch.parent.iterdir()), [batch])
            self.assertEqual(store.list_recordings("all")[0]["status"], "reviewed")

    def test_job_runner_reports_progress_result_and_rejects_overlap(self):
        runner = JobRunner(lambda message: None)
        release = []

        def work(progress):
            progress(1, 2, "处理中")
            while not release:
                time.sleep(0.01)
            return {"ok": True}

        runner.start("scan", work)
        time.sleep(0.05)
        self.assertEqual(runner.snapshot()["done"], 1)
        with self.assertRaisesRegex(ValueError, "正在运行"):
            runner.start("commit", work)
        release.append(True)
        for _ in range(200):
            if runner.snapshot()["state"] != "running":
                break
            time.sleep(0.01)
        self.assertEqual((runner.snapshot()["state"], runner.snapshot()["result"]), ("done", {"ok": True}))

    def test_mapping_epoch_inference_uses_time_and_pairs_arms(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = self.make_config(root)
            store = RecordingStore(config.workspace / "index.sqlite")
            records = [
                ("map_left_1.insv", "left", "2026-11-15T12:00:00"),
                ("map_right_1.insv", "right", "2026-11-15T12:00:01"),
                ("map_left_2.insv", "left", "2026-11-15T12:10:00"),
            ]
            ids = []
            for name, arm, captured_at in records:
                source = root / "inbox" / name
                source.write_bytes(name.encode())
                record_id = store.upsert_recording({
                    "source_path": str(source), "source_name": name, "size_bytes": 1,
                    "modified_at": 0, "captured_at": captured_at,
                    "duration_seconds": 180, "arm": arm,
                })
                store.update_recording(record_id, {
                    "role": "mapping", "task_id": "demo_task", "batch_id": "batch",
                })
                ids.append(record_id)
            result = store.infer_mapping_epochs()
            self.assertEqual(result["epochs"], 2)
            epochs = {store.get_recording(record_id)["source_name"]: store.get_recording(record_id)["mapping_epoch"] for record_id in ids}
            self.assertEqual(epochs["map_left_1.insv"], "epoch_001")
            self.assertEqual(epochs["map_right_1.insv"], "epoch_001")
            self.assertEqual(epochs["map_left_2.insv"], "epoch_002")

    def test_organize_pairs_arms_by_each_cameras_own_order_despite_clock_offset(self):
        # 右手相机时钟快约 32 秒：文件名时间跨相机不可比，但各自的先后顺序可靠
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = self.make_config(root)
            store = self.label_timeline(root, config, {
                "VID_20261115_100032_00_001.insv": {"role": "mapping", "arm": "right"},
                "VID_20261115_110000_00_002.insv": {"role": "work", "arm": "left"},
                "VID_20261115_110033_00_003.insv": {"role": "work", "arm": "right"},
                "VID_20261115_111500_00_004.insv": {"role": "work", "arm": "left"},
                "VID_20261115_111531_00_005.insv": {"role": "work", "arm": "right"},
            })
            organize(store, config.resolved_document())
            takes = {row["source_name"][13:19]: row["take_id"] for row in store.list_recordings("all") if row["role"] == "work"}
            self.assertEqual(takes, {"110000": "take_001", "110033": "take_001", "111500": "take_002", "111531": "take_002"})
            plan = build_plan(store, config.resolved_document())
            self.assertTrue(plan["ready"], plan["errors"])
            self.assertEqual(plan["clock_offsets"], {"demo_task/batch": 32.0})

    def test_ordered_pairing_refuses_unequal_counts_or_shifted_sequences(self):
        cases = {
            "数量不等": {  # 左手多了一段试拍
                "VID_20261115_110000_00_002.insv": "left", "VID_20261115_110032_00_003.insv": "right",
                "VID_20261115_110500_00_004.insv": "left"},
            "波动超过": {  # 数量相等，但第二对的时间差从 +32s 跳到 +332s：已经错位
                "VID_20261115_110000_00_002.insv": "left", "VID_20261115_110032_00_003.insv": "right",
                "VID_20261115_110500_00_004.insv": "left", "VID_20261115_111532_00_005.insv": "right"},
        }
        for reason, clips in cases.items():
            with self.subTest(reason), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                config = self.make_config(root)
                store = self.label_timeline(root, config, {
                    "VID_20261115_100000_00_001.insv": {"role": "mapping", "arm": "left"},
                    **{name: {"role": "work", "arm": arm} for name, arm in clips.items()}})
                organize(store, config.resolved_document())
                self.assertTrue(all(not row["take_id"] for row in store.list_recordings("all") if row["role"] == "work"))
                plan = build_plan(store, config.resolved_document())
                self.assertFalse(plan["ready"])
                self.assertTrue(any(reason in message for item in plan["errors"] for message in item["errors"]))

    def test_single_pair_beyond_the_clock_offset_limit_is_refused(self):
        # 只有一对时无法比较波动：相隔两小时的左右手视频不能被配成同一个 take
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = self.make_config(root)
            store = self.label_timeline(root, config, {
                "VID_20261115_100000_00_001.insv": {"role": "mapping", "arm": "left"},
                "VID_20261115_110000_00_002.insv": {"role": "work", "arm": "left"},
                "VID_20261115_130000_00_003.insv": {"role": "work", "arm": "right"},
            })
            organize(store, config.resolved_document())
            self.assertTrue(all(not row["take_id"] for row in store.list_recordings("all") if row["role"] == "work"))
            plan = build_plan(store, config.resolved_document())
            self.assertTrue(any("+7200s" in message and "max_clock_offset_seconds" in message
                                for item in plan["errors"] for message in item["errors"]))

    def test_one_sided_batch_numbers_single_arm_takes_by_time(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = self.make_config(root)
            store = self.label_timeline(root, config, {
                "VID_20261115_100000_00_001.insv": {"role": "mapping", "arm": "left"},
                "VID_20261115_120000_00_003.insv": {"role": "work", "arm": "left"},
                "VID_20261115_110000_00_002.insv": {"role": "work", "arm": "left"},
            })
            organize(store, config.resolved_document())
            takes = {row["source_name"][13:19]: row["take_id"] for row in store.list_recordings("all") if row["role"] == "work"}
            self.assertEqual(takes, {"110000": "take_001", "120000": "take_002"})
            self.assertTrue(build_plan(store, config.resolved_document())["ready"])

    def test_dual_mapping_and_map_binding_use_the_aligned_clock(self):
        # 右手时钟快 32 秒。左右手建图对齐后同时开始，是同一轮；
        # 任务的右手文件名时间晚于第二轮建图，但对齐后早于它，应选第一轮。
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = self.make_config(root)
            store = self.label_timeline(root, config, {
                "VID_20261115_100000_00_001.insv": {"role": "mapping", "arm": "left"},
                "VID_20261115_100032_00_002.insv": {"role": "mapping", "arm": "right"},
                "VID_20261115_110000_00_003.insv": {"role": "work", "arm": "left"},
                "VID_20261115_110032_00_004.insv": {"role": "work", "arm": "right"},
                "VID_20261115_110020_00_005.insv": {"role": "mapping", "arm": "left"},
            })
            organize(store, config.resolved_document())
            epochs = {row["source_name"][13:19]: row["mapping_epoch"] for row in store.list_recordings("all")
                      if row["role"] == "mapping"}
            self.assertEqual(epochs, {"100000": "epoch_001", "100032": "epoch_001", "110020": "epoch_002"})
            document = config.resolved_document()
            commit(store, document)
            collection = YAML(typ="safe").load(root / "output/tasks/demo_task/batch/collection.yaml")
            sequence = {name: item["sequence"] for section in ("mapping", "takes")
                        for name, item in collection["capture"][section].items()}
            self.assertLess(sequence["epoch_001"], sequence["take_001"])
            self.assertLess(sequence["take_001"], sequence["epoch_002"])

    def test_organize_keeps_manual_takes_and_reset_renumbers_by_time(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = self.make_config(root)
            store = self.label_timeline(root, config, {
                "VID_20261115_100000_00_001.insv": {"role": "mapping"},
                "VID_20261115_110000_00_002.insv": {"role": "work", "arm": "left", "take_id": "take_009"},
                "VID_20261115_120000_00_003.insv": {"role": "work", "arm": "left"},
            })
            organize(store, config.resolved_document())
            def takes():
                return [row["take_id"] for row in store.list_recordings("all") if row["role"] == "work"]
            self.assertEqual(takes(), ["take_009", "take_010"])
            organize(store, config.resolved_document(), reset_batch=("demo_task", "batch"))
            self.assertEqual(takes(), ["take_001", "take_002"])

    def test_pairing_never_crosses_task_or_batch(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = self.make_config(root)
            store = self.label_timeline(root, config, {
                "VID_20261115_120000_00_001.insv": {"role": "work", "arm": "left"},
                "VID_20261115_120000_00_002.insv": {"role": "work", "arm": "right", "batch_id": "other"},
            })
            organize(store, config.resolved_document())
            takes = {(row["batch_id"], row["arm"]): row["take_id"] for row in store.list_recordings("all")}
            self.assertEqual(takes, {("batch", "left"): "take_001", ("other", "right"): "take_001"})

    def test_task_before_first_mapping_recording_can_be_committed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = self.make_config(root)
            store = self.label_timeline(root, config, {
                "VID_20261115_090000_00_001.insv": {"role": "work", "arm": "left", "take_id": "take_001"},
                "VID_20261115_100000_00_002.insv": {"role": "mapping", "mapping_epoch": "epoch_001"},
            })
            result = commit(store, config.resolved_document())
            batch = Path(result["batches"][0]["path"])
            collection = YAML(typ="safe").load(batch / "collection.yaml")
            task = collection["capture"]["takes"]["take_001"]
            self.assertLess(task["sequence"], collection["capture"]["mapping"]["epoch_001"]["sequence"])
            self.assertEqual(set(task), {"sequence", "recordings"})

    def test_timeline_orders_tasks_and_mapping_recordings_on_the_same_clock(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = self.make_config(root)
            store = self.label_timeline(root, config, {
                # 右手相机时钟快 30 秒；两个双手 take 夹着一轮共享建图
                "VID_20261115_100000_00_001.insv": {"role": "mapping", "arm": "left"},
                "VID_20261115_100030_00_002.insv": {"role": "mapping", "arm": "right"},
                "VID_20261115_110000_00_003.insv": {"role": "work", "arm": "left"},
                "VID_20261115_110030_00_007.insv": {"role": "work", "arm": "right"},
                "VID_20261115_120000_00_004.insv": {"role": "mapping", "arm": "left"},
                "VID_20261115_130000_00_008.insv": {"role": "work", "arm": "left"},
                "VID_20261115_130030_00_005.insv": {"role": "work", "arm": "right"},
                "VID_20261115_140000_00_006.insv": {},
            })
            organize(store, config.resolved_document())
            timeline = build_timeline(store, build_plan(store, config.resolved_document()))
            events = timeline["batches"][0]["events"]
            self.assertEqual([(event["kind"], event["label"]) for event in events],
                             [("map", "epoch_001"), ("take", "take_001"), ("map", "epoch_002"), ("take", "take_002")])
            self.assertFalse(events[0]["shared"])
            self.assertTrue(events[2]["shared"])
            self.assertEqual([item["name"] for item in timeline["inbox"]], ["VID_20261115_140000_00_006.insv"])

    def test_mutations_organize_and_can_be_undone(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = self.make_config(root)
            store = self.label_timeline(root, config, {"VID_20261115_100000_00_001.insv": {}})
            application = OrganizerApplication(config.resolved_document(), config.workspace, store, None)
            record_id = store.list_recordings("all")[0]["id"]
            application.mutate("设为建图", lambda: store.update_recordings([record_id], {"role": "mapping"}))
            self.assertEqual(store.get_recording(record_id)["mapping_epoch"], "epoch_001")
            self.assertEqual(application.undo_label(), "设为建图")
            self.assertEqual(application.undo(), "设为建图")
            restored = store.get_recording(record_id)
            self.assertEqual((restored["role"], restored["mapping_epoch"], restored["status"]), (None, None, "unclassified"))
            with self.assertRaisesRegex(ValueError, "没有可撤销"):
                application.undo()

    def test_batch_names_follow_umi_rules(self):
        from insv_organizer.configuration.names import validate_batch_id

        validate_batch_id("20261115_001")
        for name in ("2026 11 15", "../escape", "mapping", "tasks", "raw", "datasets"):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "内部目录名|名称"):
                validate_batch_id(name)

    def test_kit_serial_validation_blocks_mismatch_and_clears_stale_arm_on_rescan(self):
        from unittest import mock

        from insv_organizer.configuration.kit import load_kit

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = self.make_config(root)
            left_file = root / "inbox" / "VID_20261115_120000_00_001.insv"
            right_file = root / "inbox" / "VID_20261115_120000_00_002.insv"
            left_file.write_bytes(b"left")
            right_file.write_bytes(b"right")

            serials = {left_file.resolve(): "LEFT_SERIAL", right_file.resolve(): "RIGHT_SERIAL"}
            kit_path = Path(config.resolved_document()["paths"]["kit_yaml"])
            store = RecordingStore(config.workspace / "index.sqlite")

            with mock.patch("insv_organizer.recordings.scanner.read_camera_serial",
                            side_effect=lambda path: serials[path.resolve()]):
                # 1. 双手 kit_001 扫描并标注
                scan(store, config.inbox, kit=load_kit(kit_path))
                rows = {row["camera_serial"]: row for row in store.list_recordings("all")}
                self.assertEqual(rows["LEFT_SERIAL"]["arm"], "left")
                self.assertEqual(rows["RIGHT_SERIAL"]["arm"], "right")
                for row in rows.values():
                    store.update_recording(row["id"], {
                        "role": "work", "task_id": "demo_task", "batch_id": "20261115_001", "take_id": "take_001",
                    })
                self.assertTrue(build_plan(store, config.resolved_document())["ready"])

                # 2. 切到单手 kit（只保留 RIGHT_SERIAL，且改绑到 left），未重新扫描时必须全部拦住
                kit_path.write_text("arms:\n  left:\n    serial: RIGHT_SERIAL\n", encoding="utf-8")
                plan = build_plan(store, config.resolved_document())
                self.assertFalse(plan["ready"])
                err_by_name = {item["name"]: "；".join(item["errors"]) for item in plan["errors"]}
                self.assertIn("未在当前 kit_001/kit.yaml 中配置夹爪侧别", err_by_name[left_file.name])
                self.assertIn("绑定为 left", err_by_name[right_file.name])

                # 3. 网页/API 也不能对已知序列号的视频强改与 kit 冲突的侧别
                app = OrganizerApplication(config.resolved_document(), config.workspace, store, load_kit(kit_path))
                with self.assertRaisesRegex(ValueError, "未在当前 kit_001/kit.yaml 中配置"):
                    app.edit_recordings([(rows["LEFT_SERIAL"]["id"], {"arm": "left"})])
                with self.assertRaisesRegex(ValueError, "绑定为 left"):
                    app.edit_recordings([(rows["RIGHT_SERIAL"]["id"], {"arm": "right"})])

                # 4. 重新扫描后：不在新单手 kit 的原片自动跳过并从待整理索引移除，在新 kit 里换手的自动切到 left
                summary = scan(store, config.inbox, kit=load_kit(kit_path))
                self.assertEqual(summary["skipped_other_kit"], {"LEFT_SERIAL": 1})
                rows_after = {row["camera_serial"]: row for row in store.list_recordings("all")}
                self.assertNotIn("LEFT_SERIAL", rows_after)
                self.assertEqual(rows_after["RIGHT_SERIAL"]["arm"], "left")

                # 5. 无需手动忽略，仅剩 RIGHT_SERIAL 作为单手 left 正常通过
                ready_plan = build_plan(store, config.resolved_document())
                self.assertTrue(ready_plan["ready"])
                self.assertEqual(len(ready_plan["entries"]), 1)
                self.assertEqual(ready_plan["entries"][0]["arm"], "left")

    def test_validate_x3_4k60_accepts_only_single_3840x1920_59_94fps(self):
        good = [{"codec_type": "video", "width": 3840, "height": 1920, "avg_frame_rate": "60000/1001"}]
        self.assertIsNone(validate_x3_4k60(good, filename="VID_20261209_074807_00_221.insv"))

        # 5.7K 30fps 主文件与副镜头分离文件
        bad_5k7 = [{"codec_type": "video", "width": 2880, "height": 2880, "avg_frame_rate": "30000/1001"}]
        msg_main = validate_x3_4k60(bad_5k7, filename="VID_20261209_074714_00_220.insv")
        self.assertIn("2880×2880", msg_main)
        self.assertIn("5.7K 30fps 模式", msg_main)
        msg_sub = validate_x3_4k60(bad_5k7, filename="VID_20261209_074714_10_220.insv")
        self.assertIn("副镜头分离文件", msg_sub)

        # 4K 30fps（帧率不对）
        bad_fps = [{"codec_type": "video", "width": 3840, "height": 1920, "avg_frame_rate": "30000/1001"}]
        self.assertIn("29.97 fps", validate_x3_4k60(bad_fps))

        # 无视频流 / 多视频流
        self.assertIn("未检测到视频流", validate_x3_4k60([{"codec_type": "audio"}]))
        self.assertIn("2 路视频流", validate_x3_4k60(good + good))

    def test_file_hash_cache_hits_stable_files_and_invalidates_on_change(self):
        import os
        from insv_organizer.recordings.content import FileHashCache, file_hash

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sample = root / "clip.insv"
            sample.write_bytes(b"payload-v1")
            expected_v1 = file_hash(sample)
            cache_path = root / "workspace/hash_cache.json"

            # 刚写入 (<1s) 的文件触发 racy-git 防护，不缓存、实时计算
            cache = FileHashCache(cache_path)
            self.assertEqual(cache.hash_file(sample), expected_v1)
            cache.save()
            self.assertFalse(cache_path.exists())

            # 把 mtime 拨回 10 秒前成为稳定文件 → 写入持久化缓存
            old = time.time() - 10
            os.utime(sample, (old, old))
            self.assertEqual(cache.hash_file(sample), expected_v1)
            cache.save()
            self.assertTrue(cache_path.is_file())

            # 重启加载缓存后直接命中，无需再次调用 file_hash
            reloaded = FileHashCache(cache_path)
            with mock.patch("insv_organizer.recordings.content.file_hash", side_effect=AssertionError("should hit cache")):
                self.assertEqual(reloaded.hash_file(sample), expected_v1)

            # 文件内容被改写后自动失效重算
            sample.write_bytes(b"payload-v2-changed")
            self.assertEqual(reloaded.hash_file(sample), file_hash(sample))

            # 损坏缓存文件自动忽略，不影响计算
            cache_path.write_text("{corrupt", encoding="utf-8")
            self.assertEqual(FileHashCache(cache_path).hash_file(sample), file_hash(sample))

    def test_file_hash_cache_incremental_flush_and_rotational_serialization(self):
        import concurrent.futures
        import os
        import threading
        from insv_organizer.recordings import content as content_module
        from insv_organizer.recordings.content import FileHashCache, file_hash

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache_path = root / "workspace/hash_cache.json"
            old = time.time() - 10
            files = []
            for idx in range(4):
                item = root / f"clip_{idx}.insv"
                item.write_bytes(f"payload-{idx}".encode())
                os.utime(item, (old, old))
                files.append(item)

            # 1. flush_every=2：算满 2 个稳定文件即自动落盘，无需等到显式 save()
            cache = FileHashCache(cache_path, flush_every=2)
            cache.hash_file(files[0])
            self.assertFalse(cache_path.exists())
            cache.hash_file(files[1])
            self.assertTrue(cache_path.is_file())

            # 2. 机械盘（rotational=True）下多线程未命中哈希按块设备串行执行，禁止并发抢磁头
            active = 0
            max_active = 0
            counter_lock = threading.Lock()
            real_hash = file_hash

            def tracked_hash(path: Path) -> str:
                nonlocal active, max_active
                with counter_lock:
                    active += 1
                    max_active = max(max_active, active)
                try:
                    time.sleep(0.01)
                    return real_hash(path)
                finally:
                    with counter_lock:
                        active -= 1

            rotational_cache = FileHashCache(root / "workspace/rot.json", flush_every=10)
            with (
                mock.patch.object(content_module, "_is_rotational_device", return_value=True),
                mock.patch.object(content_module, "file_hash", side_effect=tracked_hash),
                concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool,
            ):
                results = list(pool.map(rotational_cache.hash_file, files))
            self.assertEqual(results, [real_hash(item) for item in files])
            self.assertEqual(max_active, 1)

    def test_commit_populates_hash_cache_for_zero_read_rescan(self):
        import os
        from insv_organizer.configuration.kit import load_kit
        from insv_organizer.workflow.inbox import scan_inbox

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = self.make_config(root)
            config.kit_yaml.write_text("arms:\n  right:\n    serial: RIGHT_SERIAL\n", encoding="utf-8")
            document = config.resolved_document()
            clip = config.inbox / "VID_20261115_100000_00_001.insv"
            clip.write_bytes(b"stable-camera-payload")
            old = time.time() - 30
            os.utime(clip, (old, old))

            store = RecordingStore(config.workspace / "index.sqlite")
            kit = load_kit(config.kit_yaml)
            with (
                mock.patch("insv_organizer.recordings.scanner.probe_video", return_value=(12.0, None)),
                mock.patch("insv_organizer.recordings.scanner.read_camera_serial", return_value="RIGHT_SERIAL"),
            ):
                scan_inbox(store, document, kit)
                row = store.list_recordings("all")[0]
                store.update_recording(
                    row["id"],
                    {"role": "work", "task_id": "demo_task", "batch_id": "20261115_001", "take_id": "take_001"},
                )
                commit(store, document)

                # 提交已将 source 与归档 target 写入 hash_cache.json，后续重扫零次触发 file_hash 读盘
                fresh_store = RecordingStore(root / "rescan.sqlite")
                with mock.patch(
                    "insv_organizer.recordings.content.file_hash",
                    side_effect=AssertionError("rescan should hit hash_cache without reading disk"),
                ):
                    rescan = scan_inbox(fresh_store, document, kit)
                self.assertEqual(rescan["archived"], 1)
                self.assertEqual(rescan["indexed"], 0)

    def test_commit_rejects_source_modified_after_scan(self):
        from insv_organizer.configuration.kit import load_kit
        from insv_organizer.workflow.inbox import scan_inbox

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = self.make_config(root)
            config.kit_yaml.write_text("arms:\n  right:\n    serial: RIGHT_SERIAL\n", encoding="utf-8")
            document = config.resolved_document()
            clip = config.inbox / "VID_20261115_100000_00_001.insv"
            clip.write_bytes(b"original-payload-0001")
            store = RecordingStore(config.workspace / "index.sqlite")
            kit = load_kit(config.kit_yaml)
            with (
                mock.patch("insv_organizer.recordings.scanner.probe_video", return_value=(12.0, None)),
                mock.patch("insv_organizer.recordings.scanner.read_camera_serial", return_value="RIGHT_SERIAL"),
            ):
                scan_inbox(store, document, kit)
            row = store.list_recordings("all")[0]
            store.update_recording(
                row["id"],
                {"role": "work", "task_id": "demo_task", "batch_id": "20261115_001", "take_id": "take_001"},
            )
            clip.write_bytes(b"swapped-payload-999999")
            with self.assertRaisesRegex(ValueError, "原片在扫描后发生变化"):
                commit(store, document)
            self.assertFalse((config.output_root / "tasks/demo_task/20261115_001").exists())


if __name__ == "__main__":
    unittest.main()
