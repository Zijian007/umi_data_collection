from __future__ import annotations

import tempfile
import threading
import time
import unittest
from unittest import mock
from http import HTTPStatus
from pathlib import Path

from ruamel.yaml import YAML

from insv_organizer.cli import reset_session_state
from insv_organizer.recordings import preview
from insv_organizer.workflow.commit import build_plan
from insv_organizer.workflow.inbox import scan_inbox
from insv_organizer.workflow.timeline import organize
from insv_organizer.configuration.app import load_config
from insv_organizer.web.server import OrganizerApplication, OrganizerHandler
from insv_organizer.recordings.store import RecordingStore


class OrganizerConfigTest(unittest.TestCase):
    def write_config(self, root: Path, *, paths: dict | None = None, **sections) -> Path:
        (root / "inbox").mkdir(exist_ok=True)
        kit = root / "hardware/kits/kit_001/kit.yaml"
        kit.parent.mkdir(parents=True, exist_ok=True)
        kit.write_text("arms:\n  left:\n    serial: L\n  right:\n    serial: R\n", encoding="utf-8")
        poster = root / "hardware/environment_poster/environment_poster.json"
        poster.parent.mkdir(parents=True, exist_ok=True)
        poster.write_text("{}", encoding="utf-8")
        source = root / "organize.yaml"
        document = {
            "paths": {"inbox": "inbox", "output_root": "output", "workspace": "workspace",
                      "kit_yaml": "hardware/kits/kit_001/kit.yaml", **(paths or {})},
            **sections,
        }
        with source.open("w", encoding="utf-8") as stream:
            YAML().dump(document, stream)
        return source

    def test_single_task_is_resolved_from_yaml(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = load_config(self.write_config(root, task={"id": "kitchen", "name": "厨房"}))
            self.assertEqual(config.resolved_document()["task"], {"id": "kitchen", "name": "厨房"})
            self.assertEqual(config.inbox, root / "inbox")
            self.assertEqual(config.kit_yaml, root / "hardware/kits/kit_001/kit.yaml")

    def test_external_catalog_and_missing_task_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(ValueError, "paths 含未知字段.*scene_catalog"):
                load_config(self.write_config(root, task={"id": "shelf"}, paths={"scene_catalog": "scenes.yaml"}))
            with self.assertRaisesRegex(ValueError, "task.id"):
                load_config(self.write_config(root))

    def test_kit_is_required_and_validated_at_startup(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(ValueError, "kit_yaml 必须填写"):
                load_config(self.write_config(root, task={"id": "shelf"}, paths={"kit_yaml": ""}))
            with self.assertRaisesRegex(FileNotFoundError, "kit.yaml 不存在"):
                load_config(self.write_config(root, task={"id": "shelf"}, paths={"kit_yaml": "hardware/kits/absent/kit.yaml"}))

    def test_kit_without_umi_poster_layout_can_organize(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = self.write_config(root, task={"id": "shelf"})
            (root / "hardware/environment_poster/environment_poster.json").unlink()
            self.assertEqual(load_config(source).kit_yaml.parent.name, "kit_001")

    def test_legacy_config_fields_are_rejected(self):
        cases = [
            ({"schema_version": 2}, "配置文件顶层.*schema_version"),
            ({"auto": {"scene": "kitchen", "enabled": True}}, "配置文件顶层.*auto"),
            ({"server": {"port": 9000}}, "配置文件顶层.*server"),
            ({"logging": {"file_enabled": False}}, "logging.*file_enabled"),
            ({"scene": {"id": "kitchen"}}, "配置文件顶层.*scene"),
            ({"scenes": [{"id": "kitchen"}]}, "配置文件顶层.*scenes"),
        ]
        cases.extend(({"run": {key: value}}, f"run 含未知字段.*{key}") for key, value in (
            ("append", "batch_001"), ("confirm", False), ("mapless", True),
            ("expand_arms", False), ("instruction", "任务"),
        ))
        cases.extend(({"suggestions": {key: 2}}, f"suggestions 含未知字段.*{key}") for key in (
            "mapping_duration_threshold_seconds", "pair_offset_spread_seconds", "max_clock_offset_seconds",
            "pair_start_tolerance_seconds", "pair_duration_tolerance_seconds",
        ))
        for sections, message in cases:
            with self.subTest(sections=sections), tempfile.TemporaryDirectory() as directory:
                source = self.write_config(Path(directory), task={"id": "kitchen"}, **sections)
                with self.assertRaisesRegex(ValueError, message):
                    load_config(source)

    def test_suggestions_and_auto_sections_are_validated_at_startup(self):
        task = {"id": "kitchen", "name": "厨房"}
        cases = [
            ({"suggestions": {"pairing": {"offset_spread_seconds": 0}}}, "必须是正数"),
            ({"suggestions": {"typo_seconds": 1}}, "未知字段"),
            ({"suggestions": {"mapping": {"enabled": "false"}}}, "suggestions.mapping.enabled"),
            ({"suggestions": {"pairing": {"max_clock_offset_seconds": 0}}}, "必须是正数"),
            ({"preview": {"enabled": 0}}, "preview.enabled"),
            ({"logging": {"enabled": None}}, "logging.enabled"),
            ({"run": {"auto": {"scene": "garage"}}}, "run.auto 含未知字段"),
            ({"run": {"web": {"scene": "kitchen"}}}, "run.web 含未知字段"),
            ({"run": {"mode": "web"}}, "run 含未知字段.*mode"),
            ({"run": {"scene": "kitchen"}}, "run 含未知字段"),
            ({"run": {"auto": {"confirm": "false"}}}, "run.auto.confirm 必须是 true 或 false"),
            ({"run": {"auto": {"append": "batch_001"}}}, "run.auto 含未知字段.*append"),
            ({"run": {"auto": {"mapless": True}}}, "run.auto 含未知字段.*mapless"),
            ({"run": {"auto": {"instruction": "任务"}}}, "run.auto 含未知字段.*instruction"),
            ({"run": {"auto": {"expand_arms": True}}}, "run.auto 含未知字段.*expand_arms"),
            ({"run": {"auto": {"enabled": "false"}}}, "run.auto.enabled"),
            ({"run": {"web": {"enabled": None}}}, "run.web.enabled.*null"),
            ({"run": {"web": {"confirm": False}}}, "run.web 含未知字段"),
            ({"run": {"web": {"port": 65536}}}, "run.web.port"),
            ({"suggestions": None}, "suggestions.*null"),
            ({"suggestions": {"mapping": {"duration_threshold_seconds": 0}}}, "必须是正数"),
            ({"logging": {"file_path": None}}, "logging.file_path.*null"),
            ({"archive": {"dedup_scope": "unknown"}}, "archive.dedup_scope.*all 或 task"),
        ]
        for sections, message in cases:
            with self.subTest(sections=sections), tempfile.TemporaryDirectory() as directory:
                source = self.write_config(Path(directory), task=task, **sections)
                with self.assertRaisesRegex(ValueError, message):
                    load_config(source)

    def test_options_resolve_defaults_once(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = self.write_config(root, task={"id": "shelf"},
                                       run={"web": {"port": 9091, "open_browser": False},
                                            "auto": {"confirm": False}})
            config = load_config(source)
            document = config.resolved_document()
            self.assertEqual(document["run"]["web"], {"enabled": False, "host": "127.0.0.1",
                                                     "port": 9091, "open_browser": False})
            self.assertEqual(document["run"]["auto"], {"enabled": True, "confirm": False})
            self.assertEqual(document["logging"]["file_path"], str(config.workspace / "logs/organizer.log"))
            self.assertEqual(document["archive"]["dedup_scope"], "all")
            self.assertFalse(document["suggestions"]["mapping"]["enabled"])
            self.assertEqual(document["suggestions"]["mapping"]["duration_threshold_seconds"], 120.0)

    def test_kit_shorthand_resolves_and_rejects_conflict_with_kit_yaml(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            kit = root / "output/hardware/kits/single_right_844t/kit.yaml"
            kit.parent.mkdir(parents=True, exist_ok=True)
            kit.write_text("arms:\n  right:\n    serial: R\n", encoding="utf-8")
            (root / "inbox").mkdir(exist_ok=True)
            source = root / "short.yaml"
            YAML().dump({
                "task": {"id": "shelf"},
                "paths": {"inbox": "inbox", "output_root": "output", "kit": "single_right_844t"},
            }, source)
            config = load_config(source)
            self.assertEqual(config.kit_yaml, kit.resolve())

            YAML().dump({
                "task": {"id": "shelf"},
                "paths": {
                    "inbox": "inbox",
                    "output_root": "output",
                    "kit": "single_right_844t",
                    "kit_yaml": str(kit),
                },
            }, source)
            with self.assertRaisesRegex(ValueError, "二选一"):
                load_config(source)

            YAML().dump({
                "task": {"id": "shelf"},
                "paths": {"inbox": "inbox", "output_root": "output", "kit": "../escape"},
            }, source)
            with self.assertRaisesRegex(ValueError, "paths.kit"):
                load_config(source)

    def test_multi_kit_list_allows_mixed_arms_and_rejects_duplicate_serials(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "inbox").mkdir(exist_ok=True)
            kits_root = root / "output/hardware/kits"
            for name, body in (
                ("single_right_844t", "arms:\n  right:\n    serial: S_844T\n"),
                ("single_right_m6t5", "arms:\n  right:\n    serial: S_M6T5\n"),
                ("dual_par3_m4cp", "arms:\n  left:\n    serial: S_PAR3\n  right:\n    serial: S_M4CP\n"),
                ("single_left_844t", "arms:\n  left:\n    serial: S_844T\n"),
            ):
                p = kits_root / name / "kit.yaml"
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(body, encoding="utf-8")

            source = root / "multi.yaml"
            # 允许不同手数配置混用（单手 + 双手），只要序列号不冲突
            YAML().dump({
                "task": {"id": "shelf"},
                "paths": {
                    "inbox": "inbox",
                    "output_root": "output",
                    "kit": ["single_right_844t", "single_right_m6t5", "dual_par3_m4cp"],
                },
            }, source)
            config = load_config(source)
            self.assertEqual(len(config.kit_yamls), 3)
            self.assertEqual(len(config.resolved_document()["paths"]["kit_yamls"]), 3)

            # 跨 kit 出现重复相机序列号必须启动报错
            YAML().dump({
                "task": {"id": "shelf"},
                "paths": {
                    "inbox": "inbox",
                    "output_root": "output",
                    "kit": ["single_right_844t", "single_left_844t"],
                },
            }, source)
            with self.assertRaisesRegex(ValueError, "S_844T.*归属冲突"):
                load_config(source)

            # 空列表拒绝
            YAML().dump({
                "task": {"id": "shelf"},
                "paths": {"inbox": "inbox", "output_root": "output", "kit": []},
            }, source)
            with self.assertRaisesRegex(ValueError, "paths.kit"):
                load_config(source)

    def test_external_output_root_falls_back_to_sibling_umi_kits(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "inbox").mkdir()
            external_out = root / "external_hdd/umi"
            external_out.mkdir(parents=True)
            sibling_kit = root / "umi_data_collection/hardware/kits/single_right_844t/kit.yaml"
            sibling_kit.parent.mkdir(parents=True)
            sibling_kit.write_text("arms:\n  right:\n    serial: S_844T\n", encoding="utf-8")

            config_dir = root / "insv_organizer/config"
            config_dir.mkdir(parents=True)
            source = config_dir / "organize.yaml"
            YAML().dump({
                "task": {"id": "shelf"},
                "paths": {
                    "inbox": str(root / "inbox"),
                    "output_root": str(external_out),
                    "kit": "single_right_844t",
                },
            }, source)
            config = load_config(source)
            self.assertEqual(config.output_root, external_out.resolve())
            self.assertEqual(config.kit_yaml, sibling_kit.resolve())

    def test_suggestion_switches_apply_to_inbox_and_batch(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = self.write_config(root, task={"id": "shelf"}, suggestions={
                "mapping": {"enabled": False, "duration_threshold_seconds": 60},
                "pairing": {"enabled": False, "offset_spread_seconds": 5},
            })
            config = load_config(source)
            document = config.resolved_document()
            store = RecordingStore(config.workspace / "index.sqlite")
            for name in ("VID_20261115_100000_00_001.insv", "VID_20261115_100001_00_002.insv"):
                (config.inbox / name).write_bytes(name.encode())
            def probe(path):
                return (30 if path.name.endswith("_001.insv") else 70), None

            with mock.patch("insv_organizer.recordings.scanner.probe_video", side_effect=probe):
                scan_inbox(store, document, None)
                self.assertTrue(all(row["suggestion_role"] is None for row in store.list_recordings("all")))
                document["suggestions"]["mapping"]["enabled"] = True
                scan_inbox(store, document, None)
                rows = store.list_recordings("all")
                self.assertEqual([row["duration_seconds"] for row in rows if row["suggestion_role"] == "mapping"], [70])
            for row, arm in zip(rows, ("left", "right"), strict=True):
                store.update_recording(row["id"], {"arm": arm, "role": "work", "task_id": "shelf", "batch_id": "batch"})
            organize(store, document)
            self.assertTrue(all(row["take_id"] is None for row in store.list_recordings("all")))
            self.assertFalse(build_plan(store, document)["ready"])
            document["suggestions"]["pairing"]["enabled"] = True
            organize(store, document)
            self.assertEqual({row["take_id"] for row in store.list_recordings("all")}, {"take_001"})

    def test_web_switches_disable_media_and_file_logging(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = self.write_config(root, task={"id": "shelf"}, preview={"enabled": False},
                                       logging={"enabled": False, "file_path": "run.log"})
            config = load_config(source)
            store = RecordingStore(config.workspace / "index.sqlite")
            with mock.patch("insv_organizer.web.server.Prewarmer") as prewarmer:
                app = OrganizerApplication(config.resolved_document(), config.workspace, store, None)
                app.refresh_media()
                prewarmer.assert_not_called()
            self.assertFalse(app.public_config()["preview"]["enabled"])
            handler = mock.Mock(application=app)
            OrganizerHandler.send_asset(handler, "1", "quick")
            self.assertEqual(handler.send_json.call_args.args[1], HTTPStatus.NOT_FOUND)
            with mock.patch("builtins.print") as terminal:
                app.log("test")
                terminal.assert_called_once_with("test", flush=True)
            self.assertFalse((root / "run.log").exists())

    def test_invalid_task_is_rejected(self):
        for task in (None, [], {}, {"id": ""}, {"id": "../shelf"}, {"id": "mapping"},
                     {"id": "shelf", "instruction": None}, {"id": "shelf", "name": 1},
                     {"id": "shelf", "enabled": False}):
            with self.subTest(task=task), tempfile.TemporaryDirectory() as directory:
                source = self.write_config(Path(directory), task=task)
                with self.assertRaisesRegex(ValueError, "task"):
                    load_config(source)

    def test_storage_defaults_and_inbox_mismatch_guard(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data_root = root / "umi_data"
            (data_root / "raw/task_a").mkdir(parents=True)
            (data_root / "raw/task_b").mkdir(parents=True)
            kit = data_root / "hardware/kits/single_right_844t/kit.yaml"
            kit.parent.mkdir(parents=True)
            kit.write_text("arms:\n  right:\n    serial: S_844T\n", encoding="utf-8")

            source = root / "organize.yaml"
            YAML().dump({
                "task": {"id": "task_a", "instruction": "Pick A"},
                "paths": {"kit": "single_right_844t"},
            }, source)
            with mock.patch.dict("os.environ", {"UMI_DATA_ROOT": str(data_root)}):
                config = load_config(source)
                self.assertEqual(config.output_root, data_root.resolve())
                self.assertEqual(config.inbox, (data_root / "raw/task_a").resolve())

                # 仅覆写扫描目录指向 task_b 而未给新指令时，防串台立即报错拦截
                with self.assertRaisesRegex(ValueError, "防止原片与任务指令串台"):
                    load_config(source, overrides={"paths": {"inbox": str(data_root / "raw/task_b")}})

                # 仅切换任务名为 task_b 而未给新指令时，同样防串台报错拦截
                with self.assertRaisesRegex(ValueError, "防止旧任务指令串台"):
                    load_config(source, overrides={"task": {"id": "task_b"}})

                # 同步传入新指令后允许通过
                overridden = load_config(source, overrides={
                    "task": {"id": "task_b", "instruction": "Pick B"},
                    "paths": {"inbox": str(data_root / "raw/task_b")},
                })
                self.assertEqual(overridden.task_id, "task_b")
                self.assertEqual(overridden.inbox, (data_root / "raw/task_b").resolve())


class SessionStateTest(unittest.TestCase):
    def test_startup_clears_index_and_partial_files_but_keeps_cached_media_logs_and_journals(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            store = RecordingStore(workspace / "index.sqlite")
            store.upsert_recording({"source_path": "/old/VID.insv", "source_name": "VID.insv", "size_bytes": 1,
                                    "modified_at": 0.0})
            files = ("thumbnails/abc.jpg", "thumbnails/.abc.jpg.partial.jpg", "previews/abc.quick-12.mp4",
                     "logs/organizer.log", "journals/c1.json")
            for name in files:
                (workspace / name).parent.mkdir(parents=True, exist_ok=True)
                (workspace / name).write_text("x", encoding="utf-8")

            reset_session_state(workspace)

            self.assertEqual([name for name in files if not (workspace / name).exists()],
                             ["thumbnails/.abc.jpg.partial.jpg"])
            self.assertEqual(RecordingStore(workspace / "index.sqlite").list_recordings("all"), [])
            reset_session_state(workspace / "absent")  # 首次启动时工作目录还不存在


class MediaCacheTest(unittest.TestCase):
    def recording(self, root: Path, name: str, **overrides) -> dict:
        source = root / name
        source.write_bytes(b"x")
        return {"id": 1, "source_path": str(source), "source_name": name, "size_bytes": 1, "modified_at": 1.0,
                **overrides}

    def fake_ffmpeg(self, calls: list):
        def run(command, *, low_priority=False):
            calls.append((command[command.index("-i") + 1], low_priority))
            time.sleep(0.05)
            Path(command[-1]).write_bytes(b"media")
        return mock.patch.object(preview, "_run", side_effect=run)

    def test_media_key_follows_content_not_database_id(self):
        with tempfile.TemporaryDirectory() as directory:
            recording = self.recording(Path(directory), "VID.insv")
            self.assertEqual(preview.media_key(recording), preview.media_key({**recording, "id": 99}))
            self.assertNotEqual(preview.media_key(recording), preview.media_key({**recording, "modified_at": 2.0}))
            self.assertNotEqual(preview.media_key(recording), preview.media_key({**recording, "size_bytes": 2}))

    def test_prune_keeps_only_current_inbox_media(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            current, old = self.recording(root, "current.insv"), self.recording(root, "old.insv")
            with self.fake_ffmpeg([]):
                kept = preview.ensure_thumbnail(current, root / "workspace")
                dropped = preview.ensure_quick_preview(old, root / "workspace")
            self.assertEqual(preview.prune_media(root / "workspace", [current]), 1)
            self.assertTrue(kept.is_file())
            self.assertFalse(dropped.exists())

    def test_concurrent_requests_generate_each_asset_once(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            recording = self.recording(root, "VID.insv")
            calls: list = []
            with self.fake_ffmpeg(calls):
                threads = [threading.Thread(target=preview.ensure_thumbnail, args=(recording, root / "workspace"))
                           for _ in range(4)]
                for thread in threads:
                    thread.start()
                for thread in threads:
                    thread.join()
            self.assertEqual(len(calls), 1)

    def test_prewarmer_builds_thumbnails_then_quick_previews_at_low_priority(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            recordings = [self.recording(root, f"VID_{index}.insv", id=index) for index in range(3)]
            calls: list = []
            with self.fake_ffmpeg(calls):
                warmer = preview.Prewarmer(root / "workspace", {}, workers=1)
                warmer.restart(recordings)
                warmer.wait()
            self.assertEqual(len(calls), 6)
            self.assertTrue(all(low for _, low in calls))
            self.assertEqual([Path(source).name for source, _ in calls[:3]], ["VID_0.insv", "VID_1.insv", "VID_2.insv"])
            for recording in recordings:
                key = preview.media_key(recording)
                self.assertTrue((root / "workspace/thumbnails" / f"{key}.jpg").is_file())
                self.assertTrue((root / "workspace/previews" / f"{key}.quick-12.mp4").is_file())


if __name__ == "__main__":
    unittest.main()
