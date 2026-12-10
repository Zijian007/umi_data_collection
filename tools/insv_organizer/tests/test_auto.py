"""命令行自动模式：不开网页，接受全部建议后确认提交。"""
from __future__ import annotations

import contextlib
import io
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from ruamel.yaml import YAML

from insv_organizer.cli import main, start_session
from insv_organizer.configuration.app import load_config
from insv_organizer.configuration.kit import load_kit
from insv_organizer.web.server import OrganizerApplication
from insv_organizer.workflow.auto import next_batch_id
from insv_organizer.workflow.inbox import scan_inbox

try:
    from . import test_core  # 按模块导入，避免把其中的测试类重复收集进本模块
except ImportError:
    import test_core  # type: ignore[no-redef]

# 文件名 → (序列号, 时长秒)；建图阈值默认 120 秒。右手相机时钟快约 32 秒，停止录制也不同步。
CLIPS = {
    "VID_20261123_100032_00_051.insv": ("RIGHT_SERIAL", 300.0),   # 共享建图（右手相机）
    "VID_20261123_100500_00_066.insv": ("LEFT_SERIAL", 27.0),     # take_001 左
    "VID_20261123_100532_00_052.insv": ("RIGHT_SERIAL", 33.0),    # take_001 右
    "VID_20261123_101000_00_067.insv": ("LEFT_SERIAL", 20.0),     # take_002 左
    "VID_20261123_101033_00_053.insv": ("RIGHT_SERIAL", 25.0),    # take_002 右
}


class AutoModeTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        test_core.OrganizerCoreTest("run").make_config(self.root)
        self.config = str(self.root / "config.yaml")
        # 该组用例的 CLIPS 包含 300s 共享建图视频，因此显式开启建图建议；默认值关闭另由专项用例验证
        self.configure_auto("suggestions:\n  mapping:\n    enabled: true\n")
        self.clips = dict(CLIPS)
        for name in self.clips:
            (self.root / "inbox" / name).write_bytes(name.encode())
        for target, fake in (("read_camera_serial", lambda path: self.clips[path.name][0]),
                             ("probe_video", lambda path: (self.clips[path.name][1], None))):
            patcher = mock.patch(f"insv_organizer.recordings.scanner.{target}", side_effect=fake)
            patcher.start()
            self.addCleanup(patcher.stop)

    def run_cli(self, *args: str, answer: str | None = None, command: list[str] | None = None) -> tuple[int, str]:
        output = io.StringIO()
        stdin = mock.patch("builtins.input", side_effect=EOFError if answer is None else lambda prompt: answer)
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output), stdin:
            code = main(["--config", self.config, *(["auto"] if command is None else command), *args])
        return code, output.getvalue()

    def configure_auto(self, section: str) -> None:
        with open(self.config, "a", encoding="utf-8") as stream:
            stream.write(section)

    def configure_instruction(self, instruction: str) -> None:
        path = Path(self.config)
        yaml = YAML()
        document = yaml.load(path)
        document["scene"]["instruction"] = instruction
        yaml.dump(document, path)

    def batch(self, name: str) -> Path:
        return self.root / "output/scenes/scene" / name

    def test_accepts_suggestions_and_commits_after_confirmation(self):
        code, output = self.run_cli(answer="y")
        self.assertEqual(code, 0, output)
        batch = self.batch("20261123_001")  # 批次名取录制日期 + 序号
        self.assertTrue((batch / "mapping/epoch_001/VID_20261123_100032_00_051.insv").is_file())
        self.assertTrue((batch / "take_001/left/VID_20261123_100500_00_066.insv").is_file())
        self.assertTrue((batch / "take_001/right/VID_20261123_100532_00_052.insv").is_file())
        self.assertTrue((batch / "take_002/left/VID_20261123_101000_00_067.insv").is_file())
        self.assertTrue((batch / "take_002/right/VID_20261123_101033_00_053.insv").is_file())
        self.assertIn("右手相机比左手相机的文件名时间晚 32.5s", output)
        tasks = YAML(typ="safe").load((batch / "collection.yaml").read_text(encoding="utf-8"))["capture"]["tasks"]
        self.assertEqual({take: set(item["recordings"]) for take, item in tasks.items()},
                         {"take_001": {"left", "right"}, "take_002": {"left", "right"}})
        # SD 卡原文件保留
        self.assertTrue(all((self.root / "inbox" / name).is_file() for name in self.clips))

    def test_declining_or_non_interactive_without_yes_writes_nothing(self):
        for answer in ("n", None):  # None：非交互环境读到 EOF
            with self.subTest(answer=answer):
                code, output = self.run_cli(answer=answer)
                self.assertEqual(code, 1, output)
                self.assertIn("已取消", output)
                self.assertFalse((self.root / "output/scenes").exists())

    def test_yes_skips_confirmation_and_next_run_gets_a_new_batch(self):
        self.assertEqual(self.run_cli("--yes")[0], 0)
        self.assertEqual(next_batch_id(self.root / "output", "scene", "20261123"), "20261123_002")

    def test_unresolvable_recordings_abort_before_copying(self):
        self.clips["VID_20261123_100500_00_066.insv"] = (None, 30.0)  # 无法识别相机序列号，侧别未知
        code, output = self.run_cli("--yes")
        self.assertEqual(code, 1, output)
        self.assertIn("VID_20261123_100500_00_066.insv", output)
        self.assertIn("请改用网页处理", output)
        self.assertFalse((self.root / "output/scenes").exists())

    def test_extra_clip_on_one_camera_aborts_with_both_sequences(self):
        name = "VID_20261123_101500_00_068.insv"  # 左手多一段试拍：按顺序配对会错位
        self.clips[name] = ("LEFT_SERIAL", 5.0)
        (self.root / "inbox" / name).write_bytes(name.encode())
        code, output = self.run_cli("--yes")
        self.assertEqual(code, 1, output)
        self.assertIn("左手 3 段、右手 2 段", output)
        self.assertIn("右 （无）", output)  # 序列对照里能看到多出来的那一段
        self.assertFalse((self.root / "output/scenes").exists())

    def test_auto_submits_a_batch_without_mapping_recordings(self):
        (self.root / "inbox/VID_20261123_100032_00_051.insv").unlink()
        self.configure_instruction("Pick up the cup")
        code, output = self.run_cli("--yes")
        self.assertEqual(code, 0, output)
        self.assertIn("./umi-scene.sh run output/scenes/scene/20261123_001", output)
        collection = YAML(typ="safe").load(self.batch("20261123_001") / "collection.yaml")
        self.assertEqual(collection["capture"]["mapping"], {})
        self.assertTrue(all("instruction" not in task for task in collection["capture"]["tasks"].values()))
        self.assertEqual(collection["capture"]["instruction"], "Pick up the cup")

    def test_removed_arguments_are_rejected(self):
        for flag in ("--scene", "--append", "--instruction", "--expand-arms", "--mapless"):
            with self.subTest(flag=flag), self.assertRaises(SystemExit) as error:
                self.run_cli(flag)
            self.assertEqual(error.exception.code, 2)

    def test_second_submission_starts_a_new_batch_after_restart(self):
        self.configure_instruction("First instruction")
        self.assertEqual(self.run_cli("--yes")[0], 0)
        original = (self.batch("20261123_001") / "collection.yaml").read_bytes()
        extra = {"VID_20261123_110000_00_070.insv": ("LEFT_SERIAL", 20.0),
                 "VID_20261123_110032_00_056.insv": ("RIGHT_SERIAL", 22.0)}
        self.clips.update(extra)
        for name in extra:
            (self.root / "inbox" / name).write_bytes(name.encode())
        self.configure_instruction("Second instruction")
        code, output = self.run_cli("--yes")
        self.assertEqual(code, 0, output)
        self.assertIn("跳过已归档原片 5 个", output)
        self.assertEqual((self.batch("20261123_001") / "collection.yaml").read_bytes(), original)
        collection = YAML(typ="safe").load(self.batch("20261123_002") / "collection.yaml")
        self.assertEqual(list(collection["capture"]["tasks"]), ["take_001"])
        self.assertEqual(set(collection["capture"]["tasks"]["take_001"]["recordings"]), {"left", "right"})
        self.assertEqual(collection["capture"]["instruction"], "Second instruction")

    def test_legacy_auto_config_is_rejected_before_scanning(self):
        self.configure_auto("auto:\n  scene: scene\n  confirm: false\n")
        with mock.patch("insv_organizer.cli.start_session") as start:
            code, output = self.run_cli("--yes")
            self.assertEqual(code, 2, output)
            self.assertIn("配置文件顶层 含未知字段", output)
            self.assertIn("auto", output)
            start.assert_not_called()

    def test_config_check_is_read_only_and_prints_effective_values(self):
        config = load_config(self.config)
        config.workspace.rmdir()
        config.output_root.rmdir()
        code, output = self.run_cli(command=["config", "check"])
        self.assertEqual(code, 0, output)
        effective = json.loads(output)
        self.assertEqual(effective["scene"]["id"], "scene")
        self.assertEqual(effective["paths"]["workspace"], str(config.workspace))
        self.assertEqual(effective["run"]["web"]["port"], 9088)
        self.assertFalse(config.workspace.exists())
        self.assertFalse(config.output_root.exists())

    def test_two_disabled_entries_stop_before_scanning(self):
        self.configure_auto("run:\n  web:\n    enabled: false\n  auto:\n    enabled: false\n")
        with mock.patch("insv_organizer.cli.start_session") as start:
            for command in ([], ["web"], ["auto"], ["config", "check"]):
                code, output = self.run_cli(command=command)
                self.assertEqual(code, 2, output)
                self.assertIn("两个入口都已关闭", output)
            start.assert_not_called()

    def test_web_only_runs_by_default_and_explicit_auto_is_rejected(self):
        self.configure_auto("run:\n  auto:\n    enabled: false\n")
        with mock.patch("insv_organizer.cli.start_session") as start:
            code, output = self.run_cli()
            self.assertEqual(code, 2, output)
            self.assertIn("run.auto.enabled", output)
            start.assert_not_called()
        with mock.patch("insv_organizer.web.server.serve") as serve:
            code, output = self.run_cli(command=[])
            self.assertEqual(code, 0, output)
            serve.assert_called_once()

    def test_auto_only_runs_by_default_and_explicit_web_is_rejected(self):
        self.configure_auto(
            "run:\n  web:\n    enabled: false\n"
            "  auto:\n    enabled: true\n    confirm: false\n")
        with mock.patch("insv_organizer.cli.start_session") as start:
            code, output = self.run_cli(command=["web"])
            self.assertEqual(code, 2, output)
            self.assertIn("run.web.enabled", output)
            start.assert_not_called()
        code, output = self.run_cli(command=[])
        self.assertEqual(code, 0, output)
        self.assertTrue((self.batch("20261123_001") / "collection.yaml").is_file())

    def test_default_runs_auto_and_explicit_web_still_opens_with_minimal_config(self):
        with mock.patch("insv_organizer.web.server.serve") as serve:
            # 无子命令默认优先走 auto（需确认，输入 n 取消且不启动网页）
            code, output = self.run_cli(answer="n", command=[])
            self.assertEqual(code, 1, output)
            self.assertIn("已取消", output)
            serve.assert_not_called()
            self.assertFalse(self.batch("20261123_001").exists())
            # 显式 web 子命令随时可直接打开网页
            self.assertEqual(self.run_cli(command=["web"])[0], 0)
            serve.assert_called_once()

    def test_default_mapping_suggestion_is_disabled_for_poster_vio(self):
        # 移除 suggestions 段恢复默认最小配置，且只放单手工作视频（含一段 300s 长任务视频）
        path = Path(self.config)
        yaml = YAML()
        document = yaml.load(path)
        document.pop("suggestions", None)
        yaml.dump(document, path)
        kit_path = load_config(self.config).kit_yaml
        kit_path.write_text("arms:\n  right:\n    serial: RIGHT_SERIAL\n", encoding="utf-8")
        for path in list((self.root / "inbox").glob("*.insv")):
            path.unlink()
        name = "VID_20261123_100032_00_051.insv"
        (self.root / "inbox" / name).write_bytes(name.encode())
        code, output = self.run_cli("--yes")
        self.assertEqual(code, 0, output)
        collection = YAML(typ="safe").load(self.batch("20261123_001") / "collection.yaml")
        self.assertEqual(collection["capture"]["mapping"], {})
        self.assertEqual(list(collection["capture"]["tasks"]), ["take_001"])

    def test_web_uses_one_scene_and_instruction_and_publishes_new_batch(self):
        self.configure_instruction("把盒子放到货架上")
        config = load_config(self.config)
        store, initial = start_session(config)
        application = OrganizerApplication(config.resolved_document(), config.workspace, store,
                                           load_kit(config.kit_yaml), archived_count=initial["archived"])
        self.assertEqual(application.public_config()["scene"]["id"], "scene")
        with self.assertRaisesRegex(ValueError, "场景和批次由配置"):
            application.stage({"scene_id": "other", "batch_id": "previous"})
        draft = application.stage({})
        self.assertEqual(draft, {"scene_id": "scene", "batch_id": "20261123_001"})
        self.assertEqual(application.timeline()["plan"]["batches"]["scene/20261123_001"]["instruction"],
                         "把盒子放到货架上")
        application.start_commit(application.batch_key(draft))
        deadline = time.monotonic() + 5
        while application.jobs.running() and time.monotonic() < deadline:
            time.sleep(0.01)
        job = application.jobs.snapshot()
        self.assertEqual(job["state"], "done", job)
        collection = YAML(typ="safe").load(self.batch("20261123_001") / "collection.yaml")
        self.assertEqual(collection["capture"]["instruction"], "把盒子放到货架上")
        with self.assertRaisesRegex(ValueError, "没有待提交"):
            application.batch_key(draft)

    def test_restart_skips_archived_files_even_after_moving_within_inbox(self):
        self.assertEqual(self.run_cli("--yes")[0], 0)
        inbox = self.root / "inbox"
        (inbox / "left").mkdir()
        name = next(iter(CLIPS))
        (inbox / name).rename(inbox / "left" / name)
        code, output = self.run_cli("--yes")
        self.assertEqual(code, 0, output)
        self.assertIn("跳过已归档原片 5 个", output)
        self.assertIn("收件箱没有待整理的视频", output)
        self.assertFalse(self.batch("20261123_002").exists())
        self.assertEqual(len(list(inbox.rglob("*.insv"))), len(CLIPS))

    def test_scene_scope_allows_archiving_the_same_clips_in_another_scene(self):
        code, output = self.run_cli("--yes")
        self.assertEqual(code, 0, output)
        original = (self.batch("20261123_001") / "collection.yaml").read_bytes()

        path = Path(self.config)
        yaml = YAML()
        document = yaml.load(path)
        document["scene"]["id"] = "another_scene"
        yaml.dump(document, path)
        code, output = self.run_cli("--yes")
        self.assertEqual(code, 0, output)
        self.assertIn("跳过已归档原片 5 个", output)
        new_scene = self.root / "output/scenes/another_scene"
        self.assertFalse(new_scene.exists())

        document["archive"] = {"dedup_scope": "scene"}
        yaml.dump(document, path)
        code, output = self.run_cli("--yes")
        self.assertEqual(code, 0, output)
        self.assertEqual((new_scene / "20261123_001/collection.yaml").read_bytes(), original)
        self.assertEqual((self.batch("20261123_001") / "collection.yaml").read_bytes(), original)

        code, output = self.run_cli("--yes")
        self.assertEqual(code, 0, output)
        self.assertIn("跳过已归档原片 5 个", output)
        self.assertFalse((new_scene / "20261123_002").exists())

    def test_web_rescan_keeps_new_content_and_unavailable_archive_in_inbox(self):
        self.assertEqual(self.run_cli("--yes")[0], 0)
        config = load_config(self.config)
        store, initial = start_session(config)
        self.assertEqual(initial["archived"], len(CLIPS))
        kit = load_kit(config.kit_yaml)
        document = config.resolved_document()
        application = OrganizerApplication(document, config.workspace, store, kit, archived_count=initial["archived"])
        self.assertEqual(application.timeline()["archived_count"], 5)
        self.assertEqual(application.timeline()["inbox"], [])
        originals = list(CLIPS)
        reused_name, corrupt_archive_name, missing_archive_name = originals[1:4]
        (config.inbox / reused_name).write_bytes(b"x" * len(reused_name))
        archive = self.batch("20261123_001")
        next(archive.rglob(corrupt_archive_name)).write_bytes(b"x" * len(corrupt_archive_name))
        next(archive.rglob(missing_archive_name)).unlink()
        with mock.patch.object(application, "refresh_media"):
            application.after_scan(scan_inbox(store, document, kit))
        timeline = application.timeline()
        self.assertEqual(timeline["archived_count"], 2)
        self.assertEqual({record["name"] for record in timeline["inbox"]},
                         {reused_name, corrupt_archive_name, missing_archive_name})

    def test_non_current_kit_cameras_are_auto_skipped_and_reported(self):
        kit_path = load_config(self.config).kit_yaml
        yaml = YAML()
        kit_doc = yaml.load(kit_path)
        del kit_doc["arms"]["left"]
        yaml.dump(kit_doc, kit_path)

        code, output = self.run_cli("--yes")
        self.assertEqual(code, 0, output)
        self.assertIn("跳过非当前 kit 原片 2 个（LEFT_SERIAL: 2）", output)
        collection = YAML(typ="safe").load(self.batch("20261123_001") / "collection.yaml")
        self.assertEqual({take: set(item["recordings"]) for take, item in collection["capture"]["tasks"].items()},
                         {"take_001": {"right"}, "take_002": {"right"}})
        # 被跳过的左手原片仍留在 inbox，不会被删除
        self.assertTrue((self.root / "inbox/VID_20261123_100500_00_066.insv").is_file())

    def test_all_other_kit_clips_remind_user_to_check_kit(self):
        kit_path = load_config(self.config).kit_yaml
        kit_path.write_text("arms:\n  right:\n    serial: OTHER_SERIAL\n", encoding="utf-8")
        code, output = self.run_cli("--yes")
        self.assertEqual(code, 0, output)
        self.assertIn("跳过非当前 kit 原片 5 个", output)
        self.assertIn("paths.kit", output)
        self.assertFalse((self.root / "output/scenes").exists())

    def test_content_dedup_catches_renamed_archived_and_inbox_duplicate_copies(self):
        self.assertEqual(self.run_cli("--yes")[0], 0)
        inbox = self.root / "inbox"
        # 把已归档的原片改名后重新放进 inbox（内容与大小不变），应按 size + SHA-256 识别为已归档并跳过
        first_name = next(iter(CLIPS))
        renamed = "VID_20261124_090000_00_999.insv"
        self.clips[renamed] = self.clips[first_name]
        (inbox / renamed).write_bytes((inbox / first_name).read_bytes())

        # 同时放一对新视频，并在子目录放一份改名的重复拷贝
        new_left = "VID_20261124_100000_00_101.insv"
        new_left_dup = "VID_20261124_100000_00_101_copy.insv"
        new_right = "VID_20261124_100032_00_201.insv"
        self.clips[new_left] = ("LEFT_SERIAL", 20.0)
        self.clips[new_left_dup] = ("LEFT_SERIAL", 20.0)
        self.clips[new_right] = ("RIGHT_SERIAL", 22.0)
        (inbox / new_left).write_bytes(b"unique-left-payload-01")
        (inbox / "dup").mkdir()
        (inbox / "dup" / new_left_dup).write_bytes(b"unique-left-payload-01")
        (inbox / new_right).write_bytes(b"unique-right-payload-01")

        code, output = self.run_cli("--yes")
        self.assertEqual(code, 0, output)
        self.assertIn("跳过已归档原片 6 个", output)
        self.assertIn("跳过同批重复副本 1 个", output)
        collection = YAML(typ="safe").load(self.batch("20261124_001") / "collection.yaml")
        self.assertEqual(list(collection["capture"]["tasks"]), ["take_001"])
        self.assertEqual(set(collection["capture"]["tasks"]["take_001"]["recordings"]), {"left", "right"})

    def test_invalid_format_is_auto_skipped_with_warning_and_dual_arm_mismatch_still_blocks(self):
        # 单手 kit 下：220 号（5.7K 30fps 主文件 + 无序列号副镜头文件）被自动跳过并告警，其余正常视频照常归档
        kit_path = load_config(self.config).kit_yaml
        kit_path.write_text("arms:\n  right:\n    serial: RIGHT_SERIAL\n", encoding="utf-8")
        inbox = self.root / "inbox"
        for p in list(inbox.glob("*.insv")):
            p.unlink()
        good = "VID_20261209_074807_00_221.insv"
        bad_main = "VID_20261209_074714_00_220.insv"
        bad_sub = "VID_20261209_074714_10_220.insv"
        self.clips = {
            good: ("RIGHT_SERIAL", 25.0),
            bad_main: ("RIGHT_SERIAL", 20.0),
            bad_sub: (None, 20.0),
        }
        for name in self.clips:
            (inbox / name).write_bytes(name.encode())

        def fake_probe(path):
            if "220" in path.name:
                return (20.0, None, "实测 2880×2880 @ 29.97 fps（疑似 5.7K 30fps 模式），需 3840×1920 @ 59.94 fps")
            return (self.clips[path.name][1], None, None)

        with mock.patch("insv_organizer.recordings.scanner.probe_video", side_effect=fake_probe):
            code, output = self.run_cli("--yes")
        self.assertEqual(code, 0, output)
        self.assertIn("跳过格式不符原片 2 个", output)
        self.assertIn("⚠ 警告", output)
        self.assertIn(bad_main, output)
        self.assertIn(bad_sub, output)
        collection = YAML(typ="safe").load(self.batch("20261209_001") / "collection.yaml")
        self.assertEqual(list(collection["capture"]["tasks"]), ["take_001"])
        # 跳过的文件仍保留在 inbox
        self.assertTrue((inbox / bad_main).is_file())
        self.assertTrue((inbox / bad_sub).is_file())

        # 双手 kit 下：若因跳过坏原片导致左右手数量不等，既有配对保护仍中止提交
        kit_path.write_text("arms:\n  left:\n    serial: LEFT_SERIAL\n  right:\n    serial: RIGHT_SERIAL\n", encoding="utf-8")
        for p in list(inbox.glob("*.insv")):
            p.unlink()
        self.clips = {
            "VID_20261210_100000_00_001.insv": ("LEFT_SERIAL", 20.0),
            "VID_20261210_100032_00_101.insv": ("RIGHT_SERIAL", 20.0),
            "VID_20261210_100500_00_002.insv": ("LEFT_SERIAL", 20.0),
            "VID_20261210_100532_00_220.insv": ("RIGHT_SERIAL", 20.0),  # 坏格式
        }
        for name in self.clips:
            (inbox / name).write_bytes(name.encode())
        with mock.patch("insv_organizer.recordings.scanner.probe_video", side_effect=fake_probe):
            code, output = self.run_cli("--yes")
        self.assertEqual(code, 1, output)
        self.assertIn("跳过格式不符原片 1 个", output)
        self.assertIn("左手 2 段、右手 1 段", output)
        self.assertFalse(self.batch("20261210_001").exists())

    def test_multi_kit_auto_splits_into_separate_batches_with_distinct_collection_kits(self):
        kits_root = self.root / "output/hardware/kits"
        for name, serial in (("single_right_844t", "S_844T"), ("single_right_m6t5", "S_M6T5")):
            p = kits_root / name / "kit.yaml"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(f"arms:\n  right:\n    serial: {serial}\n", encoding="utf-8")

        # 切到多候选 kit 配置（不开启建图建议）
        YAML().dump({
            "schema_version": 1,
            "scene": {"id": "scene", "instruction": "Pick up the drill"},
            "paths": {
                "inbox": str(self.root / "inbox"),
                "output_root": str(self.root / "output"),
                "workspace": str(self.root / "workspace"),
                "kit": ["single_right_844t", "single_right_m6t5"],
            },
        }, Path(self.config))

        inbox = self.root / "inbox"
        for p in list(inbox.glob("*.insv")):
            p.unlink()
        self.clips = {
            "VID_20261209_063000_00_001.insv": ("S_844T", 20.0),
            "VID_20261209_063100_00_002.insv": ("S_844T", 22.0),
            "VID_20261209_073000_00_201.insv": ("S_M6T5", 25.0),
            "VID_20261209_073100_00_202.insv": ("S_M6T5", 24.0),
            "VID_20261209_080000_00_301.insv": ("OTHER_CAM", 20.0),  # 不在任何候选 kit
        }
        for name in self.clips:
            (inbox / name).write_bytes(name.encode())

        code, output = self.run_cli("--yes")
        self.assertEqual(code, 0, output)
        self.assertIn("跳过非当前 kit 原片 1 个（OTHER_CAM: 1）", output)
        self.assertIn("共 2 个批次", output)
        c1 = YAML(typ="safe").load(self.batch("20261209_001") / "collection.yaml")
        c2 = YAML(typ="safe").load(self.batch("20261209_002") / "collection.yaml")
        self.assertEqual(c1["capture"]["kit"], "single_right_844t")
        self.assertEqual(list(c1["capture"]["tasks"]), ["take_001", "take_002"])
        self.assertEqual(c2["capture"]["kit"], "single_right_m6t5")
        self.assertEqual(list(c2["capture"]["tasks"]), ["take_001", "take_002"])
        self.assertEqual(c2["capture"]["instruction"], "Pick up the drill")

        # 网页端「按建议编排收件箱」在多候选 kit 下同样自动按 kit 拆批
        extra = {
            "VID_20261210_063000_00_003.insv": ("S_844T", 20.0),
            "VID_20261210_073000_00_203.insv": ("S_M6T5", 20.0),
        }
        self.clips.update(extra)
        for name in extra:
            (inbox / name).write_bytes(name.encode())
        loaded = load_config(self.config)
        store, initial = start_session(loaded)
        from insv_organizer.configuration.kit import load_kits
        app = OrganizerApplication(loaded.resolved_document(), loaded.workspace, store,
                                   load_kits(loaded.kit_yamls), archived_count=initial["archived"])
        draft = app.stage({})
        self.assertEqual(draft, {"scene_id": "scene", "batch_id": "20261210_001"})
        timeline = app.timeline()
        self.assertEqual(sorted(timeline["plan"]["batches"]), ["scene/20261210_001", "scene/20261210_002"])
        self.assertTrue(timeline["plan"]["ready"])

    def test_cli_overrides_work_without_subcommand_and_in_config_check(self):
        import json

        kits_root = self.root / "umi/hardware/kits"
        for name, serial in (("single_right_844t", "S_844T"), ("single_right_m6t5", "S_M6T5")):
            kit_dir = kits_root / name
            kit_dir.mkdir(parents=True, exist_ok=True)
            YAML().dump({
                "schema_version": 2,
                "arms": {"right": {"serial": serial}},
            }, kit_dir / "kit.yaml")

        alt_inbox = self.root / "alt_inbox"
        alt_inbox.mkdir()
        alt_output = self.root / "alt_output"
        (alt_output / "hardware/kits").mkdir(parents=True)
        for name, serial in (("single_right_844t", "S_844T"), ("single_right_m6t5", "S_M6T5")):
            kit_dir = alt_output / "hardware/kits" / name
            kit_dir.mkdir(parents=True, exist_ok=True)
            YAML().dump({
                "schema_version": 2,
                "arms": {"right": {"serial": serial}},
            }, kit_dir / "kit.yaml")

        self.clips = {
            "VID_20261210_090000_00_001.insv": ("S_844T", 20.0),
            "VID_20261210_090100_00_002.insv": ("S_M6T5", 22.0),
        }
        for name in self.clips:
            (alt_inbox / name).write_bytes(name.encode())

        # 1. config check 支持命令行直接覆写（支持逗号分隔和多次 --kit）
        code, output = self.run_cli(
            "--inbox", str(alt_inbox),
            "--scene", "2026_right_DiLu",
            "--instruction", "Pick up the bottle",
            "--kit", "single_right_844t",
            "--kit", "single_right_m6t5",
            "--output-root", str(alt_output),
            command=["config", "check"],
        )
        self.assertEqual(code, 0, output)
        doc = json.loads(output)
        self.assertEqual(doc["scene"]["id"], "2026_right_DiLu")
        self.assertEqual(doc["scene"]["instruction"], "Pick up the bottle")
        self.assertEqual(doc["paths"]["inbox"], str(alt_inbox.resolve()))
        self.assertEqual(doc["paths"]["output_root"], str(alt_output.resolve()))
        self.assertEqual(len(doc["paths"]["kit_yamls"]), 2)

        # 2. 省略子命令直接传覆写参数 + -y 即可完成多 kit 归档（且自动替换旧配置里的 kit_yaml）
        code, output = self.run_cli(
            "--inbox", str(alt_inbox),
            "--scene", "2026_right_DiLu",
            "--instruction", "Pick up the bottle",
            "--kit", "single_right_844t,single_right_m6t5",
            "--output-root", str(alt_output),
            "-y",
            command=[],
        )
        self.assertEqual(code, 0, output)
        self.assertIn("场景名称：2026_right_DiLu", output)
        c1 = YAML(typ="safe").load(alt_output / "scenes/2026_right_DiLu/20261210_001/collection.yaml")
        c2 = YAML(typ="safe").load(alt_output / "scenes/2026_right_DiLu/20261210_002/collection.yaml")
        self.assertEqual(c1["capture"]["instruction"], "Pick up the bottle")
        self.assertEqual({c1["capture"]["kit"], c2["capture"]["kit"]}, {"single_right_844t", "single_right_m6t5"})

        # 3. 空套件名返回配置错误码 2
        code, output = self.run_cli("--kit", "single_right_844t,,single_right_m6t5", command=["config", "check"])
        self.assertEqual(code, 2, output)
        self.assertIn("空套件名", output)


if __name__ == "__main__":
    unittest.main()
