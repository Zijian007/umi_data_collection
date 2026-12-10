from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from insv_organizer.configuration.kit import load_kit


class KitDefinitionTest(unittest.TestCase):
    def test_serial_to_arm_mapping(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "kit.yaml"
            path.write_text(
                """arms:\n  left:\n    serial: LEFT123\n  right:\n    serial: RIGHT456\n""",
                encoding="utf-8",
            )
            kit = load_kit(path)
            assert kit is not None
            self.assertEqual(kit.arm_for_serial("LEFT123"), "left")
            self.assertEqual(kit.arm_for_serial("RIGHT456"), "right")
            self.assertIsNone(kit.arm_for_serial("UNKNOWN"))

    def test_duplicate_serial_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "kit.yaml"
            path.write_text(
                """arms:\n  left:\n    serial: SAME\n  right:\n    serial: SAME\n""",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "序列号重复"):
                load_kit(path)


if __name__ == "__main__":
    unittest.main()
