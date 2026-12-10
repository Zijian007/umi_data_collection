"""Kit configuration: the single source of truth for camera-side bindings."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from ruamel.yaml import YAML


@dataclass(frozen=True)
class KitDefinition:
    source: Path
    serial_to_arm: dict[str, str]

    @property
    def name(self) -> str:
        return self.source.parent.name

    def arm_for_serial(self, serial: str | None) -> str | None:
        return self.serial_to_arm.get(serial) if serial else None


@dataclass(frozen=True)
class KitCatalog:
    """一个或多个候选 kit 的集合；同一相机序列号在集合内唯一。"""

    kits: tuple[KitDefinition, ...]
    serial_to_kit: dict[str, tuple[KitDefinition, str]]

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(kit.name for kit in self.kits)

    @property
    def source(self) -> Path:
        return self.kits[0].source

    @property
    def serial_to_arm(self) -> dict[str, str]:
        return {serial: arm for serial, (_, arm) in self.serial_to_kit.items()}

    def resolve_serial(self, serial: str | None) -> tuple[KitDefinition, str] | None:
        return self.serial_to_kit.get(serial) if serial else None

    def arm_for_serial(self, serial: str | None) -> str | None:
        resolved = self.resolve_serial(serial)
        return resolved[1] if resolved is not None else None

    def kit_for_serial(self, serial: str | None) -> KitDefinition | None:
        resolved = self.resolve_serial(serial)
        return resolved[0] if resolved is not None else None


def load_kit(path: str | Path | None) -> KitDefinition | None:
    if path in (None, ""):
        return None
    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"kit.yaml 不存在：{source}")
    with source.open("r", encoding="utf-8") as stream:
        document = YAML(typ="safe").load(stream) or {}
    arms = document.get("arms")
    if not isinstance(arms, dict) or not arms:
        raise ValueError(f"kit.yaml 缺少 arms：{source}")
    serial_to_arm: dict[str, str] = {}
    for arm, binding in arms.items():
        if arm not in {"left", "right"}:
            raise ValueError(f"kit.yaml 只支持 left/right，收到：{arm}")
        if not isinstance(binding, dict) or not isinstance(binding.get("serial"), str) or not binding["serial"].strip():
            raise ValueError(f"kit.yaml 的 {arm}.serial 必须是非空字符串")
        serial = binding["serial"].strip()
        if serial in serial_to_arm:
            raise ValueError(f"kit.yaml 中相机序列号重复：{serial}")
        serial_to_arm[serial] = arm
    return KitDefinition(source, serial_to_arm)


def load_kits(paths: Sequence[str | Path]) -> KitCatalog:
    if not paths:
        raise ValueError("至少需要配置一个 kit")
    loaded: list[KitDefinition] = []
    seen_sources: set[Path] = set()
    serial_to_kit: dict[str, tuple[KitDefinition, str]] = {}
    for raw in paths:
        kit = load_kit(raw)
        if kit is None:
            raise ValueError("候选 kit 路径不能为空")
        if kit.source in seen_sources:
            raise ValueError(f"候选 kit 重复配置：{kit.name}")
        seen_sources.add(kit.source)
        for serial, arm in kit.serial_to_arm.items():
            if serial in serial_to_kit:
                first_kit = serial_to_kit[serial][0]
                raise ValueError(
                    f"相机序列号 {serial} 同时出现在 {first_kit.name} 和 {kit.name} 中，存在归属冲突"
                )
            serial_to_kit[serial] = (kit, arm)
        loaded.append(kit)
    return KitCatalog(tuple(loaded), serial_to_kit)


def as_kit_catalog(kit: KitDefinition | KitCatalog | None) -> KitCatalog | None:
    if kit is None or isinstance(kit, KitCatalog):
        return kit
    return KitCatalog(
        kits=(kit,),
        serial_to_kit={serial: (kit, arm) for serial, arm in kit.serial_to_arm.items()},
    )
