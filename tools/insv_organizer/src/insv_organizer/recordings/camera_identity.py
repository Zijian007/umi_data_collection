"""Read the camera serial from an original Insta360 INSV trailer."""

from __future__ import annotations

from pathlib import Path
import struct


_MAGIC = b"8db42d694ccc418790edff439fe026bf"
_METADATA_RECORD_ID = 1


def _read_varint(payload: bytes, index: int) -> tuple[int, int]:
    value = 0
    shift = 0
    while index < len(payload):
        byte = payload[index]
        index += 1
        value |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return value, index
        shift += 7
        if shift > 63:
            break
    raise ValueError("INSV protobuf varint 无效")


def _metadata_serial(payload: bytes) -> str | None:
    index = 0
    while index < len(payload):
        key, index = _read_varint(payload, index)
        field_number, wire_type = key >> 3, key & 7
        if wire_type == 0:
            _, index = _read_varint(payload, index)
        elif wire_type == 1:
            index += 8
        elif wire_type == 2:
            length, index = _read_varint(payload, index)
            value = payload[index:index + length]
            index += length
            if field_number == 1:
                try:
                    serial = value.decode("utf-8").strip()
                except UnicodeDecodeError:
                    serial = ""
                return serial or None
        elif wire_type == 5:
            index += 4
        else:
            return None
    return None


def read_camera_serial(path: Path) -> str | None:
    """Read only the INSV trailer; do not decode video frames or IMU samples."""
    try:
        size = path.stat().st_size
        if size < 72:
            return None
        with path.open("rb") as stream:
            stream.seek(size - 32)
            if stream.read(32) != _MAGIC:
                return None
            stream.seek(size - 72)
            header = stream.read(72)
            trailer_size = struct.unpack("<I", header[32:36])[0]
            cursor = size - 72
            lower_bound = max(0, cursor - trailer_size - 4096)
            for _ in range(64):
                if cursor - 6 <= lower_bound:
                    break
                stream.seek(cursor - 6)
                _, record_id, record_size = struct.unpack("<BBI", stream.read(6))
                if record_size == 0 or record_size > cursor - 6:
                    break
                data_offset = cursor - 6 - record_size
                if record_id == _METADATA_RECORD_ID:
                    stream.seek(data_offset)
                    return _metadata_serial(stream.read(record_size))
                cursor = data_offset
    except (OSError, struct.error, ValueError):
        return None
    return None
