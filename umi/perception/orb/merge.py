"""Merge frame-wise ORB-SLAM3 localizations across atlas maps by keyframe priority.

Per frame, keep using the current source while it has a valid pose (ok=1, state=2); otherwise switch to the valid source with the
highest priority (e.g. keyframe count of its map). Writes frames.csv columns + 'map' (= source label); invalid frames ok=0.
Chains must be split wherever 'map' changes (different coordinate frames). The fusion does that."""

import csv

_POSE_COLUMNS = ('tx', 'ty', 'tz', 'qx', 'qy', 'qz', 'qw')


def merge(sources, output):
    """保持仍有效的地图定位，丢失时按关键帧数选择可用地图。"""
    frame_table = []
    include_information = False
    for label, priority, path in sources:
        with open(path, newline='') as source:
            reader = csv.DictReader(source)
            include_information |= 'camera_information' in (reader.fieldnames or ())
            rows = {int(row['frame_idx']): row for row in reader}
        frame_table.append((label, float(priority), rows))
    frame_table.sort(key=lambda source: -source[1])
    frame_count = max(max(rows) for _, _, rows in frame_table) + 1
    columns = ['frame_idx', 't', 'state', 'ok', *_POSE_COLUMNS, 'map']
    if include_information:
        columns.append('camera_information')

    current = None
    counts = {label: 0 for label, _, _ in frame_table}
    switches = 0
    with open(output, 'w', newline='') as result:
        writer = csv.writer(result)
        writer.writerow(columns)
        for index in range(frame_count):
            available = {label: rows[index] for label, _, rows in frame_table
                         if index in rows and rows[index]['ok'] == '1' and rows[index]['state'] == '2'}
            if current not in available:
                replacement = next((label for label, _, _ in frame_table if label in available), None)
                if replacement is not None and current is not None:
                    switches += 1
                if replacement is not None:
                    current = replacement
            information = ''
            if current in available:
                row = available[current]
                counts[current] += 1
                merged = [index, row['t'], 2, 1, *(row[column] for column in _POSE_COLUMNS), current]
                information = row.get('camera_information', '')
            else:
                row = next((rows[index] for _, _, rows in frame_table if index in rows), None)
                if row is None:
                    raise ValueError(f'frame {index} is missing from every localization source; refusing to invent its timestamp')
                merged = [index, row['t'], 1, 0, 0, 0, 0, 0, 0, 0, 1, '']
            if include_information:
                merged.append(information)
            writer.writerow(merged)
    return dict(frames=frame_count, counts=counts, switches=switches)
