"""工作台测试共用夹具：在临时数据根目录下构造 raw/、tasks/、datasets/ 的最小真实布局。"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from ruamel.yaml import YAML


def write_yaml(path: Path, document: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as stream:
        YAML().dump(document, stream)


def make_batch(data_root: Path, task: str, batch: str, takes: dict[str, dict], *, arms=('right',),
               instruction: str = 'Pick up the cup.', solved: bool = True) -> Path:
    """takes: {name: {status, published, quality?, raw_name?}}；solved=False 时不写 summary.json。"""
    batch_dir = data_root / 'tasks' / task / batch
    capture_tasks = {}
    for index, (name, spec) in enumerate(takes.items(), start=1):
        raw_name = spec.get('raw_name', f'VID_20261201_10{index:04d}_00_{index:03d}.insv')
        capture_tasks[name] = {'sequence': index, 'recordings': {arms[0]: {
            'path': f'{name}/{arms[0]}/{raw_name}', 'sha256': hashlib.sha256(raw_name.encode()).hexdigest(),
            'serial': 'SERIAL', 'captured_at': '2026-12-01T10:00:00'}}}
        take_dir = batch_dir / name
        take_dir.mkdir(parents=True, exist_ok=True)
        (take_dir / 'run.log').write_text(f'log of {name}\n', encoding='utf-8')
        if spec.get('published'):
            results = take_dir / 'results'
            results.mkdir(parents=True, exist_ok=True)
            (results / 'take.json').write_text(json.dumps({'name': name}), encoding='utf-8')
    write_yaml(batch_dir / 'collection.yaml', {'schema_version': 3, 'capture': {
        'kit': 'single_right_test', 'arms': list(arms), 'instruction': instruction, 'mapping': {}, 'takes': capture_tasks}})
    if solved:
        summary = {
            'kind': 'umi_batch_summary', 'schema_version': 2, 'task': task,
            'batch': batch, 'kit': 'single_right_test', 'last_run': {'generated_at': '2026-12-01T12:00:00+08:00'},
            'suspicious_takes': [{'name': name, 'reasons': spec['suspicious']} for name, spec in takes.items()
                                 if spec.get('suspicious')],
            'takes': [{'name': name, 'status': spec['status'], 'reason': spec.get('reason', ''),
                       'backend': 'poster_vio', 'duration_s': 8.0,
                       'quality': {'arms': {arms[0]: spec.get('quality', {'longest_position_support_gap_s': 0.1,
                                                                         'poster_rms_px': 1.4,
                                                                         'tag_distance_passed': True})}}}
                      for name, spec in takes.items()],
        }
        (batch_dir / '.pipeline').mkdir(parents=True, exist_ok=True)
        (batch_dir / '.pipeline' / 'summary.json').write_text(json.dumps(summary), encoding='utf-8')
    return batch_dir
