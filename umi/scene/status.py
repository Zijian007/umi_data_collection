"""Read batch maps and task status without running any reconstruction stages."""

from pathlib import Path

from umi.scene.collection.batch import episode_paths, read_batch
from umi.scene.collection.task import read_episode
from umi.scene.errors import ITEM_FAILURES
from umi.scene.maps import epochs, versions
from umi.store import layout, runs
from umi.store.exclusions import take_exclusion


def inspect(paths: list[Path]) -> dict:
    maps = []
    for batch in layout.configured_batches(paths):
        try:
            maps.append(dict(batch=str(batch), **batch_maps(batch)))
        except ITEM_FAILURES as error:
            maps.append(dict(batch=str(batch), map_status='invalid', reason=str(error)))
    tasks = []
    for path in episode_paths(paths):
        try:
            info = runs.task_status(read_episode(path, verify=False))
            excl = take_exclusion(layout.owner(path))
            info['excluded'] = excl is not None
            if excl is not None:
                info['excluded_reason'] = excl.get('reason', '')
            tasks.append(info)
        except ITEM_FAILURES as error:
            tasks.append(dict(path=str(path), status='invalid', reason=str(error)))
    return dict(batches=maps, tasks=tasks)


def batch_maps(batch: Path) -> dict:
    """批次当前绑定的默认地图和各 epoch 地图的构建状态。"""
    if not layout.metadata(batch, 'manifest.yaml').is_file():
        return dict(directory=None, version=None, maps=[], map_status='批次尚未登记；运行 ./umi-scene.sh run 后生成')
    session = read_batch(layout.manifest(batch, 'manifest.yaml'))
    scene = session.scene
    try:
        directory, published = versions.load_published(scene)
    except ValueError:
        if session.map_version is not None:
            raise
        result = dict(
            directory=None, name=scene.name, version=None, frame_id=None, maps=[], map_status='默认地图尚未绑定'
        )
    else:
        result = dict(
            directory=str(directory),
            name=published['name'],
            version=published['version'],
            frame_id=published['frame_id'],
            maps=published['maps'],
        )
    epoch_plan_path = layout.metadata(batch, 'map_epochs.yaml')
    if epoch_plan_path.is_file():
        result['map_epochs'] = _inspect_epochs(scene, epoch_plan_path)
    return result


def _inspect_epochs(scene, epoch_plan_path: Path) -> dict:
    plan = epochs.read_plan(epoch_plan_path)
    epoch_maps = []
    for epoch in plan.epochs:
        if epoch.map_version is None:
            epoch_maps.append(
                dict(
                    epoch=epoch.epoch, map_version=None, sequence=epoch.sequence, available=False, error='地图尚未构建'
                )
            )
            continue
        try:
            epoch_directory, epoch_manifest = versions.load_published(
                scene, version=epoch.map_version, allow_import=True
            )
            epoch_maps.append(
                dict(
                    epoch=epoch.epoch,
                    map_version=epoch.map_version,
                    sequence=epoch.sequence,
                    available=True,
                    directory=str(epoch_directory),
                    frame_id=epoch_manifest['frame_id'],
                )
            )
        except (OSError, ValueError, KeyError) as error:
            epoch_maps.append(
                dict(
                    epoch=epoch.epoch,
                    map_version=epoch.map_version,
                    sequence=epoch.sequence,
                    available=False,
                    error=str(error),
                )
            )
    return dict(
        path=str(epoch_plan_path),
        maps=[item.__dict__ for item in plan.epochs],
        tasks=[item.__dict__ for item in plan.tasks.values()],
        map_status=epoch_maps,
        assignments=epochs.select_many(plan.tasks.values(), plan.epochs),
    )
