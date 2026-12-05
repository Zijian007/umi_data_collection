"""Patch a modified copy of config/collection_defaults.yaml in for one test."""

from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from umi.config import collection_schema
from umi.infra.files import read_yaml, write_yaml


def defaults_document() -> dict:
    return deepcopy(read_yaml(collection_schema.DEFAULT_COLLECTION_PATH))


def patched_defaults(directory: Path, document: dict):
    path = Path(directory) / 'collection_defaults.yaml'
    write_yaml(path, document)
    return patch.object(
        collection_schema,
        'current_defaults',
        return_value=collection_schema.load_defaults(path),
    )
