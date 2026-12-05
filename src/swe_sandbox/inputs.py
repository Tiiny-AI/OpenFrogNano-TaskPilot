"""Bind qualified recipes to authoritative inputs without interpreting shell text."""

import hashlib
import json
from pathlib import Path

from .spec import PreparationError, encode, resolve_spec


def compile_inputs(recipes, *, concurrency, evaluation=None, training=None,
                   eval_target=None, train_target=None):
    sources = []
    def read(path):
        path = Path(path).resolve(strict=True)
        raw = path.read_bytes()
        sources.append(dict(path=str(path), sha256=hashlib.sha256(raw).hexdigest()))
        return raw
    registry = json.loads(read(recipes))
    qualified = {}
    for row in registry:
        if set(row) != {'source_initialization', 'spec'} or not isinstance(row['source_initialization'], str):
            raise PreparationError('Recipe registry requires exact source_initialization and spec')
        spec = resolve_spec(row['spec'])['spec']
        key = (spec['source_image_ref'].rsplit('@', 1)[1], spec['base_commit'], spec['cwd'], row['source_initialization'])
        if key in qualified:
            raise PreparationError('Duplicate qualified environment recipe')
        qualified[key] = spec
    def match(image, base, cwd, initialization, target):
        key = (image.rsplit('@', 1)[-1], base, cwd, initialization)
        if key not in qualified or not target:
            raise PreparationError('Missing qualified recipe/target for ' + image + ' at ' + base)
        return dict(target=target, spec=qualified[key])
    def rows(path, target):
        if path is None:
            return []
        result = []
        for line in read(path).splitlines():
            row = json.loads(line)
            task = row['task']
            init = task['docker_init_command']
            if 'source' not in task:
                from swe_grader.datasets import unwrap_initialization
                init = unwrap_initialization(init)
            result.append(match(task['docker_image'], task['base_commit'], task['cwd'], init, target))
        return result
    config = dict(concurrency=concurrency, eval=rows(evaluation, eval_target), train=rows(training, train_target))
    return config, dict(schema_version=1, inputs=sources)


def write_inputs(path, config, evidence):
    path = Path(path)
    # A generated artifact, not a second manually maintained experiment config.
    with path.open('xb') as stream:
        stream.write(encode(config))
    with path.with_suffix('.sources.json').open('xb') as stream:
        stream.write(encode(evidence))
