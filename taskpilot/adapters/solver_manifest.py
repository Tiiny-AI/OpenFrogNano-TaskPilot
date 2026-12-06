"""Small, non-secret deployment binding for independently owned solver engines."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import hashlib
from pathlib import Path
import stat
from urllib.parse import urlsplit

from taskpilot.contracts.bundle import parse_json
from taskpilot.contracts.shapes import (ABSOLUTE, COUNT, REV, SHA, TEXT, ContractError,
                                       _shape, array, obj)

NAMESPACE = 'taskpilot-solvers'
METADATA = obj(tensor_parallel_size=REV, engine_urls=array(TEXT, nonempty=True, unique=True),
               engines_per_node=obj(),
               resource_name=TEXT, total_gpus=REV, backend={'type': 'string', 'enum': ['uni', 'mp']},
               router_url=TEXT, router_policy={'type': 'string', 'const': 'consistent_hash'})
MANIFEST = obj(schema_version={'type': 'integer', 'const': 1},
    deployment_id={'type': 'string', 'pattern': r'^[0-9a-f]{32}$'},
    coordinator=obj(name=TEXT, namespace={'type': 'string', 'const': NAMESPACE}),
    checkpoint=ABSOLUTE, model_id={'type': 'string', 'const': 'policy'},
    ray_address=TEXT, control_node=TEXT, max_context_tokens=REV, engine_seed=COUNT,
    engine_options=obj(gpu_memory_utilization={'type': 'number', 'exclusiveMinimum': 0, 'maximum': 1},
                       max_num_batched_tokens=REV),
    node_ids=obj(), metadata=METADATA)


def endpoint(value):
    """Require a credential-free base HTTP URL, without redirects or API suffixes."""
    parsed = urlsplit(value)
    if (parsed.scheme != 'http' or not parsed.hostname or parsed.port is None
            or parsed.username is not None or parsed.password is not None
            or parsed.path or parsed.query or parsed.fragment
            or any(char.isspace() or ord(char) < 32 for char in value)):
        raise ContractError('Solver manifest needs base HTTP URLs with explicit ports')
    return parsed


def validate_manifest(value):
    shape = deepcopy(MANIFEST)
    if isinstance(value, dict):
        for container, properties, key, item in (
                (value, shape['properties'], 'node_ids', TEXT),
                (value.get('metadata'), shape['properties']['metadata']['properties'], 'engines_per_node', REV)):
            if isinstance(container, dict) and isinstance(container.get(key), dict):
                if any(not isinstance(name, str) for name in container[key]):
                    raise ContractError('Solver manifest node names must be strings')
                properties[key] = obj(**{name: item for name in container[key]})
    _shape(value, shape, 'solver-manifest')
    metadata = value['metadata']
    distribution = metadata['engines_per_node']
    if not distribution or any(type(n) is not int or n <= 0 for n in distribution.values()):
        raise ContractError('Invalid solver engine distribution')
    from collections import Counter
    urls = metadata['engine_urls']
    if Counter(endpoint(url).hostname for url in urls) != distribution:
        raise ContractError('Solver manifest engine URLs differ from its topology')
    tp = metadata['tensor_parallel_size']
    if (metadata['total_gpus'] != len(urls) * tp
            or metadata['backend'] != ('uni' if tp == 1 else 'mp')
            or endpoint(metadata['router_url']).hostname != value['control_node']
            or set(value['node_ids']) != set(distribution) | {value['control_node']}
            or value['coordinator']['name'] != 'taskpilot-solver-' + value['deployment_id']):
        raise ContractError('Inconsistent solver deployment identity or topology')
    return value


def read_manifest(ref):
    _shape(ref, obj(path=ABSOLUTE, sha256=SHA), 'external_solver')
    path = Path(ref['path'])
    if not stat.S_ISREG(path.stat().st_mode) or path.stat().st_size > 65536:
        raise ContractError('Solver manifest must be a regular JSON file of at most 64 KiB')
    raw = path.read_bytes()
    if len(raw) > 65536 or hashlib.sha256(raw).hexdigest() != ref['sha256']:
        raise ContractError('External solver manifest digest mismatch')
    return validate_manifest(parse_json(raw.decode('utf-8'))), raw


def check_compatibility(manifest, runtime, nodes):
    """Reject stale deployments and mismatched settings before creating a CPU worker."""
    metadata = manifest['metadata']
    expected = dict(ray_address=runtime.ray_address, control_node=runtime.control_node,
                    checkpoint=str(Path(runtime.checkpoint).resolve()),
                    engine_seed=runtime.engine_seed, engine_options=runtime.engine_options)
    if any(manifest[key] != value for key, value in expected.items()):
        raise ContractError('External solver checkpoint, cluster or engine settings differ from the run')
    if (manifest['max_context_tokens'] < runtime.max_context_tokens
            or metadata['tensor_parallel_size'] != runtime.tensor_parallel_size
            or metadata['engines_per_node'] != {ip: runtime.engines_per_node for ip in runtime.solver_nodes}
            or metadata['resource_name'] != runtime.rollout_resource_name
            or not runtime.solver_endpoint
            or runtime.solver_endpoint.rstrip('/').removesuffix('/v1') != metadata['router_url']):
        raise ContractError('External solver capacity, endpoint or TP topology differs from the run')
    if any(ip not in nodes or nodes[ip]['NodeID'] != identifier
           for ip, identifier in manifest['node_ids'].items()):
        raise ContractError('External solver Ray node identity is stale')


def probe_models(manifest):
    """Read-only HTTP checks: no completions, retries, environment proxies or redirects."""
    import httpx
    with httpx.Client(timeout=10, trust_env=False, follow_redirects=False) as client:
        health = client.get(manifest['metadata']['router_url'] + '/health')
        if health.status_code != 200:
            raise RuntimeError('Resident solver router is not healthy')

        def one(url):
            response = client.get(url + '/v1/models')
            if response.status_code != 200:
                raise RuntimeError('Resident solver engine is not healthy')
            models = response.json().get('data')
            if not isinstance(models, list) or len(models) != 1:
                raise ContractError('Expected exactly one resident solver model')
            model = models[0]
            if (model.get('id') != manifest['model_id'] or model.get('root') != manifest['checkpoint']
                    or model.get('max_model_len') != manifest['max_context_tokens']):
                raise ContractError('Live solver model identity or context differs from its manifest')
            return dict(url=url, id=model['id'], root=model['root'], max_model_len=model['max_model_len'])

        urls = manifest['metadata']['engine_urls']
        with ThreadPoolExecutor(max_workers=min(8, len(urls))) as pool:
            return list(pool.map(one, urls))
