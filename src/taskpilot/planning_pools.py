"""Pure, deterministic pool construction and conditional sampling probabilities."""
from collections import Counter
from copy import deepcopy

from taskpilot.contracts.shapes import ContractError, _shape
from taskpilot.planning_contracts import SAMPLING

DEFAULT_SAMPLING = dict(priority_mass=0.5, priority_min=0.002, priority_max=0.01)


def sampling_policy(value=None):
    value = deepcopy(DEFAULT_SAMPLING if value is None else value)
    _shape(value, SAMPLING, 'sampling')
    if value['priority_min'] > value['priority_max']:
        raise ContractError('Priority probability minimum exceeds maximum')
    return value


def probabilities(n, m, policy):
    policy = sampling_policy(policy)
    if type(n) is not int or type(m) is not int or min(n, m) < 0:
        raise ContractError('Invalid pool counts')
    bound = None
    if not n and not m:
        alpha, p, q, fallback = 0.0, 0.0, 0.0, 'both_empty'
    elif not n:
        alpha, p, q, fallback = 0.0, 0.0, 1 / m, 'priority_empty'
    elif not m:
        alpha, p, q, fallback = 1.0, 1 / n, 0.0, 'exploration_empty_bounds_not_applicable'
    else:
        raw = policy['priority_mass'] / n
        p = min(policy['priority_max'], max(policy['priority_min'], raw))
        alpha = n * p
        if not 0 < alpha < 1:
            raise ContractError('Priority probabilities leave no positive exploration mass')
        q, fallback = (1 - alpha) / m, None
        bound = 'upper' if raw > policy['priority_max'] else 'lower' if raw < policy['priority_min'] else None
    return dict(priority_count=n, exploration_count=m, priority_probability=alpha,
                exploration_probability=1-alpha if n or m else 0.0,
                priority_environment_probability=p, exploration_environment_probability=q,
                bound=bound, fallback=fallback)


def eligible(profile, catalog):
    return sorted(e['environment_id'] for e in catalog['environments']
                  if e['adapter_id'] == profile['adapter_id'] and e['readiness'] != 'blocked')


def check_reviews(taxonomy, retrieval, reviews):
    from taskpilot.planning import check_planning_document
    check_planning_document('batch-environment-reviews', reviews)
    rows = reviews['reviews']
    ids = [r['type_id'] for r in rows]
    if len(ids) != len(set(ids)) or set(ids) != {t['type_id'] for t in taxonomy['types']}:
        raise ContractError('Reviews must cover each frozen type exactly once')
    candidates = {r['type_id']: {c['environment_id'] for c in r['candidates']} for r in retrieval['by_type']}
    for row in rows:
        actual = [a['environment_id'] for a in row['assessments']]
        if len(actual) != len(set(actual)) or set(actual) != candidates[row['type_id']]:
            raise ContractError('Review must classify every candidate exactly once, without extra IDs')


def build_pools(profile, catalog, taxonomy, retrieval, reviews, policy=None):
    check_reviews(taxonomy, retrieval, reviews)
    policy = sampling_policy(policy)
    universe = eligible(profile, catalog)
    directions = []
    for row in sorted(reviews['reviews'], key=lambda r: r['type_id']):
        priority = sorted(a['environment_id'] for a in row['assessments'] if a['decision'] == 'recommended')
        excluded = sorted(a['environment_id'] for a in row['assessments'] if a['decision'] == 'incompatible')
        if not (set(priority) | set(excluded)) <= set(universe):
            raise ContractError('Review selected an ineligible environment')
        exploration = sorted(set(universe) - set(priority) - set(excluded))
        info = probabilities(len(priority), len(exploration), policy)
        if info['fallback'] == 'both_empty':
            raise ContractError('Direction has no available environments: ' + row['type_id'])
        directions.append(dict(type_id=row['type_id'], priority=priority, exploration=exploration, excluded=excluded))
    return dict(schema_version=1, sampling=policy, eligible_environment_ids=universe, directions=directions)


def repository_key(environment):
    # SWE preparation emits a stable factual Repository prefix. For portable
    # adapters, do not pretend a free-text description proves a repository ID.
    description = environment['description']
    if description.startswith('Repository '):
        return description[len('Repository '):].split(';', 1)[0].strip()
    return None


def environment_summary(catalog, taxonomy, reviews, pools):
    envs = {e['environment_id']: e for e in catalog['environments']}
    by_type = {r['type_id']: r for r in reviews['reviews']}
    targets = Counter(a['type_id'] for a in taxonomy['task_assignments'])
    rows = []
    for pool in pools['directions']:
        review = by_type[pool['type_id']]
        repos = Counter(repository_key(envs[e]) for e in pool['priority'])
        repos.pop(None, None)
        rows.append(dict(type_id=pool['type_id'], target_count=targets[pool['type_id']],
            retrieved_count=len(review['assessments']), recommended_count=len(pool['priority']),
            uncertain_count=sum(a['decision'] == 'uncertain' for a in review['assessments']),
            excluded_count=len(pool['excluded']), exploration_count=len(pool['exploration']),
            priority_repository_count=len(repos), priority_repository_counts=dict(sorted(repos.items())),
            priority_repository_unknown_count=sum(repository_key(envs[e]) is None for e in pool['priority']),
            priority_readiness_counts=dict(Counter(envs[e]['readiness'] for e in pool['priority'])),
            capability_summary=review['capability_summary'], limitations=review['limitations'],
            probabilities=probabilities(len(pool['priority']), len(pool['exploration']), pools['sampling'])))
    return dict(schema_version=1, catalog_size=len(envs), eligible_count=len(pools['eligible_environment_ids']),
                repository_count=len({repository_key(e) for e in envs.values()} - {None}), directions=rows)
