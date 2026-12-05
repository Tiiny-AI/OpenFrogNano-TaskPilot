"""Deterministic lexical candidate retrieval; no model, adapter or source execution."""
from collections import Counter
import math
import re
import unicodedata

from taskpilot.contracts.shapes import ContractError

METHOD = 'lexical_bm25_v1'
DEFAULT_LIMIT = 300
STOP = frozenset('a an and are as at be been being by can do for from has have in into is it its no not of on only or that the their these this to using via was were will with without'.split())
METADATA_WORDS = frozenset('repository environment supporting public existing test tests file files py pytest unittest framework runner capabilities cues shown total certified semantic capability unverified'.split())
LIMITATIONS = [
    'Lexical matches are candidate hypotheses, not semantic capability or execution certification.',
    'No positive lexical match is a retrieval gap, not proof that the full pool lacks the capability; no random fallback is used.',
    'Ranking uses only description and capability text, not opaque IDs, source paths, gold answers, scores or validation outcomes.',
    'Repeated descriptions are diversified first; remaining positive matches may fill unused slots. Unknown readiness is not promoted to passed.',
]


def terms(text):
    text = re.sub(r'([A-Z]+)([A-Z][a-z])', r'\1 \2', text)
    text = re.sub(r'([a-z0-9])([A-Z])', r'\1 \2', text)
    words = re.findall(r'[^\W_]+', unicodedata.normalize('NFKC', text).casefold())
    return [word for word in words if len(word) > 1 and not word.isdecimal()
            and word not in STOP and word not in METADATA_WORDS]


def retrieve_candidates(taxonomy, profile, catalog, *, per_type=DEFAULT_LIMIT):
    if type(per_type) is not int or not 1 <= per_type <= 300:
        raise ContractError('Candidates per type must be an integer from 1 to 300')
    eligible = sorted((row for row in catalog['environments']
                      if row['adapter_id'] == profile['adapter_id'] and row['readiness'] != 'blocked'),
                     key=lambda row: row['environment_id'])
    documents, frequency = [], Counter()
    for row in eligible:
        tokens = terms(row['description'] + '\n' + '\n'.join(row['capabilities']))
        counts = Counter(tokens)
        frequency.update(counts.keys())
        documents.append((row, counts, len(tokens)))
    size = len(documents)
    average = sum(length for _, _, length in documents) / size if size else 0
    matches, gaps = [], []
    for item in taxonomy['types']:
        query = Counter(terms('\n'.join([item['name'], item['definition'], *item['includes']])))
        ranked = []
        for row, counts, length in documents:
            common = sorted(query.keys() & counts.keys())
            score = 0.0
            for word in common:
                tf = counts[word]
                idf = math.log1p((size - frequency[word] + 0.5) / (frequency[word] + 0.5))
                score += min(query[word], 3) * idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * length / average))
            if score > 0:
                ranked.append((row, score, common))
        ranked.sort(key=lambda value: (-value[1], value[0]['readiness'] != 'passed', value[0]['environment_id']))
        chosen, seen, groups = [], set(), Counter()
        for diversify in (True, False):
            for row, score, common in ranked:
                identity = row['environment_id']
                group = ' '.join(row['description'].casefold().split())
                if identity in seen or (diversify and groups[group] >= 2):
                    continue
                chosen.append(dict(environment_id=identity, score=round(score, 8),
                                   matched_terms=common[:32], readiness=row['readiness']))
                seen.add(identity)
                groups[group] += 1
                if len(chosen) == per_type:
                    break
            if len(chosen) == per_type:
                break
        matches.append(dict(type_id=item['type_id'], query_terms=sorted(query),
                            positive_matches=len(ranked), candidates=chosen))
        if not chosen:
            gaps.append(dict(type_id=item['type_id'], reason='No positive lexical match in the compatible, non-blocked catalog'))
    return dict(schema_version=1, method=METHOD, per_type=per_type,
                catalog_size=len(catalog['environments']), eligible_environments=size,
                by_type=matches, coverage_gaps=gaps, limitations=list(LIMITATIONS))


def check_candidate_selection(batch_plan, retrieval):
    allowed = {row['type_id']: {c['environment_id'] for c in row['candidates']}
               for row in retrieval['by_type']}
    if retrieval['coverage_gaps']:
        raise ContractError('Candidate retrieval has coverage gaps; no random fallback')
    for direction in batch_plan['directions']:
        if not set(direction['environment_ids']) <= allowed.get(direction['type_id'], set()):
            raise ContractError('Direction selects an environment outside its retrieved candidate set')


def allocation_view(taxonomy, profile, catalog, context_text, target_selected, retrieval):
    """Model sees small candidate sets; full catalog/provenance remain host-bound."""
    selected = {c['environment_id'] for row in retrieval['by_type'] for c in row['candidates']}
    counts = Counter(row['type_id'] for row in taxonomy['task_assignments'])
    return dict(profile=profile,
        taxonomy_summary=dict(schema_version=1,
            types=[{key: value for key, value in row.items() if key != 'evidence_task_ids'}
                   for row in taxonomy['types']], limitations=taxonomy['limitations']),
        target_count_by_type=dict(sorted(counts.items())),
        catalog=dict(schema_version=1, environments=[
            {key: value for key, value in row.items() if key != 'source_ref'}
            for row in sorted(catalog['environments'], key=lambda row: row['environment_id'])
            if row['environment_id'] in selected]),
        candidate_sets_by_type={row['type_id']: [c['environment_id'] for c in row['candidates']]
                                for row in retrieval['by_type']},
        retrieval_method=retrieval['method'], retrieval_limitations=retrieval['limitations'],
        full_catalog_size=len(catalog['environments']),
        context_text=context_text, target_selected=target_selected)
