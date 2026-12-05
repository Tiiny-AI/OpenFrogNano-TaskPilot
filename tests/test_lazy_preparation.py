"""No cumulative initial budget, no candidate list, no preallocated bundles."""
import asyncio
import json
from pathlib import Path

import pytest

from test_generation import author,make_config
from test_refinement import round_setup,offline_task_images
from taskpilot.contracts import ContractError
from taskpilot.generation import pipeline,round
from taskpilot.generation.layout import candidate


def test_task_indices_have_no_10000_ceiling(tmp_path):
    for number in (1,9999,10000,10001,1000000001):
        item=candidate(tmp_path,'run',number)
        assert item['task_id']=='run-task-'+str(number).zfill(4)
    assert not list(tmp_path.iterdir())


def test_prepare_only_constant_directories_and_scope(round_setup):
    x=round_setup
    result=round.prepare(x['gen_path'],x['run_path'],x['output'],selection_seed=17)
    assert result['prepared_version']==2
    assert not {'candidates','grader_resource_roots'} & result.keys()
    scope=result['grader_resource_scopes'][0]
    assert scope['run_id']=='fixture-generation' and scope['max_revisions']==4
    assert not list((x['output']/'candidates').iterdir())
    options=json.loads((x['output']/'round-options.json').read_text())
    assert 'max_initial_tasks' not in options


def test_generation_prepare_is_lazy_and_rejects_removed_budget(author,tmp_path):
    path=make_config(tmp_path,author[2]);output=tmp_path/'prepared'
    result=pipeline.prepare(path,output)
    assert result['grader_resource_scopes'][0]['layout']=='taskpilot_generation'
    assert not list((output/'candidates').iterdir())
    config=json.loads(path.read_text());config['limits']={'max_initial_tasks':10000}
    path.write_text(json.dumps(config))
    with pytest.raises(ContractError):pipeline.prepare(path,tmp_path/'legacy')


def test_full_round_replenishes_failed_initials_without_a_candidate_list(round_setup):
    x=round_setup
    for path in (x['gen_path'],x['run_path']):
        config=json.loads(path.read_text());config['execution']['max_inflight_tasks']=1
        path.write_text(json.dumps(config))
    round.prepare(x['gen_path'],x['run_path'],x['output'],selection_seed=17)
    calls=[]
    async def transport(config,body,identity):
        calls.append(identity)
        if identity.endswith(('0001','0002','0003')):raise ConnectionError('discard once')
        return await x['transport'](config,body,identity)
    async def exercise():
        return await asyncio.wait_for(round.run(x['gen_path'],x['run_path'],x['output'],
            transport=transport,validator=x['validator']),10)
    result=asyncio.run(exercise())
    assert result['target_met'] and result['initial_tasks']==4
    assert result['refinement_calls']==1 and result['rollouts_dispatched']==16
    assert result['automatic_retries']==0 and len(calls)==5
    task=result['selected'][0]['task_id']
    assert (x['output']/'candidates'/task/'revisions/r2/bundle').is_dir()
    assert not (x['output']/'candidates'/task/'revisions/r3').exists()
