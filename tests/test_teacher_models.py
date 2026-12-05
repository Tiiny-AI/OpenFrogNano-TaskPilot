"""Provider-neutral config, secret references and complete initial/refine flow."""
import asyncio
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from test_generation import author, make_config
from test_refinement import round_setup, offline_task_images
from test_runtime_protocols import example
from taskpilot.contracts import ContractError, load_task_package, validate_document
from taskpilot.generation.config import load_config
from taskpilot.model_config import base_url, normalize


def gpt(settings):
    return dict(settings, model_name='GPT-6.1 Sol', request_model='gpt-6.1-sol',
        endpoint='http://127.0.0.1:8322/v1', api_mode='responses',
        credential_env=None, sampling=None, reasoning=dict(effort='medium', summary='auto'))


@pytest.mark.parametrize('endpoint,mode,expected', [
    ('http://127.0.0.1:8322/v1', 'responses', 'http://127.0.0.1:8322/v1'),
    ('https://api.openai.com/v1/responses/', 'responses', 'https://api.openai.com/v1'),
    ('https://host/custom/v1/chat/completions', 'chat_completions', 'https://host/custom/v1'),
    ('http://[::1]:8322/v1/responses', 'responses', 'http://[::1]:8322/v1'),
])
def test_base_url(endpoint, mode, expected):
    assert base_url(endpoint, mode) == expected


@pytest.mark.parametrize('endpoint', ['ftp://host/v1', 'https://u:password@host/v1',
    'https://host/v1?api_key=secret', 'https://host/v1#secret', 'http://host:bad/v1',
    'http://host:0/v1', ' http://host/v1', 'http://host/v1\n', 'http://host/v1/chat/completions'])
def test_invalid_or_conflicting_urls(endpoint):
    with pytest.raises(ContractError):base_url(endpoint, 'responses')


def test_generation_config_gpt_and_default_empty_key(author, tmp_path, monkeypatch):
    from taskpilot.adapters.teacher_hermes import payload, render_prompt
    path=make_config(tmp_path,author[2]); config=json.loads(path.read_text())
    config['generation']=gpt(config['generation']); path.write_text(json.dumps(config))
    cfg,env,inventory,prompt=load_config(path)
    body=payload(cfg,env,inventory,render_prompt(prompt,env,inventory,cfg['author_environment']),'test')
    assert body['model_api_key']=='EMPTY' and 'model_api_key_env' not in body
    assert body['api_mode']=='responses' and body['reasoning_effort']=='medium'
    assert body['reasoning_summary']=='auto' and body['model_base_url']=='http://127.0.0.1:8322/v1'
    assert not {'temperature','top_p','top_k'} & body.keys()
    # Resolve only on the execution server. Offline config/payload code must
    # never read a real key, and cannot persist it in request.json or provenance.
    monkeypatch.setenv('PRIVATE_TEACHER_KEY','private-test-secret')
    cfg['generation']['credential_env']='PRIVATE_TEACHER_KEY'
    body=payload(cfg,env,inventory,render_prompt(prompt,env,inventory,cfg['author_environment']),'test')
    assert body['model_api_key_env']=='PRIVATE_TEACHER_KEY' and 'model_api_key' not in body
    assert 'private-test-secret' not in json.dumps(body) + json.dumps(cfg)


@pytest.mark.parametrize('change', [
    dict(api_mode='chat_completions'), dict(reasoning=dict(effort='none')),
    dict(reasoning=dict(effort='minimal')), dict(sampling=dict(temperature=.7)),
    dict(sampling=dict(top_k=0)), dict(credential_env='bad-name'), dict(api_key='secret'),
])
def test_invalid_gpt_options_fail_offline(author,tmp_path,change):
    path=make_config(tmp_path,author[2]); config=json.loads(path.read_text())
    config['generation']=dict(gpt(config['generation']),**change)
    with pytest.raises(ContractError):validate_document('generation-config',config)


def test_old_glm_defaults_remain_usable(author,tmp_path):
    from taskpilot.adapters.teacher_hermes import payload,render_prompt
    path=make_config(tmp_path,author[2]);cfg,env,inventory,prompt=load_config(path)
    body=payload(cfg,env,inventory,render_prompt(prompt,env,inventory,cfg['author_environment']),'test')
    assert body['api_mode']=='chat_completions' and body['top_k']==-1
    assert body['temperature']==.7 and body['top_p']==.95
    assert 'reasoning_summary' not in body


def test_teacher_context_capacity_is_optional_and_forwarded(author,tmp_path):
    from taskpilot.adapters.teacher_hermes import payload,render_prompt
    path=make_config(tmp_path,author[2]);cfg,env,inventory,prompt=load_config(path)
    body=payload(cfg,env,inventory,render_prompt(prompt,env,inventory,cfg['author_environment']),'test')
    assert body.get('max_context_tokens') is None
    cfg['generation']['max_context_tokens']=200000
    body=payload(cfg,env,inventory,render_prompt(prompt,env,inventory,cfg['author_environment']),'test')
    assert body['max_context_tokens']==200000
    for invalid in (0,-1,True,128):
        cfg['generation']['max_context_tokens']=invalid
        with pytest.raises(ContractError):
            payload(cfg,env,inventory,render_prompt(prompt,env,inventory,cfg['author_environment']),'test')


def test_generator_leaves_teacher_history_for_hermes_to_manage():
    from copy import deepcopy
    from types import SimpleNamespace as NS
    from taskpilot.adapters import generator_server
    seen=[]
    api=NS(max_retries=0, chat=NS(completions=NS(
        create=lambda **kw: seen.append(kw) or None)))
    server=NS(_build_config=lambda p:dict(runner='openai_tool_call',reward_mode='none',
              request_timeout=1200,max_tokens=128),
              _openai_client=lambda c:api,_run_patch_export=lambda *a,**kw:None)
    generator_server.install(server)
    config=server._build_config(dict(max_time_seconds=60,max_context_tokens=4096))
    client=server._openai_client(config)
    messages=[dict(role='system',content='system'),dict(role='user',content='u'*1000)]
    for index in range(5):
        messages.extend([
            dict(role='assistant',content='a',tool_calls=[dict(
                id=f'call-{index}',type='function',function=dict(name='terminal',arguments='{}'))]),
            dict(role='tool',content='x'*4000,tool_call_id=f'call-{index}')])
    before=deepcopy(messages)
    client.chat.completions.create(model='model',messages=messages,max_tokens=128)
    assert seen and seen[0]['messages'] is messages
    assert messages == before


def test_toml_overrides_freeze_responses_settings_without_credentials(example):
    from taskpilot.config import load_run_config
    settings=load_run_config(example/'run.toml',ready=True,overrides=[
        'generation.model_name="GPT-6.1 Sol"','generation.request_model="gpt-6.1-sol"',
        'generation.endpoint="http://127.0.0.1:8322/v1"','generation.api_mode="responses"',
        'generation.sampling=null','generation.reasoning.effort="medium"',
        'generation.reasoning.summary="auto"'])
    assert settings.ready
    assert json.loads(settings.encoded())['generation']['reasoning']==dict(effort='medium',summary='auto')


def test_responses_request_bound_and_no_retries(monkeypatch):
    from taskpilot.adapters import generator_server
    calls=[]; clock=[100.0]
    monkeypatch.setattr(generator_server.time,'monotonic',lambda:clock[0])
    api=NS(max_retries=2, chat=NS(completions=NS(create=lambda **kw:calls.append(kw))),
           responses=NS(create=lambda **kw:calls.append(kw)))
    server=NS(_build_config=lambda p:dict(runner='openai_tool_call',reward_mode='none',request_timeout=1200),
              _openai_client=lambda c:api,_run_patch_export=lambda *a,**kw:None)
    generator_server.install(server)
    config=server._build_config(dict(max_time_seconds=60))
    client=server._openai_client(config)
    clock[0]=140
    client.responses.create(model='gpt-6.1-sol',timeout=600)
    client.chat.completions.create(model='legacy',timeout=5)
    assert client.max_retries==0 and [c['timeout'] for c in calls]==[20,5]
    clock[0]=160
    with pytest.raises(TimeoutError):client.responses.create(model='gpt-6.1-sol')
    assert len(calls)==2


def test_gpt_full_round_initial_validation_calibration_refine_admission(round_setup):
    x=round_setup
    for path in (x['gen_path'],x['run_path']):
        config=json.loads(path.read_text());config['generation']=gpt(config['generation'])
        path.write_text(json.dumps(config))
    result=x['execute']()
    assert result['target_met'] and result['initial_calls']==1 and result['refinement_calls']==1
    assert result['rollouts_dispatched']==16
    assert len(x['calls'])==2 and len(x['validations'])==2
    for identity,body in x['calls']:
        assert body['api_mode']=='responses' and body['model_api_key']=='EMPTY'
        assert body['model']=='gpt-6.1-sol' and body['reasoning_summary']=='auto'
        assert not {'temperature','top_p','top_k'} & body.keys()
    selected=result['selected'][0]
    package=load_task_package(Path(selected['bundle_root']),selected['task_path'])
    assert package.task['revision']==2
    assert package.provenance['generator']['request_model']=='gpt-6.1-sol'
    assert package.provenance['generator']['model_name']=='GPT-6.1 Sol'


@pytest.mark.parametrize('field,value', [('credential_env','DIFFERENT_KEY'),
    ('reasoning',dict(effort='high',summary='auto')), ('deployment_version','different')])
def test_round_checks_all_teacher_fields_before_dispatch(round_setup,field,value):
    x=round_setup
    for path in (x['gen_path'],x['run_path']):
        config=json.loads(path.read_text());config['generation']=gpt(config['generation'])
        path.write_text(json.dumps(config))
    config=json.loads(x['run_path'].read_text());config['generation'][field]=value
    x['run_path'].write_text(json.dumps(config))
    with pytest.raises(ContractError,match=field):x['execute']()
    assert not x['calls'] and not x['runtime_instances']
