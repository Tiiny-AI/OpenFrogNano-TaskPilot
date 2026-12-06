"""CLI-to-round integration with real local files and substituted backends."""
import asyncio
import io
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from taskpilot import runner
from taskpilot.contracts import ContractError
from taskpilot.generation import round as rounds
from round_fixtures import controller_round
from taskpilot.contracts.dataset import check_calibration_summary, load_calibration_context
from taskpilot.generation.environments import encoded
from round_inputs import cli_args
from test_generation import author, offline_task_images
from test_refinement import round_setup

def prepare_directory(root):
    for name in ('logs', 'evaluations', 'rollouts', 'pipeline/candidates'):
        (root/name).mkdir(parents=True, exist_ok=False)


def test_dry_run_derives_actor_capacity_without_side_effects(example,tmp_path,monkeypatch,capsys):
    root=tmp_path/'new-run'
    def forbidden(*args,**kwargs):pytest.fail('offline CLI invoked a backend')
    import socket
    monkeypatch.setattr(socket,'create_connection',forbidden)
    assert runner.main(cli_args(example,root)+['--pipeline.max_inflight_tasks','300','--calibration.n_samples','8','--dry-run'])==0
    config=json.loads(capsys.readouterr().out)
    assert config['runtime']['max_concurrency']==2400
    assert config['runtime']['actor_cpus']==1
    assert config['calibration']['budget']['max_context_tokens']==131072
    assert config['calibration']['budget']['max_turns']==150
    assert config['selection_seed']==123
    assert 'source_ref' not in config and not root.exists()
    assert config['data_pipeline']['mode'] == 'issue_first'
    assert set(config['data_pipeline']['prompts']) == {'issue', 'rewrite', 'tests', 'gold'}
    assert 'prompts' not in config['generation']


def test_teacher_context_capacity_cli_is_frozen_and_inherited_by_reviewer(example,tmp_path):
    from taskpilot.config import quality_reviewer
    args=runner.parser().parse_args(cli_args(example,tmp_path/'teacher-context')+[
        '--teacher.max_context_tokens','200000','--quality.reviewer_model','reviewer'])
    config=runner.build_config(args)[1]
    assert config['generation']['max_context_tokens']==200000
    assert quality_reviewer(config)['max_context_tokens']==200000


def test_reviewer_effort_cli_only_overrides_review_requests(example,tmp_path):
    from taskpilot.config import quality_reviewer
    args=runner.parser().parse_args(cli_args(example,tmp_path/'review-effort')+[
        '--teacher.reasoning_effort','high','--quality.reviewer_reasoning_effort','low',
        '--teacher.max_context_tokens','200000'])
    config=runner.build_config(args)[1]
    teacher=config['generation']; reviewer=quality_reviewer(config)
    assert teacher['reasoning']==dict(effort='high',summary=None)
    assert reviewer['reasoning']==dict(effort='low',summary=None)
    assert reviewer['endpoint']==teacher['endpoint']
    assert reviewer['request_model']==teacher['request_model']
    assert reviewer['max_context_tokens']==teacher['max_context_tokens']==200000
    reviewer['reasoning']['effort']='medium'
    assert teacher['reasoning']['effort']=='high'


def test_reviewer_without_effort_override_keeps_teacher_effort(example,tmp_path):
    from taskpilot.config import quality_reviewer
    args=runner.parser().parse_args(cli_args(example,tmp_path/'inherited-effort')+[
        '--teacher.reasoning_effort','high'])
    config=runner.build_config(args)[1]
    assert config['quality']['reviewer'] is None
    assert quality_reviewer(config)['reasoning']['effort']=='high'


def test_independent_deepseek_reviewer_cli_does_not_change_author(example,tmp_path):
    from taskpilot.config import quality_reviewer
    root=tmp_path/'independent-review'
    base=runner.build_config(runner.parser().parse_args(cli_args(example,root)))[1]
    config=runner.build_config(runner.parser().parse_args(cli_args(example,root)+[
        '--quality.reviewer_model','deepseek-flash',
        '--quality.reviewer_endpoint','https://api.deepseek.com',
        '--quality.reviewer_api_mode','chat_completions',
        '--quality.reviewer_credential_env','DEEPSEEK_API_KEY',
        '--quality.reviewer_thinking','--quality.reviewer_reasoning_effort','high',
        '--quality.reviewer_sampling','null','--quality.reviewer_max_tokens','32768',
        '--quality.reviewer_max_total_tokens','0','--quality.reviewer_max_turns','0',
        '--quality.reviewer_max_context_tokens','0',
        '--quality.reviewer_timeout_seconds','180','--quality.reviewer_max_time_seconds','600',
    ]))[1]
    review=quality_reviewer(config)
    assert config['generation']==base['generation']
    assert review['request_model']==review['model_name']=='deepseek-flash'
    assert review['endpoint']=='https://api.deepseek.com'
    assert review['credential_env']=='DEEPSEEK_API_KEY' and review['thinking'] is True
    assert review['reasoning']==dict(effort='high',summary=None)
    assert review['sampling'] is None and review['max_tokens']==32768
    assert all(review[k] is None for k in ('max_total_tokens','max_turns','max_context_tokens'))
    assert review['timeout_seconds']==180 and review['max_time_seconds']==600
    assert not root.exists()


@pytest.mark.parametrize('extra', [
    ['--quality.reviewer_thinking','--quality.reviewer_reasoning_effort','none'],
    ['--quality.reviewer_thinking','--quality.reviewer_api_mode','responses'],
    ['--quality.reviewer_sampling','{"top_k":"bad"}'],
    ['--quality.reviewer_sampling','not-json'],
    ['--quality.reviewer_credential_env','bad-name'],
])
def test_invalid_independent_reviewer_fails_before_run_creation(example,tmp_path,extra):
    root=tmp_path/'invalid-review'
    with pytest.raises(SystemExit) as error:
        runner.main(cli_args(example,root)+extra+['--dry-run'])
    assert error.value.code==2 and not root.exists()


def test_tp4_cli_is_archived_and_forwarded_without_starting_runtime(example,tmp_path):
    from taskpilot.generation.round import make_runtime
    from taskpilot.contracts.shapes import validate_document
    args=runner.parser().parse_args(cli_args(example,tmp_path/'tp4')+[
        '--vllm.engines_per_node','2','--vllm.tensor_parallel_size','4'])
    config=runner.build_config(args)[1]
    assert config['runtime']['tensor_parallel_size']==4
    runtime=make_runtime(config,tmp_path/'output')
    assert runtime.tensor_parallel_size==4 and runtime.engines_per_node==2
    # Historical configs without the new optional field keep their old meaning.
    config['runtime'].pop('tensor_parallel_size')
    validate_document('run-config',config)
    assert make_runtime(config,tmp_path/'legacy').tensor_parallel_size==1


def test_responses_rejects_teacher_compression_before_creating_run(example,tmp_path):
    root=tmp_path/'responses-context'
    with pytest.raises(SystemExit) as error:
        runner.main(cli_args(example,root)+['--teacher.api_mode','responses',
            '--teacher.max_context_tokens','200000','--dry-run'])
    assert error.value.code==2 and not root.exists()


@pytest.mark.parametrize('extra',[
    ['--calibration.n_samples','3'], ['--ramp.batch_seconds','-1'], ['--ray.actor_cpus','0'],
    ['--rollout.max_concurrency','0'], ['--vllm.gpu_memory_utilization','nan'],
    ['--vllm.tensor_parallel_size','0'], ['--vllm.tensor_parallel_size','2.5'],
    ['--calibration.max_tokens_per_turn','999999'],['--services.solver_url','http://u:p@host:123'],
    ['--ray.router_url','http://10.0.0.2:8003'], ['--teacher.reasoning_summary','auto'],
])
def test_invalid_cli_fails_before_creating_or_dispatching(example,tmp_path,extra):
    root=tmp_path/'bad-run'
    with pytest.raises(SystemExit) as error:
        runner.main(cli_args(example,root)+extra)
    assert error.value.code==2 and not root.exists()


def test_cli_is_offline_under_backend_import_and_weight_guards(example,tmp_path):
    code='''
import sys,importlib.abc,socket
from pathlib import Path
sys.path.insert(0,sys.argv[1])
class Guard(importlib.abc.MetaPathFinder):
 def find_spec(self,fullname,path=None,target=None):
  if fullname.split('.')[0] in {'ray','molt','torch','vllm','openai','docker','httpx'}:raise AssertionError(fullname)
sys.meta_path.insert(0,Guard())
original=Path.open
def guarded(self,*a,**k):
 if self.suffix in {'.bin','.safetensors'}:raise AssertionError('weight read')
 return original(self,*a,**k)
Path.open=guarded
def reject(*a,**k):raise AssertionError('network')
socket.create_connection=reject
from taskpilot.runner import main
raise SystemExit(main(sys.argv[2:]))
'''
    result=subprocess.run([sys.executable,'-I','-c',code,str(Path(__file__).resolve().parents[1]),
        *cli_args(example,tmp_path/'dry-run'),'--dry-run'],capture_output=True,text=True)
    assert result.returncode==0,result.stderr
    assert json.loads(result.stdout)['runtime']['max_concurrency']==2400


@pytest.mark.parametrize('signal_before_start',[False,True])
def test_direct_round_needs_no_prepared_files_and_keeps_portable_evidence(round_setup,tmp_path,signal_before_start):
    from taskpilot.generation.round import run
    x=round_setup;root=tmp_path/'direct-run';prepare_directory(root)
    # Substitute the fixture's output sink without changing any task lifecycle logic.
    x['output'].parent.mkdir(exist_ok=True)
    config=json.loads(x['run_path'].read_text())
    config['selection_seed']=17
    config['execution']['max_inflight_tasks']=1
    config['ramp']=dict(initial=1,tick_seconds=300,batch=1,batch_seconds=0,step=30,slow_step=10)
    stop=asyncio.Event()
    if signal_before_start:stop.set()
    result=asyncio.run(run(config,output=root/'pipeline',transport=x['transport'],validator=x['validator'],stop_event=stop))
    assert result['target_met'] is (not signal_before_start)
    assert not (root/'pipeline/prepared.json').exists()
    assert not (root/'pipeline/generation-config.json').exists()
    assert not (root/'pipeline/run-config.json').exists()
    assert json.loads((root/'config.json').read_text())==config
    assert not any((root/name).exists() for name in ['inputs','prompts','monitor','context'])
    if not signal_before_start:
        assert result['rollouts_dispatched']==16
        selected=result['selected'][0]
        bundle=Path(selected['bundle_root'])
        context=load_calibration_context(bundle)
        assert context.root==root
        assert context.document['run_config_ref']['path']=='config.json'
        assert check_calibration_summary(bundle,f"calibration/{selected['task_id']}/summary.json")['admission']=='admitted'
    with pytest.raises(FileExistsError):
        asyncio.run(run(config,output=root/'pipeline',transport=x['transport'],validator=x['validator']))


def test_make_runtime_uses_capacity_and_root_output(example,tmp_path,monkeypatch):
    from taskpilot.generation.round import make_runtime
    config=runner.build_config(runner.parser().parse_args(cli_args(example,tmp_path/'round')))[1]
    calls=[]
    monkeypatch.setattr('taskpilot.adapters.molt_runtime.MoltRuntime',lambda *a,**k:calls.append((a,k)))
    root=tmp_path/'round';prepare_directory(root)
    (root/'config.json').write_text(json.dumps(config))
    make_runtime(config,root/'pipeline')
    args,kwargs=calls[0]
    assert args[2]==root/'rollouts'
    assert kwargs['max_concurrency']==2400 and kwargs['actor_cpus']==1
    assert kwargs['solver_memory_mib']==4096


def test_runner_writes_once_and_returns_target_status(example,tmp_path,monkeypatch):
    root=tmp_path/'real-cli';prepare_directory(root)
    async def done(config,output,stop_event):
        assert output==root/'pipeline' and not stop_event.is_set()
        assert (root/'config.json').is_file()
        return dict(target_met=True,selected=[{}])
    monkeypatch.setattr('taskpilot.generation.round.run',done)
    assert runner.main(cli_args(example,root))==0
    with pytest.raises(SystemExit) as error:runner.main(cli_args(example,root))
    assert error.value.code==2


@pytest.mark.parametrize('fault',['admission','metrics','runtime_close','teacher_cancel','calibration_cancel'])
def test_new_round_exit_paths_drain_and_preserve_results(round_setup,monkeypatch,fault):
    from taskpilot.generation import round as pipeline
    x=round_setup
    config=json.loads(x['run_path'].read_text())
    config['selection_seed']=17
    config['ramp']=dict(initial=2,tick_seconds=300,batch=2,batch_seconds=0,step=30,slow_step=10)
    config['execution']['max_inflight_tasks']=2 if fault=='admission' else 1
    root=x['output'].parent/'new-exit-run';prepare_directory(root)
    original=pipeline.write
    def write(folder,relative,raw):
        if fault=='admission' and relative=='selection.json' and str(folder).endswith('0002'):
            raise PermissionError('admission failed')
        if fault=='metrics' and relative=='round-metrics.json':
            raise OSError('metrics failed')
        return original(folder,relative,raw)
    monkeypatch.setattr(pipeline,'write',write)
    stop=asyncio.Event()
    async def transport(*args):
        if fault=='teacher_cancel':
            stop.set()
            raise asyncio.CancelledError
        return await x['transport'](*args)
    if fault=='runtime_close':
        def make_runtime(*a):
            runtime=x['Runtime']()
            def close():raise RuntimeError('shutdown failed')
            runtime.close=close
            return runtime
        monkeypatch.setattr(pipeline,'make_runtime',make_runtime)
    if fault=='calibration_cancel':
        original_rollout=x['Runtime'].rollout
        async def rollout(self,request):
            stop.set()
            if request.seed==42:raise asyncio.CancelledError
            return await original_rollout(self,request)
        monkeypatch.setattr(x['Runtime'],'rollout',rollout)
    operation=pipeline.run(config,output=root/'pipeline',transport=transport,validator=x['validator'],stop_event=stop)
    if fault in {'admission','runtime_close'}:
        with pytest.raises((RuntimeError,ValueError)):
            asyncio.run(operation)
    else:
        result=asyncio.run(operation)
        assert result['target_met'] is (fault=='metrics')
    summary=json.loads((root/'pipeline/summary.json').read_text())
    assert summary['window']['final_inflight']==0
    if fault=='runtime_close':assert summary['target_met']
    if fault=='admission':
        assert summary['terminal_persistence_failures']
        assert list((root/'pipeline/candidates').glob('*/result.json'))
    if fault=='calibration_cancel':
        assert summary['results'][0]['state']=='incomplete'
    if fault!='runtime_close':assert x['runtime_instances'][0].closes==1


@pytest.mark.parametrize('capabilities', [{'ok': True}, {'artifact_submission_protocols': [2]}])
def test_missing_capability_fails_before_started_marker_or_runtime(controller_round, capabilities):
    x = controller_round
    x['transport'].capabilities = capabilities
    with pytest.raises(ContractError):
        x['run']({1: 4})
    assert not (x['x']['output']/'started.json').exists()
    assert not x['x']['runtime_instances'] and not x['compositions']


def test_async_capability_checked_before_runtime_and_first_teacher(controller_round):
    x = controller_round;probes = []
    async def capabilities(endpoint):
        assert not x['x']['runtime_instances'] and not x['compositions']
        probes.append(endpoint)
        return dict(ok=True, artifact_submission_protocols=[2], generation_workflows={'issue_first': 1})
    x['transport'].capabilities = capabilities
    assert x['run']({1: 4})['target_met'] and len(probes) == 1


@pytest.mark.parametrize('protocols,accepted', [([2], True), ([1, 2], True), ([True], False), ([1], False), (None, False)])
def test_runtime_preflight_checks_actual_workflow_payload(monkeypatch, protocols, accepted):
    opened = []
    class Opener:
        def open(self, request, timeout):
            opened.append((request.full_url, timeout))
            return io.BytesIO(json.dumps(dict(ok=True, artifact_submission_protocols=protocols,
                generation_workflows={'issue_first': 1})).encode())
    monkeypatch.setattr(rounds.urllib.request, 'build_opener', lambda *args: Opener())
    if accepted:asyncio.run(rounds.ensure_submission_capability('http://fixture.invalid/v1/'))
    else:
        with pytest.raises(ContractError, match='matching Hermes'):
            asyncio.run(rounds.ensure_submission_capability('http://fixture.invalid/v1/'))
    assert opened == [('http://fixture.invalid/v1/taskpilot/capabilities', 10)]
