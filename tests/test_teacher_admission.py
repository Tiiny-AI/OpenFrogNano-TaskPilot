"""Teacher admission shares capacity across phases without shrinking W."""
import asyncio
import json
import time

import pytest

from taskpilot import runner
from taskpilot.config import teacher_episode_limit
from taskpilot.contracts import ContractError, validate_document
from taskpilot.generation.admission import TeacherAdmission
from taskpilot.generation.config import generation_from_run
from taskpilot.generation.environments import encoded
from test_generation import author, offline_task_images
from test_refinement import round_setup
from round_inputs import cli_args
from test_runner import prepare_directory


@pytest.mark.parametrize('window,limit', [(1,1),(2,1),(3,1),(5,2),(300,150)])
def test_cli_derives_g_from_final_w(example, tmp_path, window, limit):
    _, config = runner.build_config(runner.parser().parse_args(
        cli_args(example, tmp_path/'new-run') + ['--pipeline.max_inflight_tasks', str(window)]))
    assert config['execution']['max_teacher_episodes'] == limit
    assert generation_from_run(config)['execution']['max_teacher_episodes'] == limit
    assert config['runtime']['max_concurrency'] == window*8


@pytest.mark.parametrize('limit', [1, 150, 300])
def test_cli_accepts_explicit_g(example, tmp_path, limit):
    _, config = runner.build_config(runner.parser().parse_args(
        cli_args(example, tmp_path/'new-run') + ['--pipeline.max_teacher_episodes', str(limit)]))
    assert config['execution']['max_teacher_episodes'] == limit


@pytest.mark.parametrize('limit', [0,-1,True,1.5,'2',None,301])
def test_contract_rejects_invalid_g(example, limit):
    config = json.loads((example/'dataset/calibration/effective-config.json').read_text())
    config['execution'].update(max_inflight_tasks=300, max_teacher_episodes=limit)
    with pytest.raises(ContractError):
        validate_document('run-config', config)
    with pytest.raises(ContractError):
        validate_document('generation-config', generation_from_run(config))


def test_omitted_g_resolves_without_changing_frozen_config():
    execution = dict(max_inflight_tasks=300)
    before = encoded(execution)
    assert teacher_episode_limit(execution) == 150
    assert encoded(execution) == before


def test_followups_pass_initial_and_cancel_without_consuming_episode_time(monkeypatch):
    from taskpilot.generation import admission
    clock = [0.0]
    monkeypatch.setattr(admission.time, 'monotonic', lambda: clock[0])
    async def check():
        events, calls = [], []
        gate = TeacherAdmission(1, events, started=0)
        entered, release = asyncio.Event(), asyncio.Event()
        async def first():
            calls.append('initial-1')
            entered.set()
            await release.wait()
        async def later(name):
            calls.append(name)
            await asyncio.sleep(0)
            return name
        active = asyncio.create_task(gate.run('initial','task-1',1,first))
        await entered.wait()
        cancelled = asyncio.create_task(gate.run('initial','cancelled',1,lambda: later('cancelled')))
        initial = asyncio.create_task(gate.run('initial','task-2',1,lambda: later('initial-2')))
        refined = asyncio.create_task(gate.run('refinement','task-1',2,lambda: later('refinement')))
        await asyncio.sleep(0)
        assert gate.active == 1 and gate.waiting == 3 and calls == ['initial-1']
        cancelled.cancel()
        with pytest.raises(asyncio.CancelledError):
            await cancelled
        clock[0] = 7200  # Waiting longer than a remote episode's budget does not dispatch it.
        assert calls == ['initial-1']
        release.set()
        await asyncio.gather(active, refined, initial)
        assert calls == ['initial-1','refinement','initial-2']
        assert gate.summary()['peak_active'] == 1
        assert gate.summary()['cancelled_waiters'] == 1
        assert gate.active == gate.waiting == 0
        starts = [e for e in events if e['event'] == 'started']
        assert starts[1]['queue_wait_seconds'] == 7200
        assert starts[2]['queue_wait_seconds'] == 7200
    asyncio.run(check())


@pytest.mark.parametrize('limit', [1, 3])
def test_all_followup_phases_pass_initial_fifo_without_preempting_active(limit):
    async def check():
        gate = TeacherAdmission(limit, [], started=time.monotonic())
        entered, release = asyncio.Event(), asyncio.Event()
        calls = []
        async def occupying(name):
            calls.append(name)
            if len(calls) == limit:
                entered.set()
            await release.wait()
        async def later(name):
            calls.append(name)
            await asyncio.sleep(0)
            return name
        tasks = [asyncio.create_task(gate.run('initial', f'active-{i}', 1,
                 lambda i=i: occupying(f'active-{i}'))) for i in range(limit)]
        await entered.wait()
        # Each late follow-up must pass both older initial waiters. Follow-ups
        # keep their common arrival order instead of having per-phase ranks.
        queued = [('initial', 'initial-1'), ('refinement', 'refinement'),
                  ('initial', 'initial-2'), ('pre_review', 'pre_review'),
                  ('post_review', 'post_review'), ('refinement_check', 'refinement_check'),
                  ('quality_repair', 'quality_repair')]
        for phase, name in queued:
            tasks.append(asyncio.create_task(gate.run(phase, name, 1,
                         lambda name=name: later(name))))
            await asyncio.sleep(0)
        assert calls == [f'active-{i}' for i in range(limit)]
        assert gate.active == limit and gate.waiting == len(queued)
        release.set()
        await asyncio.gather(*tasks)
        assert calls[limit:] == [name for phase, name in queued if phase != 'initial'] + ['initial-1', 'initial-2']
        assert gate.peak_active == limit and gate.active == gate.waiting == 0
        assert gate.summary()['queue_policy'] == 'followup_first_fifo_9_to_1'
        assert gate.summary()['max_followup_burst'] == 9
    asyncio.run(check())


@pytest.mark.parametrize('after_grant', [False, True])
def test_cancelled_followup_returns_reserved_capacity_and_preserves_priority(after_grant):
    async def check():
        gate = TeacherAdmission(1, [], started=time.monotonic())
        entered, release = asyncio.Event(), asyncio.Event()
        calls = []
        victim = None
        async def first():
            calls.append('active-initial')
            entered.set()
            await release.wait()
            if after_grant:
                # This callback runs before the granted waiter's wakeup, but
                # after first() returns and its finally reserves the slot.
                asyncio.get_running_loop().call_soon(victim.cancel)
        async def later(name):
            calls.append(name)
            await asyncio.sleep(0)
        active = asyncio.create_task(gate.run('initial', 'active', 1, first))
        await entered.wait()
        victim = asyncio.create_task(gate.run('pre_review', 'cancelled', 1,
                                     lambda: later('cancelled')))
        initial = asyncio.create_task(gate.run('initial', 'initial', 1,
                                      lambda: later('initial')))
        followup = asyncio.create_task(gate.run('post_review', 'followup', 1,
                                       lambda: later('followup')))
        await asyncio.sleep(0)
        if not after_grant:
            victim.cancel()
            with pytest.raises(asyncio.CancelledError):
                await victim
        release.set()
        await asyncio.gather(active, followup, initial)
        if after_grant:
            with pytest.raises(asyncio.CancelledError):
                await victim
        assert calls == ['active-initial', 'followup', 'initial']
        assert gate.active == gate.waiting == 0
        assert gate.summary()['cancelled_waiters'] == 1
        assert gate.dispatched == gate.finished == 3
        # No slot was leaked; the next RPC can still enter normally.
        await asyncio.wait_for(gate.run('initial', 'probe', 1, lambda: later('probe')), 1)
        assert calls[-1] == 'probe' and gate.peak_active == 1
    asyncio.run(check())


@pytest.mark.parametrize('limit', [1, 3, 12])
def test_nine_followup_grants_then_one_initial_across_repeated_bursts(limit):
    async def check():
        events, calls = [], []
        gate = TeacherAdmission(limit, events, started=time.monotonic())
        release = asyncio.Event()
        async def occupying():
            await release.wait()
        async def later(name):
            calls.append(name)
            await asyncio.sleep(0)
        tasks = [asyncio.create_task(gate.run('initial', f'active-{i}', 1, occupying))
                 for i in range(limit)]
        await asyncio.sleep(0)
        assert gate.active == limit
        # Older initials still yield to nine later follow-ups, but must get
        # service even with a sustained backlog in the follow-up queue.
        for i in range(3):
            tasks.append(asyncio.create_task(gate.run('initial', f'i-{i}', 1,
                         lambda i=i: later(f'i-{i}'))))
        phases = ['pre_review', 'post_review', 'refinement', 'refinement_check', 'quality_repair']
        for i in range(30):
            tasks.append(asyncio.create_task(gate.run(phases[i % 5], f'f-{i}', 1,
                         lambda i=i: later(f'f-{i}'))))
        await asyncio.sleep(0)
        assert calls == [] and gate.waiting == 33
        release.set()
        await asyncio.wait_for(asyncio.gather(*tasks), 10)
        expected = []
        for i in range(3):
            expected.extend(f'f-{j}' for j in range(i*9, (i+1)*9))
            expected.append(f'i-{i}')
        expected.extend(f'f-{j}' for j in range(27, 30))
        assert calls == expected
        assert [e['task_id'] for e in events if e['event'] == 'started'][limit:] == expected
        assert gate.peak_active == limit and gate.active == gate.waiting == 0
        assert gate._available == limit
    asyncio.run(check())


@pytest.mark.parametrize('phase', ['initial', 'pre_review'])
@pytest.mark.parametrize('limit', [1, 3, 12])
def test_single_queue_uses_all_capacity_even_after_nine_followups(phase, limit):
    async def check():
        gate = TeacherAdmission(limit, [], started=time.monotonic())
        calls = []
        async def quick():
            return None
        for i in range(20):
            await gate.run('pre_review', f'prime-{i}', 1, quick)
        release = asyncio.Event()
        async def hold(i):
            calls.append(i)
            await release.wait()
        tasks = [asyncio.create_task(gate.run(phase, f't-{i}', 1, lambda i=i: hold(i)))
                 for i in range(limit)]
        await asyncio.sleep(0)
        assert calls == list(range(limit))
        assert gate.active == limit and gate.waiting == 0
        release.set()
        await asyncio.wait_for(asyncio.gather(*tasks), 10)
        assert gate._available == limit
    asyncio.run(check())


@pytest.mark.parametrize('cancelled_phase', ['initial', 'pre_review'])
def test_cancelled_queue_heads_do_not_consume_fairness_turn(cancelled_phase):
    async def check():
        gate = TeacherAdmission(9, [], started=time.monotonic())
        # Exercise one synchronous dispatch pass with multiple free slots,
        # including cancellation before the coroutine has removed its waiter.
        make = asyncio.get_running_loop().create_future
        cancelled = make()
        cancelled.cancel()
        followups, initials = gate._waiters
        (initials if cancelled_phase == 'initial' else followups).append(cancelled)
        high = [make() for _ in range(10)]
        low = [make() for _ in range(2)]
        followups.extend(high)
        initials.extend(low)
        gate._wake_waiters()
        assert all(f.done() for f in high[:9])
        assert not high[9].done() and not low[0].done()
        gate._release()
        assert low[0].done() and not high[9].done()
        gate._release()
        assert high[9].done() and not low[1].done()
        gate._release()
        assert low[1].done()
    asyncio.run(check())


@pytest.mark.parametrize('cancelled_phase', ['initial', 'pre_review'])
def test_cancel_after_grant_at_fairness_boundary_returns_slot(cancelled_phase):
    async def check():
        gate = TeacherAdmission(1, [], started=time.monotonic())
        await gate._acquire('initial')  # Hold the single slot.
        gate._followup_streak = 9 if cancelled_phase == 'initial' else 8
        victim = asyncio.create_task(gate._acquire(cancelled_phase))
        high = asyncio.create_task(gate._acquire('pre_review'))
        low = asyncio.create_task(gate._acquire('initial'))
        await asyncio.sleep(0)
        gate._release()  # Reserve the victim's slot before it resumes.
        victim.cancel()
        with pytest.raises(asyncio.CancelledError):
            await victim
        # A cancelled grant still counts as a grant; capacity is returned and
        # the next choice follows the resulting streak, without leaking G.
        first, second = (high, low) if cancelled_phase == 'initial' else (low, high)
        await asyncio.wait_for(asyncio.shield(first), 10)
        assert not second.done()
        gate._release()
        await asyncio.wait_for(second, 10)
        gate._release()
        assert gate._available == 1 and not any(gate._waiters)
    asyncio.run(check())


@pytest.mark.parametrize('failure', ['exception','cancelled'])
def test_failed_active_episode_releases_slot_without_retry(failure):
    async def check():
        gate = TeacherAdmission(1, [], started=time.monotonic())
        entered, release = asyncio.Event(), asyncio.Event()
        calls = []
        async def failing():
            calls.append('failed')
            entered.set()
            await release.wait()
            raise TimeoutError('single attempt')
        async def next_call():
            calls.append('next')
            return 'ok'
        first = asyncio.create_task(gate.run('initial','first',1,failing))
        await entered.wait()
        second = asyncio.create_task(gate.run('refinement','second',2,next_call))
        await asyncio.sleep(0)
        if failure == 'cancelled':first.cancel()
        else:release.set()
        with pytest.raises(asyncio.CancelledError if failure == 'cancelled' else TimeoutError):
            await first
        assert await second == 'ok'
        assert calls == ['failed','next']
        assert gate.active == gate.waiting == 0
        assert gate.summary()['dispatched'] == gate.summary()['finished'] == 2
    asyncio.run(check())


@pytest.mark.parametrize('limit', [1,2])
def test_full_round_shares_g_across_initial_and_refinement_but_keeps_w(round_setup, tmp_path, limit):
    from taskpilot.generation.round import run
    x = round_setup
    root = tmp_path/'g-round'
    prepare_directory(root)
    config = json.loads(x['run_path'].read_text())
    config['selection_seed'] = 17
    config['execution'].update(max_inflight_tasks=3, max_teacher_episodes=limit)
    config['ramp'] = dict(initial=3,tick_seconds=300,batch=3,batch_seconds=0,step=30,slow_step=10)
    active, peak, calls = 0, 0, []
    async def transport(author_config, body, identity):
        nonlocal active, peak
        # RPC and its remote budget are created after queue admission.
        assert body['max_time_seconds'] == config['generation']['max_time_seconds']
        active += 1
        peak = max(peak, active)
        calls.append(identity)
        try:
            await asyncio.sleep(.02)
            return await x['transport'](author_config, body, identity)
        finally:
            active -= 1
    async def validator(folder, task_path):
        # A blocked downstream phase must not hold a teacher slot.
        await asyncio.sleep(.03)
        return await x['validator'](folder, task_path)
    class Images:
        async def retain(self,*args):pass
        async def release(self,*args):pass
    async def execute():
        return await asyncio.wait_for(run(config, output=root/'pipeline', transport=transport,
            validator=validator, images=Images(), runtime=x['Runtime']()), timeout=15)
    result = asyncio.run(execute())
    assert result['target_met'] and result['window']['peak'] == 3
    assert peak == limit
    assert len(calls) == len(set(calls))
    assert result['teacher_admission']['dispatched'] >= len(calls)
    assert result['initial_calls'] == 3 and result['refinement_calls'] >= 1
    assert result['teacher_admission']['peak_active'] == limit
    assert result['teacher_admission']['active'] == result['teacher_admission']['waiting'] == 0
    metrics = json.loads((root/'pipeline/round-metrics.json').read_text())
    assert metrics['teacher_admission'] == result['teacher_admission']
    starts = [e for e in metrics['events'] if e['stage']=='teacher_admission' and e['event']=='started']
    assert {'initial', 'refinement', 'rewrite', 'tests', 'gold', 'pre_review'} == {e['episode_stage'] for e in starts}
    assert max(e['queue_wait_seconds'] for e in starts) > 0
    assert all(e['active'] <= limit for e in starts)


def test_split_configs_reject_mismatched_g_before_external_work(round_setup):
    from taskpilot.generation.config import load_round_inputs as load_inputs
    x = round_setup
    config = json.loads(x['run_path'].read_text())
    config['execution']['max_teacher_episodes'] = 2
    x['run_path'].write_bytes(encoded(config))
    with pytest.raises(ContractError, match='limit G'):
        load_inputs(x['gen_path'], x['run_path'])
