"""Concurrency and cleanup boundaries of task-owned images, without Docker."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
import subprocess
import threading
import io
import urllib.error
import pytest
from taskpilot.adapters.task_images import TaskImages, ImageTasks, ImageError

A='registry.test/swe/a@sha256:'+'a'*64
B='registry.test/swe/b@sha256:'+'b'*64

class Docker:
    def __init__(self):
        self.images={}
        self.pulls=[]
        self.removed=[]
        self.containers=set()
        self.started=threading.Event()
        self.proceed=threading.Event()
        self.proceed.set()
    def inspect(self,ref): return self.images.get(ref)
    def pull(self,ref):
        self.pulls.append(ref)
        self.started.set()
        assert self.proceed.wait(5)
        self.images[ref]=ref
    def remove(self,ref,image):
        if ref in self.containers:
            raise ImageError('Image still has containers')
        self.removed.append(ref)
        del self.images[ref]

@pytest.fixture
def setup():
    docker=Docker()
    store=TaskImages(docker=docker,prefix='registry.test/swe/',floor=100,free=lambda:1000)
    return store,docker

def test_same_image_shared_pull_and_last_task_deletes(setup):
    store,docker=setup
    docker.proceed.clear()
    with ThreadPoolExecutor(2) as pool:
        first=pool.submit(store.retain,A,'task-a')
        assert docker.started.wait(5)
        second=pool.submit(store.retain,A,'task-b')
        docker.proceed.set()
        assert first.result(5)==second.result(5)=={'image_id':A}
    assert docker.pulls==[A]
    assert store.release(A,'task-a')=={'deleted':False}
    assert A in docker.images
    assert store.release(A,'task-b')=={'deleted':True}
    assert store.status()=={} and docker.removed==[A]

def test_duplicate_task_is_idempotent(setup):
    store,docker=setup
    store.retain(A,'task');store.retain(A,'task')
    assert store.status()[A]['owners']==['task']
    store.release(A,'task');store.release(A,'task')
    assert docker.pulls==docker.removed==[A]

def test_backend_activity_defers_last_release_and_deletes_after_completion(setup):
    store,docker=setup
    store.retain(A,'task')
    with store.using([A,A]):
        entry=store.entries[A]
        assert store.release(A,'task')=={'deleted':False,'deferred':True}
        assert store.release(A,'task')=={'deleted':False,'deferred':True}
        assert store.status()[A]['busy']==1
        assert store.status()[A]['pending_release']==['task']
        assert not docker.removed
    entry.deleting.result(5)
    assert docker.removed==[A] and store.status()=={}


def test_deferred_release_waits_for_all_backend_requests(setup):
    store,docker=setup
    store.retain(A,'task')
    with store.using([A]):
        entry=store.entries[A]
        with store.using([A]):
            assert store.release(A,'task')['deferred']
        assert store.status()[A]['busy']==1 and entry.deleting is None
        assert not docker.removed
    entry.deleting.result(5)
    assert docker.removed==[A]


def test_new_owner_preserves_image_when_deferred_owner_finishes(setup):
    store,docker=setup
    store.retain(A,'old')
    with store.using([A]):
        store.release(A,'old')
        store.retain(A,'new')
    assert store.status()[A]['owners']==['new']
    assert store.status()[A]['pending_release']==[] and not docker.removed
    store.release(A,'new')
    assert docker.removed==[A]


def test_all_owners_can_release_while_original_request_is_busy(setup):
    store,docker=setup
    store.retain(A,'old')
    with store.using([A]):
        entry=store.entries[A]
        store.release(A,'old')
        store.retain(A,'new')
        assert store.release(A,'new')=={'deleted':False}
        assert store.status()[A]['pending_release']==['old']
    entry.deleting.result(5)
    assert docker.removed==[A] and store.status()=={}


def test_same_owner_can_retain_again_before_deferred_cleanup(setup):
    store,docker=setup
    store.retain(A,'task')
    with store.using([A]):
        store.release(A,'task')
        store.retain(A,'task')
    assert store.status()[A]['pending_release']==[] and not docker.removed
    store.release(A,'task')
    assert docker.removed==[A]


def test_deferred_cleanup_preserves_preexisting_image(setup):
    store,docker=setup
    docker.images[A]=A
    store.retain(A,'task')
    with store.using([A]):
        entry=store.entries[A]
        store.release(A,'task')
    entry.deleting.result(5)
    assert store.status()=={} and A in docker.images and not docker.removed


def test_deferred_delete_failure_preserves_original_exception_and_failed_state(setup,caplog):
    store,docker=setup
    store.retain(A,'task');docker.containers.add(A)
    with pytest.raises(RuntimeError,match='original rollout failed'):
        with store.using([A]):
            entry=store.entries[A]
            store.release(A,'task')
            raise RuntimeError('original rollout failed')
    with pytest.raises(ImageError,match='containers'):entry.deleting.result(5)
    status=store.status()[A]
    assert status['owners']==status['pending_release']==['task']
    assert status['cleanup_error']=='ImageError: Image still has containers'
    with pytest.raises(ImageError):store.retain(A,'new')
    assert not docker.removed and docker.pulls==[A]


def test_background_deletion_serializes_new_retain_without_locking_other_images(setup):
    store,docker=setup
    store.retain(A,'old');store.retain(B,'other')
    started,proceed=threading.Event(),threading.Event()
    remove=docker.remove
    def gated(ref,image):
        if ref==A:
            started.set();assert proceed.wait(10)
        remove(ref,image)
    docker.remove=gated
    with store.using([A]):
        entry=store.entries[A]
        store.release(A,'old')
    assert started.wait(5)
    with ThreadPoolExecutor(2) as pool:
        try:
            newcomer=pool.submit(store.retain,A,'new')
            assert pool.submit(store.release,B,'other').result(5)=={'deleted':True}
            assert not newcomer.done()
            assert store.release(A,'old')=={'deleted':False,'deferred':True}
        finally:
            proceed.set()
        assert newcomer.result(5)=={'image_id':A}
    entry.deleting.result(5)
    assert docker.pulls.count(A)==2 and store.status()[A]['owners']==['new']
    store.release(A,'new')


def test_deferred_cleanup_thread_start_failure_is_visible_without_hiding_result(setup,monkeypatch):
    store,docker=setup
    store.retain(A,'task')
    def fail(thread):raise RuntimeError('cannot start cleanup thread')
    monkeypatch.setattr(threading.Thread,'start',fail)
    with store.using([A]):
        entry=store.entries[A]
        store.release(A,'task')
    with pytest.raises(RuntimeError,match='cannot start'):entry.deleting.result(5)
    assert 'cannot start' in store.status()[A]['cleanup_error']
    assert not docker.removed

def test_missing_retain_cannot_start_backend(setup):
    store,_=setup
    with pytest.raises(ImageError,match='Prepare'):
        with store.using([A]):pytest.fail('Must reject before backend')

def test_existing_image_is_preserved(setup):
    store,docker=setup
    docker.images[A]=A
    store.retain(A,'task');store.release(A,'task')
    assert not docker.pulls and not docker.removed and A in docker.images

def test_container_reference_or_uncertain_delete_retains_owner(setup):
    store,docker=setup
    store.retain(A,'task');docker.containers.add(A)
    result=store.release(A,'task')
    assert result['deferred'] and 'containers' in result['cleanup_error']
    assert store.status()[A]['owners']==['task'] and A in docker.images
    # Releasing again never repeats the failed deletion, even if the container
    # later disappears. Keep the failed state for inspection.
    docker.containers.clear()
    assert store.release(A,'task')['deferred']
    assert store.release(A,'task')['deferred']
    assert not docker.removed
    with pytest.raises(ImageError,match='containers'):store.retain(A,'next-task')
    assert store.status()[A]['owners']==['task']

def test_pull_timeout_is_not_retried_or_forgotten(setup):
    store,docker=setup
    def fail(ref):
        docker.pulls.append(ref)
        raise subprocess.TimeoutExpired('pull',7200)
    docker.pull=fail
    with pytest.raises(subprocess.TimeoutExpired):store.retain(A,'first')
    with pytest.raises(subprocess.TimeoutExpired):store.retain(A,'second')
    assert store.release(A,'second')=={'deleted':False}
    result=store.release(A,'first')
    assert result['deferred'] and 'TimeoutExpired' in result['cleanup_error']
    assert docker.pulls==[A] and store.status()[A]['owners']==['first']

def test_pull_does_not_block_another_image_or_status(setup):
    store,docker=setup
    docker.proceed.clear();docker.images[B]=B
    with ThreadPoolExecutor(2) as pool:
        first=pool.submit(store.retain,A,'first');assert docker.started.wait(5)
        assert pool.submit(store.retain,B,'second').result(2)=={'image_id':B}
        assert len(store.status())==2
        docker.proceed.set();first.result(5)

def test_distinct_cold_images_can_all_start_without_a_pull_limit(setup):
    store,docker=setup
    refs=['registry.test/swe/image-'+str(i)+'@sha256:'+format(i,'064x') for i in range(64)]
    started=threading.Condition()
    docker.proceed.clear()
    def pull(ref):
        with started:
            docker.pulls.append(ref)
            started.notify_all()
        assert docker.proceed.wait(10)
        docker.images[ref]=ref
    docker.pull=pull
    with ThreadPoolExecutor(len(refs)) as pool:
        futures=[pool.submit(store.retain,ref,'task-'+str(i)) for i,ref in enumerate(refs)]
        try:
            with started:
                assert started.wait_for(lambda:len(docker.pulls)==len(refs),timeout=5)
        finally:
            docker.proceed.set()
        assert [f.result(5) for f in futures]==[{'image_id':ref} for ref in refs]
    for i,ref in enumerate(refs):store.release(ref,'task-'+str(i))
    assert store.status()=={}

def test_new_task_waits_for_deletion_before_repull(setup):
    store,docker=setup
    store.retain(A,'first')
    started,proceed=threading.Event(),threading.Event()
    remove=docker.remove
    def gated(*args):
        started.set();assert proceed.wait(5);remove(*args)
    docker.remove=gated
    with ThreadPoolExecutor(2) as pool:
        deletion=pool.submit(store.release,A,'first');assert started.wait(5)
        next_task=pool.submit(store.retain,A,'second')
        assert store.status()[A]['owners']==['first']
        proceed.set();deletion.result(5);next_task.result(5)
    assert docker.pulls==[A,A] and store.status()[A]['owners']==['second']

def test_deleting_one_image_does_not_block_another_image(setup):
    store,docker=setup
    store.retain(A,'first');store.retain(B,'second')
    started,proceed=threading.Event(),threading.Event()
    remove=docker.remove
    def gated(ref,image):
        if ref==A:
            started.set();assert proceed.wait(10)
        remove(ref,image)
    docker.remove=gated
    with ThreadPoolExecutor(2) as pool:
        first=pool.submit(store.release,A,'first')
        try:
            assert started.wait(5)
            assert pool.submit(store.release,B,'second').result(5)=={'deleted':True}
            assert A in docker.images and B not in docker.images
            assert store.status()[A]['deleting'] is True
        finally:
            proceed.set()
        assert first.result(5)=={'deleted':True}
    assert store.status()=={}

def test_disk_floor_rejects_before_pull(setup):
    store,docker=setup;store.free=lambda:10
    with pytest.raises(ImageError,match='disk space'):store.retain(A,'task')
    assert not docker.pulls

def test_client_releases_all_attempted_hosts_when_retain_response_is_lost():
    images=ImageTasks(['http://one','http://two','http://one/'])
    calls=[]
    def request(endpoint,action,ref,owner):
        calls.append((endpoint,action))
        if endpoint=='http://two' and action=='retain':raise ImageError('response lost')
    images.request=request
    async def run():
        with pytest.raises(ImageError,match='response lost'):
            async with images.scope('task',A):pytest.fail('Retention failed')
    asyncio.run(run())
    assert calls==[('http://one','retain'),('http://two','retain'),('http://two','release'),('http://one','release')]

@pytest.mark.parametrize('failure',[ImageError('HTTP Error 409: Conflict'),TimeoutError('response lost')])
def test_client_cleanup_failure_is_logged_and_does_not_retry(failure,caplog):
    images=ImageTasks(['http://one'])
    calls=[]
    def request(endpoint,action,*args):
        calls.append(action)
        if action=='release':raise failure
    images.request=request
    async def run():
        async with images.scope('task',A):pass
        await images.release('task')
    asyncio.run(run());assert calls==['retain','release']
    assert str(failure) in caplog.text


def test_client_cleanup_failure_does_not_replace_original_business_error():
    images=ImageTasks(['http://one']);calls=[]
    def request(endpoint,action,*args):
        calls.append(action)
        if action=='release':raise ImageError('HTTP Error 409: Conflict')
    images.request=request
    async def run():
        async with images.scope('task',A):raise ValueError('original task error')
    with pytest.raises(ValueError,match='original task error'):asyncio.run(run())
    assert calls==['retain','release']


def test_failed_delete_does_not_block_other_images_or_attempt_delete_again(setup):
    store,docker=setup;calls=[];remove=docker.remove
    def failing(ref,image):
        calls.append(ref)
        if ref==A:raise subprocess.TimeoutExpired('image rm',600)
        remove(ref,image)
    docker.remove=failing
    store.retain(A,'old');assert store.release(A,'old')['deferred']
    store.retain(B,'other');assert store.release(B,'other')=={'deleted':True}
    assert store.release(A,'old')['deferred']
    assert calls==[A,B] and A in docker.images
    assert 'TimeoutExpired' in store.status()[A]['cleanup_error']

def test_client_preserves_backend_http_error_body(monkeypatch):
    images=ImageTasks(['http://one'])
    failure=urllib.error.HTTPError('http://one/v1/task-images',409,'Conflict',{},
        io.BytesIO(b'{"error":"Image still has containers"}'))
    class Opener:
        def open(self,*args,**kwargs):raise failure
    monkeypatch.setattr('taskpilot.adapters.task_images.urllib.request.build_opener',lambda *args:Opener())
    with pytest.raises(ImageError,match='Image still has containers'):
        images.request('http://one','release',A,'task')
