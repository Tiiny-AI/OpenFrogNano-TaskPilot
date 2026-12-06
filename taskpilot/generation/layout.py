"""Deterministic, unbounded task identities and run-scoped bundle layouts."""
from pathlib import Path


def candidate(output, run_id, index):
    if type(index) is not int or index < 1:
        raise ValueError('Task index must be a positive integer')
    task_id = run_id + '-task-' + str(index).zfill(4)
    folder = Path(output) / 'candidates' / task_id
    return dict(task_id=task_id, folder=str(folder), bundle_root=str(folder / 'bundle'))


def grader_scope(output, run_id, layout, max_revisions=1):
    # Only this constant-size anchor exists at prepare time. Bundle directories
    # are created by ordinary artifact writes, never by the grader.
    root = Path(output) / 'candidates'
    root.mkdir()
    return dict(root=str(root), run_id=run_id, layout=layout, max_revisions=max_revisions)
