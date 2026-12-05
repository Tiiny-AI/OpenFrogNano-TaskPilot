"""The compatibility launcher invokes the plain grader without Hermes leases."""
from types import SimpleNamespace
import sys
from taskpilot.adapters.managed_grader_server import main


def test_legacy_launcher_runs_plain_grader(monkeypatch):
    calls=[]
    monkeypatch.setattr(sys,'argv',['grader','--hermes-path','unused','--image-config','unused','grader.toml'])
    monkeypatch.setitem(sys.modules,'swe_grader.cli',SimpleNamespace(main=lambda args:calls.append(args) or 0))
    assert main()==0
    assert calls==[['serve','grader.toml']]
