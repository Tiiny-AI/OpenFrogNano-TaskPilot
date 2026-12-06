import socket

import pytest

import offline_example as builder


@pytest.fixture
def example(tmp_path):
    return builder.build(tmp_path / "example")


@pytest.fixture
def offline_only(monkeypatch):
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')
    monkeypatch.setenv('RAY_ENABLE_AUTO_CONNECT', '0')

    def deny(*args, **kwargs):
        pytest.fail('Offline test attempted a network connection')

    monkeypatch.setattr(socket, 'create_connection', deny)
    monkeypatch.setattr(socket.socket, 'connect', deny)
