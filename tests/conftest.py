import socket

import pytest

from paperbookai.logging_setup import close_logging


@pytest.fixture(autouse=True)
def reset_paperbookai_logger():
    yield
    close_logging()


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    attempts = []

    def refuse(self, address, *args):
        attempts.append(address)
        raise OSError("tests must not open network connections")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    yield
    assert not attempts, f"network connection attempted: {attempts}"
