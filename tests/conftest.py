import os
import socket
import warnings

import pytest

with warnings.catch_warnings():
    # PyMuPDF's SWIG module warns on import; under `-W error` that segfaults.
    warnings.simplefilter("ignore")
    import pymupdf  # noqa: F401
    import pymupdf4llm  # type: ignore[import-untyped]  # noqa: F401

from paperbookai.logging_setup import close_logging


@pytest.fixture(autouse=True)
def reset_paperbookai_logger():
    yield
    close_logging()


@pytest.fixture(autouse=True)
def no_network(request, monkeypatch):
    if request.node.get_closest_marker("live"):
        yield
        return
    attempts = []

    def refuse(self, address, *args):
        attempts.append(address)
        raise OSError("tests must not open network connections")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    yield
    assert not attempts, f"network connection attempted: {attempts}"


def pytest_collection_modifyitems(config, items):
    if os.environ.get("PAPERBOOKAI_LIVE") == "1":
        return
    skip = pytest.mark.skip(reason="live check; set PAPERBOOKAI_LIVE=1 (paid)")
    for item in items:
        if item.get_closest_marker("live"):
            item.add_marker(skip)
