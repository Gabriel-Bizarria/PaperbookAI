import pytest

from paperbookai.logging_setup import close_logging


@pytest.fixture(autouse=True)
def reset_paperbookai_logger():
    yield
    close_logging()
