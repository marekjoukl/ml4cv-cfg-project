import pytest

import generate
from fakes import FakePipe


@pytest.fixture
def pipe(monkeypatch):
    """The fake pipeline, put in place of the function that loads the real one."""
    fake = FakePipe()
    monkeypatch.setattr(generate, "load_pipeline", lambda *args, **kwargs: fake)
    return fake
