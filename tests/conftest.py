import pytest


@pytest.fixture
def pipe(monkeypatch):
    """The fake pipeline, put in place of the function that loads the real one."""
    # imported here, not at the top: the tests of rate.py and push_results.sh then run without torch
    import generate
    from fakes import FakePipe

    fake = FakePipe()
    monkeypatch.setattr(generate, "load_pipeline", lambda *args, **kwargs: fake)
    return fake
