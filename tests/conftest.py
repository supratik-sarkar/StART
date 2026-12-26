from __future__ import annotations

import os
import socket
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# The same profile as `make test` and the workflows: nothing is downloaded.
os.environ.setdefault("START_PROFILE", "airgapped")


@pytest.fixture()
def toy_frame() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = 500
    df = pd.DataFrame(
        {
            "a": rng.normal(0, 1, n),
            "b": rng.gamma(2, 2, n),
            "c": rng.integers(0, 5, n).astype(float),
        }
    )
    df["target"] = (df["a"] + rng.normal(0, 1, n) > 0).astype(int)
    df["score"] = 1 / (1 + np.exp(-(df["a"] + rng.normal(0, 0.5, n))))
    df.loc[:9, "b"] = np.nan
    return df


_LOCAL_HOSTS = {None, "", "localhost", "127.0.0.1", "::1", "0.0.0.0", "testserver"}


@pytest.fixture(autouse=True)
def no_network(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch):
    """A test that looks up a remote host fails, even when the code swallows the error.

    Mark a test ``network`` or ``integration`` to let it through.
    """
    if request.node.get_closest_marker("network") or request.node.get_closest_marker("integration"):
        yield
        return
    real, attempts = socket.getaddrinfo, []

    def local_only(host, *args, **kwargs):
        name = host.decode() if isinstance(host, bytes) else host
        if name in _LOCAL_HOSTS:
            return real(host, *args, **kwargs)
        attempts.append(name)
        raise socket.gaierror(f"tests are offline, refused: {name}")

    monkeypatch.setattr(socket, "getaddrinfo", local_only)
    yield
    assert not attempts, f"this test tried to reach {sorted(set(attempts))}"


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Leave out the tests named in quarantine.txt, the same way on every machine.

    Set START_RUN_QUARANTINED=1 to run them on purpose.
    """
    if os.environ.get("START_RUN_QUARANTINED") == "1":
        return
    lines = Path(__file__).with_name("quarantine.txt").read_text(encoding="utf-8").splitlines()
    names = {line.split("#", 1)[0].strip() for line in lines} - {""}
    off = [item for item in items if item.nodeid.split("[", 1)[0] in names]
    if off:
        config.hook.pytest_deselected(items=off)
        items[:] = [item for item in items if item not in off]
