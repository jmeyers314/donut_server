"""Fixtures shared across test modules."""
import sys
from typing import NamedTuple

import pytest


@pytest.fixture(autouse=True)
def _no_baseline(monkeypatch):
    """No test inherits a server baseline config.

    Not from the shell, which the lifespan reads (scons passes only an
    allowlist through, but a bare pytest passes everything), and not from an
    earlier test's lifespan, which installs it in a module global. Only reset
    if the server is already imported, so a stack-only module is not made to
    import it.
    """
    monkeypatch.delenv("DONUT_SERVER_BASELINE_CONFIG", raising=False)
    server = sys.modules.get("lsst.ts.donut_server.server")
    if server is not None:
        monkeypatch.setattr(server, "BASELINE", None)


class OpenedButler(NamedTuple):
    butler: object
    closed: list


@pytest.fixture
def opened_butlers(monkeypatch):
    """Every Butler the code under test opens, each with whether it was closed.

    Fork safety, asserted rather than left to a `finally` being right: the task
    forks eight cutout workers per push, and a Butler left open into them is
    not an error but undefined behavior in a forked child, which looks like a
    flaky job. Wraps `Butler.from_config`, which is where every Butler in the
    service comes from.
    """
    from lsst.daf.butler import Butler

    opened: list[OpenedButler] = []
    real = Butler.from_config

    def from_config(*args, **kwargs):
        butler = real(*args, **kwargs)
        record = OpenedButler(butler, [])
        close = butler.close

        def tracked_close():
            record.closed.append(True)
            close()

        butler.close = tracked_close
        opened.append(record)
        return butler

    monkeypatch.setattr(Butler, "from_config", from_config)
    return opened
