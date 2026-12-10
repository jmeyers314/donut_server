"""Fixtures shared across test modules."""
from typing import NamedTuple

import pytest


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
