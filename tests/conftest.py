"""Keep widget tests off the desktop, even when a display is available."""

import os

import pytest

os.environ["QT_QPA_PLATFORM"] = "offscreen"


@pytest.fixture(scope="session")
def qapp():
    from PyQt6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


@pytest.fixture(scope="session")
def collect_steps():
    """Collect progress ticks and the final value of a batch job."""

    def collect(steps):
        ticks = []
        while True:
            try:
                ticks.append(next(steps))
            except StopIteration as finished:
                assert finished.value is not None, "job ended without a result"
                return ticks, finished.value

    return collect
