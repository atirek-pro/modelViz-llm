import sys

import psutil

from model_viz.core import hardware


def test_total_memory_is_real_ram():
    assert hardware._total_memory() == psutil.virtual_memory().total


def test_total_memory_last_resort(monkeypatch):
    monkeypatch.setitem(sys.modules, "psutil", None)            # pretend psutil isn't installed
    monkeypatch.delattr(hardware.os, "sysconf", raising=False)  # and we're on Windows
    assert hardware._total_memory() == 16 * 2**30