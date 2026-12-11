"""Optional pytest support; protect imports/collection as well as test execution."""
from unittest.mock import patch

_guard = None


def pytest_sessionstart(session):
    global _guard
    _guard = patch('serial.Serial', side_effect=AssertionError('离线测试禁止打开真实串口'))
    _guard.start()


def pytest_sessionfinish(session, exitstatus):
    if _guard is not None:
        _guard.stop()
