#!/usr/bin/env python3
"""Run offline tests only; any attempt to open a real serial port fails the test."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


def main():
    sys.path.insert(0, str(ROOT))
    with patch('serial.Serial', side_effect=AssertionError('离线测试禁止打开真实串口')):
        suite = unittest.defaultTestLoader.discover(
            str(ROOT / 'tests'), pattern='test_*.py', top_level_dir=str(ROOT))
        outcome = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if outcome.wasSuccessful() else 1


if __name__ == '__main__':
    raise SystemExit(main())
