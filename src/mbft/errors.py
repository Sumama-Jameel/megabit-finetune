"""Typed errors with stable process exit codes."""

from __future__ import annotations


class MBFTError(Exception):
    exit_code = 1


class ConfigError(MBFTError):
    exit_code = 2


class DependencyError(MBFTError):
    exit_code = 3


class IntegrityError(MBFTError):
    exit_code = 4


class BenchmarkError(MBFTError):
    exit_code = 5


class ModelLoadError(MBFTError):
    exit_code = 6


class ComparisonError(MBFTError, ValueError):
    exit_code = 7
