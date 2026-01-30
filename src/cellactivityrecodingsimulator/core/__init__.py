"""Core module for simulation logic and CLI."""

from .simulator import Simulator
from .cli import main, parse_args

__all__ = ["Simulator", "main", "parse_args"]
