"""
Generic plugin registry — base class used by GuardrailRegistry,
JudgeRegistry, TelemetryRegistry, etc.
"""
from __future__ import annotations

from typing import Dict, Generic, List, Optional, Type, TypeVar

T = TypeVar("T")


class Registry(Generic[T]):
    """Thread-safe, generic plugin registry."""

    def __init__(self, name: str) -> None:
        self._name = name
        self._store: Dict[str, T] = {}

    def register(self, key: str, plugin: T) -> None:
        self._store[key] = plugin

    def unregister(self, key: str) -> None:
        self._store.pop(key, None)

    def get(self, key: str) -> Optional[T]:
        return self._store.get(key)

    def get_all(self) -> List[T]:
        return list(self._store.values())

    def keys(self) -> List[str]:
        return list(self._store.keys())

    def __len__(self) -> int:
        return len(self._store)

    def __repr__(self) -> str:
        return f"Registry[{self._name}]({list(self._store.keys())})"
