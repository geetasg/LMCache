# SPDX-License-Identifier: Apache-2.0
"""Tests for ``PluginL2AdapterConfig.get_wanted_l1_memory_tags``.

A plugin adapter declares its wanted L1 memory tags in its own config class,
as a built-in adapter does. A borrowing plugin wants a shadow L1.
"""

# Standard
import sys
import types

# Third Party
import pytest

# First Party
from lmcache.v1.distributed.api import MemoryResidency, MemorySegment, MemoryTags
from lmcache.v1.distributed.l2_adapters.base import L2AdapterInterface
from lmcache.v1.distributed.l2_adapters.config import L2AdapterConfigBase
from lmcache.v1.distributed.l2_adapters.plugin_l2_adapter import (
    PluginL2AdapterConfig,
)

SHADOW = MemoryTags(MemorySegment.DRAM, MemoryResidency.SHADOW)


class _BorrowerConfig(L2AdapterConfigBase):
    def __init__(self, name: str) -> None:
        self.name = name

    @classmethod
    def from_dict(cls, d: dict) -> "_BorrowerConfig":
        return cls(d.get("name", ""))

    @classmethod
    def help(cls) -> str:
        return "name (str)"

    def get_wanted_l1_memory_tags(self) -> tuple[MemoryTags, ...]:
        return (SHADOW,)


@pytest.fixture
def plugin_module(monkeypatch):
    """A plugin module with a borrowing adapter class and its config class."""
    module = types.ModuleType("fake_borrowing_plugin")
    module.BorrowerAdapter = type("BorrowerAdapter", (L2AdapterInterface,), {})
    module.BorrowerAdapterConfig = _BorrowerConfig
    module.PlainAdapter = type("PlainAdapter", (L2AdapterInterface,), {})
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return module


def test_the_tags_come_from_the_plugin_config(plugin_module):
    config = PluginL2AdapterConfig.from_dict(
        {
            "module_path": plugin_module.__name__,
            "class_name": "BorrowerAdapter",
            "adapter_params": {"name": "x"},
        }
    )
    assert config.get_wanted_l1_memory_tags() == (SHADOW,)
    built = config.build_plugin_config()
    assert isinstance(built, _BorrowerConfig) and built.name == "x"


def test_a_plugin_without_a_config_class_keeps_the_default_tags(plugin_module):
    config = PluginL2AdapterConfig.from_dict(
        {"module_path": plugin_module.__name__, "class_name": "PlainAdapter"}
    )
    assert config.build_plugin_config() is None
    assert (
        config.get_wanted_l1_memory_tags()
        == L2AdapterConfigBase.get_wanted_l1_memory_tags(config)
    )


def test_a_missing_module_is_reported():
    config = PluginL2AdapterConfig.from_dict(
        {"module_path": "no_such_plugin_module", "class_name": "X"}
    )
    with pytest.raises(ImportError):
        config.get_wanted_l1_memory_tags()
