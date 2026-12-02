# SPDX-License-Identifier: Apache-2.0
"""Tests for the plugin hooks of engine-driven transfer.

- ``DeviceSpec.transfer_context_cls``: a device plugin supplies the
  worker-side transfer context.
- ``MPServerConfig.engine_driven_strategy``: the server configuration names
  the server-side transfer strategy, as ``'module:Class'``. The module
  constructs one strategy for each instance and closes it when the instance
  leaves. ``RegisterEngineDrivenContextPayload.transfer_info`` carries the
  data of the worker for that strategy.
"""

# Standard
from typing import Any
from unittest.mock import MagicMock
import argparse

# Third Party
import msgspec
import pytest
import torch

# First Party
from lmcache.v1.client import worker_transfer
from lmcache.v1.client.worker_transfer import TransferContext, create_transfer_context
from lmcache.v1.common.custom_types import (
    PrepareRetrieveResponse,
    PrepareStoreResponse,
    RegisterEngineDrivenContextPayload,
)
from lmcache.v1.multiprocess.config import (
    add_mp_server_args,
    parse_args_to_mp_server_config,
)
from lmcache.v1.multiprocess.modules import engine_driven_transfer
from lmcache.v1.multiprocess.modules.engine_driven_transfer import (
    EngineDrivenTransferModule,
)
from lmcache.v1.multiprocess.modules.server_transfer import (
    InlineTransferStrategy,
    TransferStrategy,
    load_transfer_strategy_cls,
)
from lmcache.v1.platform.base.device_spec import DeviceSpec
from lmcache.v1.platform.transfer_mode import MPTransferMode

# ---------------------------------------------------------------------------
# Test doubles
# ---------------------------------------------------------------------------


class RecordingStrategy(TransferStrategy):
    """A strategy that records its calls."""

    instances: list["RecordingStrategy"] = []

    def __init__(self, storage_manager: Any, registration: Any) -> None:
        self.storage_manager = storage_manager
        self.registration = registration
        self.calls: list[str] = []
        self.closed = 0
        RecordingStrategy.instances.append(self)

    def close(self) -> None:
        self.closed += 1

    def prepare_store(self, key, instance_id, context, resolve_obj_keys, **_kw):
        self.calls.append("prepare_store")
        return PrepareStoreResponse(context={"recorded": True})

    def commit_store(
        self, key, instance_id, cpu_data, context, resolve_obj_keys, **_kw
    ):
        self.calls.append("commit_store")
        return True

    def prepare_retrieve(self, key, instance_id, resolve_obj_keys, **_kw):
        self.calls.append("prepare_retrieve")
        return PrepareRetrieveResponse(success=True)

    def commit_retrieve(self, key, instance_id):
        self.calls.append("commit_retrieve")
        return True


class FailingCloseStrategy(RecordingStrategy):
    """A strategy whose close fails."""

    def close(self) -> None:
        super().close()
        raise RuntimeError("close failed")


class NotAStrategy:
    pass


class RecordingContext(TransferContext):
    """A worker transfer context that a device plugin supplies."""

    def register(self, *args: Any, **kwargs: Any) -> None:
        pass

    def unregister(self) -> None:
        return None

    def create_recorded_event(self) -> None:
        return None

    def submit_store(self, *args: Any, **kwargs: Any) -> Any:
        return None

    def submit_retrieve(self, *args: Any, **kwargs: Any) -> Any:
        return None

    def close(self) -> None:
        pass

    def flush_inflight_stores(self) -> None:
        pass


class PluginSpec(DeviceSpec):
    """A device spec whose plugin gives a transfer context, in engine-driven mode."""

    def __init__(self, cls: Any) -> None:
        super().__init__()
        self._cls = cls

    @property
    def device_type(self) -> str:
        return "cpu"

    @property
    def transfer_context_cls(self) -> Any:
        return self._cls

    def default_mp_transfer_mode(self) -> MPTransferMode:
        return MPTransferMode.ENGINE_DRIVEN


def kv_caches() -> dict[str, torch.Tensor]:
    return {"layer_0": torch.zeros(2, 4, 4, 2, 8)}


# ---------------------------------------------------------------------------
# load_transfer_strategy_cls and the server flag
# ---------------------------------------------------------------------------


def test_load_a_strategy_class():
    cls = load_transfer_strategy_cls(
        "lmcache.v1.multiprocess.modules.server_transfer:InlineTransferStrategy"
    )
    assert cls is InlineTransferStrategy


@pytest.mark.parametrize(
    "spec",
    [
        "no_colon",
        "module_only:",
        ":ClassOnly",
        "no.such.module:Thing",
        "lmcache.v1.multiprocess.modules.server_transfer:NoSuchClass",
        f"{__name__}:NotAStrategy",
        "os:sep",
    ],
)
def test_reject_a_bad_strategy(spec: str):
    with pytest.raises(ValueError):
        load_transfer_strategy_cls(spec)


def _parse(argv: list[str]):
    parser = argparse.ArgumentParser()
    add_mp_server_args(parser)
    return parser.parse_args(argv)


def test_server_config_flag():
    config = parse_args_to_mp_server_config(
        _parse(["--engine-driven-strategy", f"{__name__}:RecordingStrategy"])
    )
    assert config.engine_driven_strategy == f"{__name__}:RecordingStrategy"
    assert parse_args_to_mp_server_config(_parse([])).engine_driven_strategy == ""


# ---------------------------------------------------------------------------
# EngineDrivenTransferModule with a configured strategy
# ---------------------------------------------------------------------------


def make_ctx() -> MagicMock:
    ctx = MagicMock()
    ctx.shm_pool_info = {"shm_name": "", "pool_size": 0}
    ctx.chunk_size = 8
    ctx.null_block_id = 0
    return ctx


def payload(transfer_info: bytes = b"") -> RegisterEngineDrivenContextPayload:
    return RegisterEngineDrivenContextPayload(
        instance_id=7,
        model_name="m",
        world_size=1,
        block_size=4,
        num_layers=2,
        hidden_dim_size=16,
        dtype_str="float32",
        use_mla=False,
        chunk_size=8,
        num_physical_slots=8,
        transfer_info=transfer_info,
    )


def module_with(strategy: str) -> EngineDrivenTransferModule:
    module = EngineDrivenTransferModule(make_ctx(), strategy=strategy)
    module.register_kv_cache_engine_driven_context(payload(b"info=2"))
    return module


def test_payload_transfer_info_defaults_to_empty_and_round_trips():
    plain = RegisterEngineDrivenContextPayload(
        instance_id=1,
        model_name="m",
        world_size=1,
        block_size=4,
        num_layers=2,
        hidden_dim_size=16,
        dtype_str="float32",
        use_mla=False,
        chunk_size=8,
        num_physical_slots=8,
    )
    assert plain.transfer_info == b""
    sent = payload(b"\x01\x02")
    got = msgspec.msgpack.decode(
        msgspec.msgpack.encode(sent), type=RegisterEngineDrivenContextPayload
    )
    assert got.transfer_info == b"\x01\x02"


def test_module_constructs_the_configured_strategy_for_each_instance():
    RecordingStrategy.instances.clear()
    module = module_with(f"{__name__}:RecordingStrategy")
    try:
        assert len(RecordingStrategy.instances) == 1
        strategy = RecordingStrategy.instances[0]
        assert strategy.storage_manager is module.context.storage_manager
        assert strategy.registration.instance_id == 7
        assert strategy.registration.transfer_info == b"info=2"
        # A repeated registration keeps the strategy of the instance.
        module.register_kv_cache_engine_driven_context(payload(b"info=2"))
        assert len(RecordingStrategy.instances) == 1
    finally:
        module.close()


def test_module_closes_the_strategy_when_the_instance_unregisters():
    RecordingStrategy.instances.clear()
    module = module_with(f"{__name__}:RecordingStrategy")
    try:
        module.unregister_kv_cache(7)
        assert RecordingStrategy.instances[0].closed == 1
    finally:
        module.close()
    assert RecordingStrategy.instances[0].closed == 1


def test_module_closes_the_strategy_of_a_reaped_instance():
    RecordingStrategy.instances.clear()
    module = module_with(f"{__name__}:RecordingStrategy")
    try:
        module.reap_stale_instances(reap_timeout_s=0.0, registration_grace_s=0.0)
        assert RecordingStrategy.instances[0].closed == 1
    finally:
        module.close()


def test_module_closes_each_strategy_when_the_server_stops():
    RecordingStrategy.instances.clear()
    module = module_with(f"{__name__}:RecordingStrategy")
    module.close()
    assert RecordingStrategy.instances[0].closed == 1


def test_a_failed_close_does_not_stop_the_unregistration():
    RecordingStrategy.instances.clear()
    module = module_with(f"{__name__}:FailingCloseStrategy")
    try:
        module.unregister_kv_cache(7)
        assert RecordingStrategy.instances[0].closed == 1
    finally:
        module.close()


def test_module_default_strategy_is_built_in(monkeypatch):
    created: list[Any] = []
    real = engine_driven_transfer.create_transfer_strategy

    def spy(*args: Any, **kwargs: Any):
        created.append(True)
        return real(*args, **kwargs)

    monkeypatch.setattr(engine_driven_transfer, "create_transfer_strategy", spy)
    module = module_with("")
    module.close()
    assert created == [True]


def test_module_rejects_a_bad_strategy():
    with pytest.raises(ValueError):
        EngineDrivenTransferModule(make_ctx(), strategy=f"{__name__}:NotAStrategy")


# ---------------------------------------------------------------------------
# DeviceSpec.transfer_context_cls
# ---------------------------------------------------------------------------


def test_device_spec_default_is_none():
    class Plain(DeviceSpec):
        @property
        def device_type(self) -> str:
            return "cpu"

    assert Plain().transfer_context_cls is None


@pytest.mark.parametrize("mode", ["auto", "engine_driven"])
def test_plugin_transfer_context_is_used(monkeypatch, mode: str):
    monkeypatch.setattr(
        worker_transfer, "get_device_spec", lambda _t: PluginSpec(RecordingContext)
    )
    req_client = MagicMock()
    ctx = create_transfer_context(
        kv_caches(), instance_id=3, req_client=req_client, mode=mode
    )
    assert isinstance(ctx, RecordingContext)
    assert ctx._instance_id == 3
    assert ctx._req_client is req_client


def test_plugin_transfer_context_must_be_a_transfer_context(monkeypatch):
    monkeypatch.setattr(
        worker_transfer, "get_device_spec", lambda _t: PluginSpec(NotAStrategy)
    )
    with pytest.raises(TypeError):
        create_transfer_context(
            kv_caches(), instance_id=3, req_client=MagicMock(), mode="engine_driven"
        )


def test_no_plugin_context_keeps_the_built_in(monkeypatch):
    monkeypatch.setattr(worker_transfer, "get_device_spec", lambda _t: PluginSpec(None))
    ctx = create_transfer_context(
        kv_caches(), instance_id=3, req_client=MagicMock(), mode="engine_driven"
    )
    assert isinstance(ctx, TransferContext)
    assert not isinstance(ctx, RecordingContext)
