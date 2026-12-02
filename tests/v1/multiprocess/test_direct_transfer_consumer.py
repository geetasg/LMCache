# SPDX-License-Identifier: Apache-2.0
"""An example consumer of the plugin hooks of engine-driven transfer.

The consumer is a device-agnostic stand-in for a real plugin. A real plugin has
three parts, and the example has one class for each:

- ``ExampleL2Backend``: an L2 backend. It gives a location for each key at
  reserve, makes the key visible at commit, and locks it for a read.
- ``ExampleStrategy``: the server-side ``TransferStrategy``. It is the control
  plane. It reserves at prepare-store, commits or releases at commit-store,
  and locks and unlocks at prepare-retrieve and commit-retrieve. It moves no
  data.
- ``ExampleWorker``: the worker side. It plays the data plane: it writes the
  bytes to the locations that prepare-store returned, and reads them from the
  locations that prepare-retrieve returned. In a real plugin this step is
  the direct-transfer.

The tests drive ``EngineDrivenTransferModule`` with an example strategy named by
``--engine-driven-strategy``, as a server would.
"""

# Standard
from collections.abc import Callable, Sequence
from typing import Any
from unittest.mock import MagicMock
import threading

# Third Party
import pytest

# First Party
from lmcache.v1.common.custom_types import (
    IPCCacheServerKey,
    PrepareRetrieveResponse,
    PrepareStoreResponse,
    RegisterEngineDrivenContextPayload,
)
from lmcache.v1.distributed.api import ObjectKey
from lmcache.v1.multiprocess.modules.engine_driven_transfer import (
    EngineDrivenTransferModule,
)
from lmcache.v1.multiprocess.modules.server_transfer import TransferStrategy

CHUNK = 8
INSTANCE = 7
COMMIT_OK = b"ok"
CHUNK_BYTES = 16

# ---------------------------------------------------------------------------
# The example consumer
# ---------------------------------------------------------------------------


class ExampleL2Backend:
    """An L2 backend with a reserve, commit and lock lifecycle."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._next_slot = 0
        self.slots: dict[ObjectKey, int] = {}
        self.reserved: set[ObjectKey] = set()
        self.committed: set[ObjectKey] = set()
        self.locks: dict[ObjectKey, int] = {}
        self.data: dict[int, bytes] = {}

    def reserve(self, keys: Sequence[ObjectKey]) -> list[int | None]:
        """Return a location for each key. ``None`` for a key that is stored."""
        out: list[int | None] = []
        with self._lock:
            for key in keys:
                if key in self.committed or key in self.reserved:
                    out.append(None)
                    continue
                slot = self._next_slot
                self._next_slot += 1
                self.slots[key] = slot
                self.reserved.add(key)
                out.append(slot)
        return out

    def commit(self, keys: Sequence[ObjectKey]) -> None:
        with self._lock:
            for key in keys:
                self.reserved.discard(key)
                self.committed.add(key)

    def release(self, keys: Sequence[ObjectKey]) -> None:
        with self._lock:
            for key in keys:
                self.reserved.discard(key)
                self.slots.pop(key, None)

    def lock(self, keys: Sequence[ObjectKey]) -> list[int] | None:
        """Lock the keys for a read, all or nothing. Return their locations."""
        with self._lock:
            if any(key not in self.committed for key in keys):
                return None
            for key in keys:
                self.locks[key] = self.locks.get(key, 0) + 1
            return [self.slots[key] for key in keys]

    def unlock(self, keys: Sequence[ObjectKey]) -> None:
        with self._lock:
            for key in keys:
                self.locks[key] -= 1
                if not self.locks[key]:
                    del self.locks[key]

    def write(self, slot: int, payload: bytes) -> None:
        self.data[slot] = payload

    def read(self, slot: int) -> bytes:
        return self.data[slot]


class ExampleStrategy(TransferStrategy):
    """The control plane of the example consumer."""

    store = ExampleL2Backend()
    instances: list["ExampleStrategy"] = []

    def __init__(self, storage_manager: Any, registration: Any) -> None:
        self.registration = registration
        self.closed = 0
        self._writes: dict[tuple[int, IPCCacheServerKey], list[ObjectKey]] = {}
        self._reads: dict[tuple[int, IPCCacheServerKey], list[ObjectKey]] = {}
        ExampleStrategy.instances.append(self)

    @staticmethod
    def _groups(
        key: IPCCacheServerKey,
        resolve: Callable[[IPCCacheServerKey], list[ObjectKey]],
        group_keys: "list[list[ObjectKey]] | None",
    ) -> list[list[ObjectKey]]:
        return group_keys if group_keys is not None else [resolve(key)]

    def prepare_store(
        self,
        key,
        instance_id,
        context,
        resolve_obj_keys,
        group_keys=None,
        skipped_chunks=(),
    ):
        groups = self._groups(key, resolve_obj_keys, group_keys)
        locations: list[list[int | None]] = []
        reserved: list[ObjectKey] = []
        for gid, keys in enumerate(groups):
            skip = set(skipped_chunks[gid]) if skipped_chunks else set()
            todo = [c for c in range(len(keys)) if c not in skip]
            got = self.store.reserve([keys[c] for c in todo])
            row: list[int | None] = [None] * len(keys)
            for c, slot in zip(todo, got, strict=True):
                row[c] = slot
                if slot is not None:
                    reserved.append(keys[c])
            locations.append(row)
        if reserved:
            self._writes[(instance_id, key)] = reserved
        return PrepareStoreResponse(context={"locations": locations})

    def commit_store(
        self,
        key,
        instance_id,
        cpu_data,
        context,
        resolve_obj_keys,
        group_keys=None,
        chunk_range=None,
    ):
        reserved = self._writes.pop((instance_id, key), None)
        if reserved is None:
            return cpu_data == COMMIT_OK
        if cpu_data == COMMIT_OK:
            self.store.commit(reserved)
            return True
        self.store.release(reserved)
        return False

    def prepare_retrieve(
        self,
        key,
        instance_id,
        resolve_obj_keys,
        group_keys=None,
        group_first_chunk=(),
    ):
        groups = self._groups(key, resolve_obj_keys, group_keys)
        flat = [k for keys in groups for k in keys]
        slots = self.store.lock(flat)
        if slots is None:
            return PrepareRetrieveResponse(success=False)
        self._reads[(instance_id, key)] = flat
        return PrepareRetrieveResponse(success=True, context={"locations": slots})

    def commit_retrieve(self, key, instance_id):
        flat = self._reads.pop((instance_id, key), [])
        if flat:
            self.store.unlock(flat)
        return True

    def close(self) -> None:
        """Release what the instance still holds."""
        self.closed += 1
        for reserved in self._writes.values():
            self.store.release(reserved)
        self._writes.clear()
        for flat in self._reads.values():
            self.store.unlock(flat)
        self._reads.clear()


class ExampleWorker:
    """The data plane of the example consumer: it moves bytes to and from L2."""

    def __init__(
        self, module: EngineDrivenTransferModule, store: ExampleL2Backend
    ) -> None:
        self.module = module
        self.store = store

    def put(self, key: IPCCacheServerKey, *, fail: bool = False) -> bool:
        resp = self.module.prepare_store(key, INSTANCE)
        for row in resp.context["locations"]:
            for chunk, slot in enumerate(row):
                if slot is not None and not fail:
                    # The direct-transfer of one chunk to its location.
                    self.store.write(slot, bytes([chunk]) * CHUNK_BYTES)
        status = b"x:the write failed" if fail else COMMIT_OK
        return self.module.commit_store(key, INSTANCE, status)

    def get(self, key: IPCCacheServerKey) -> "list[bytes] | None":
        resp = self.module.prepare_retrieve(key, INSTANCE)
        if not resp.success:
            return None
        # The direct-transfer of each location into the worker.
        data = [self.store.read(slot) for slot in resp.context["locations"]]
        self.module.commit_retrieve(key, INSTANCE)
        return data


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def object_keys(key: IPCCacheServerKey) -> list[ObjectKey]:
    """One object key for each chunk of the token range."""
    first = key.start // CHUNK
    return [
        ObjectKey(
            chunk_hash=i.to_bytes(8, "big") + key.token_bytes[:8],
            model_name=key.model_name,
            kv_rank=0,
        )
        for i in range(first, key.end // CHUNK)
    ]


def ipc_key(tokens: int, request_id: str, salt: int = 0) -> IPCCacheServerKey:
    return IPCCacheServerKey(
        model_name="m",
        world_size=1,
        worker_id=None,
        token_bytes=salt.to_bytes(8, "big"),
        start=0,
        end=tokens,
        request_id=request_id,
    )


def make_ctx() -> MagicMock:
    ctx = MagicMock()
    ctx.shm_pool_info = {"shm_name": "", "pool_size": 0}
    ctx.chunk_size = CHUNK
    ctx.null_block_id = 0
    ctx.resolve_obj_keys = lambda key, _groups: [object_keys(key)]
    return ctx


def payload() -> RegisterEngineDrivenContextPayload:
    return RegisterEngineDrivenContextPayload(
        instance_id=INSTANCE,
        model_name="m",
        world_size=1,
        block_size=4,
        num_layers=2,
        hidden_dim_size=16,
        dtype_str="float32",
        use_mla=False,
        chunk_size=CHUNK,
        num_physical_slots=CHUNK,
        transfer_info=b"example",
    )


@pytest.fixture
def consumer():
    ExampleStrategy.store = ExampleL2Backend()
    ExampleStrategy.instances.clear()
    module = EngineDrivenTransferModule(
        make_ctx(), strategy=f"{__name__}:ExampleStrategy"
    )
    module.register_kv_cache_engine_driven_context(payload())
    try:
        yield (
            module,
            ExampleStrategy.store,
            ExampleWorker(module, ExampleStrategy.store),
        )
    finally:
        module.close()


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_the_module_builds_the_example_strategy_with_the_worker_data(consumer):
    assert len(ExampleStrategy.instances) == 1
    assert ExampleStrategy.instances[0].registration.transfer_info == b"example"


def test_a_store_then_a_retrieve_round_trips_the_bytes(consumer):
    _, store, worker = consumer
    key = ipc_key(2 * CHUNK, "r1")
    assert worker.put(key)
    assert len(store.committed) == 2
    assert not store.reserved
    assert worker.get(key) == [bytes([0]) * CHUNK_BYTES, bytes([1]) * CHUNK_BYTES]
    assert not store.locks


def test_the_keys_are_invisible_until_the_commit(consumer):
    module, store, worker = consumer
    key = ipc_key(2 * CHUNK, "r1")
    resp = module.prepare_store(key, INSTANCE)
    assert len(store.reserved) == 2
    assert not store.committed
    # A lookup of a reserved key is a miss.
    assert worker.get(key) is None
    for row in resp.context["locations"]:
        for slot in row:
            store.write(slot, b"x")
    assert module.commit_store(key, INSTANCE, COMMIT_OK)
    assert store.committed and not store.reserved
    assert worker.get(key) is not None


def test_a_failed_worker_write_releases_the_reservation(consumer):
    _, store, worker = consumer
    key = ipc_key(2 * CHUNK, "r1")
    assert not worker.put(key, fail=True)
    assert not store.reserved and not store.committed
    assert worker.get(key) is None
    # The keys are free: a later store of the same range succeeds.
    assert worker.put(key)
    assert len(store.committed) == 2


def test_a_second_store_of_stored_keys_writes_nothing(consumer):
    module, store, worker = consumer
    key = ipc_key(2 * CHUNK, "r1")
    assert worker.put(key)
    resp = module.prepare_store(key, INSTANCE)
    assert resp.context["locations"] == [[None, None]]
    assert module.commit_store(key, INSTANCE, COMMIT_OK)


def test_a_retrieve_is_a_miss_unless_every_chunk_is_stored(consumer):
    _, _, worker = consumer
    assert worker.put(ipc_key(CHUNK, "r1"))
    # The first chunk is stored, the second is not.
    assert worker.get(ipc_key(2 * CHUNK, "r2")) is None


def test_a_retrieve_holds_its_locks_until_the_commit(consumer):
    module, store, worker = consumer
    key = ipc_key(2 * CHUNK, "r1")
    assert worker.put(key)
    resp = module.prepare_retrieve(key, INSTANCE)
    assert resp.success
    assert sum(store.locks.values()) == 2
    assert module.commit_retrieve(key, INSTANCE)
    assert not store.locks


def test_unregister_releases_what_the_instance_holds(consumer):
    module, store, _ = consumer
    key = ipc_key(2 * CHUNK, "r1")
    module.prepare_store(key, INSTANCE)
    assert len(store.reserved) == 2
    module.unregister_kv_cache(INSTANCE)
    assert ExampleStrategy.instances[0].closed == 1
    assert not store.reserved


def test_the_server_stop_unlocks_a_retrieve_in_flight(consumer):
    module, store, worker = consumer
    key = ipc_key(2 * CHUNK, "r1")
    assert worker.put(key)
    assert module.prepare_retrieve(key, INSTANCE).success
    assert store.locks
    module.close()
    assert not store.locks
