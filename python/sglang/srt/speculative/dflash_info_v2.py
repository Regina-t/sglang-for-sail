"""DFLASH spec-v2 overlap scheduling data structures."""

import contextlib
import functools
import logging
from dataclasses import dataclass
from typing import List, Optional

import torch

from sglang.srt.environ import envs
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.mem_cache.allocation import alloc_for_spec_decode
from sglang.srt.mem_cache.allocation_sizing import (
    decode_alloc_targets,
    get_decode_ahead,
    spec_decode_headroom_pages,
)
from sglang.srt.mem_cache.capacity import tokens_fit
from sglang.srt.speculative.spec_info import SpecInput, SpecInputType
from sglang.srt.utils.device import is_pin_memory_available

logger = logging.getLogger(__name__)

_OVERLAP_PLAN_STREAMS: dict[str, torch.cuda.Stream] = {}


def _get_overlap_plan_stream(
    device: torch.device | str,
) -> tuple[Optional[torch.cuda.Stream], contextlib.AbstractContextManager]:
    """Return an optional plan stream/context for overlap scheduling prep kernels."""
    if not envs.SGLANG_ENABLE_OVERLAP_PLAN_STREAM.get():
        return None, contextlib.nullcontext()

    device_str = str(device)
    stream = _OVERLAP_PLAN_STREAMS.get(device_str)
    if stream is None:
        stream = torch.get_device_module(device_str).Stream()
        _OVERLAP_PLAN_STREAMS[device_str] = stream
    return stream, torch.get_device_module(device_str).stream(stream)


@functools.cache
def _prealloc_pages(hisparse: bool) -> int:
    pages = spec_decode_headroom_pages()
    if pages == 0:
        return 0
    if hisparse:
        if envs.SGLANG_OPT_SPEC_DECODE_HEADROOM_PAGES.is_set():
            logger.warning(
                "SGLANG_OPT_SPEC_DECODE_HEADROOM_PAGES is ignored under HiSparse."
            )
        return 0
    return pages


def _add_prealloc_pages(
    batch: ScheduleBatch,
    nxt_kv_lens: List[int],
    num_needed_tokens: int,
) -> tuple[List[int], int]:
    """On a step that allocates anyway, extend every request to the configured
    pages beyond its page-aligned need in the same allocation."""
    page_size = batch.token_to_kv_pool_allocator.page_size
    if num_needed_tokens == 0 or page_size == 1:
        return nxt_kv_lens, num_needed_tokens
    pages = _prealloc_pages(batch.hisparse_coordinator is not None)
    if pages == 0:
        return nxt_kv_lens, num_needed_tokens
    row_cap = batch.req_to_token_pool.row_width // page_size * page_size
    ahead = get_decode_ahead()
    lens = list(nxt_kv_lens)
    extra = 0
    for i, req in enumerate(batch.reqs):
        need = req.kv.kv_committed_len + ahead
        target = min(
            row_cap,
            (need + page_size - 1) // page_size * page_size + pages * page_size,
        )
        if target > lens[i]:
            extra += target - lens[i]
            lens[i] = target
    if extra == 0:
        return nxt_kv_lens, num_needed_tokens
    # Paged extend evicts up to needed + bs pages; stay clear of that demand.
    if not tokens_fit(
        batch.token_to_kv_pool_allocator,
        num_needed_tokens + len(lens) * page_size + 4 * extra,
    ):
        return nxt_kv_lens, num_needed_tokens
    return lens, num_needed_tokens + extra


_MAX_PREPARE_STAGING_SLOTS = 16


def _normalize_device_key(device: torch.device | str) -> tuple[torch.device, str]:
    dev = torch.device(device)
    if dev.type != "cpu" and dev.index is None:
        mod = torch.get_device_module(dev.type)
        if hasattr(mod, "current_device"):
            dev = torch.device(dev.type, mod.current_device())
    return dev, str(dev)


class _PrepareLengthStagingSlot:
    """Reusable pinned-host and device staging buffers for one overlap step."""

    __slots__ = (
        "device",
        "device_type",
        "pin_memory",
        "cur_kv_lens_cpu_buf",
        "nxt_kv_lens_cpu_buf",
        "cur_kv_lens_gpu_buf",
        "nxt_kv_lens_gpu_buf",
        "ready_event",
    )

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.device_type = device.type
        self.pin_memory = is_pin_memory_available(device)
        self.cur_kv_lens_cpu_buf: Optional[torch.Tensor] = None
        self.nxt_kv_lens_cpu_buf: Optional[torch.Tensor] = None
        self.cur_kv_lens_gpu_buf: Optional[torch.Tensor] = None
        self.nxt_kv_lens_gpu_buf: Optional[torch.Tensor] = None
        self.ready_event = None

    def is_ready(self) -> bool:
        if self.ready_event is None:
            return True
        return bool(self.ready_event.query())

    def wait_ready(self) -> None:
        if self.ready_event is not None:
            self.ready_event.synchronize()

    def ensure_capacity(self, bs: int) -> None:
        def grown_capacity(buf: Optional[torch.Tensor]) -> int:
            current = 0 if buf is None else int(buf.numel())
            return max(bs, 32, current * 2 if current > 0 else 0)

        if self.cur_kv_lens_cpu_buf is None or self.cur_kv_lens_cpu_buf.numel() < bs:
            capacity = grown_capacity(self.cur_kv_lens_cpu_buf)
            self.cur_kv_lens_cpu_buf = torch.empty(
                (capacity,),
                dtype=torch.int32,
                device="cpu",
                pin_memory=self.pin_memory,
            )
            self.nxt_kv_lens_cpu_buf = torch.empty(
                (capacity,),
                dtype=torch.int32,
                device="cpu",
                pin_memory=self.pin_memory,
            )

        if self.cur_kv_lens_gpu_buf is None or self.cur_kv_lens_gpu_buf.numel() < bs:
            capacity = grown_capacity(self.cur_kv_lens_gpu_buf)
            self.cur_kv_lens_gpu_buf = torch.empty(
                (capacity,), dtype=torch.int32, device=self.device
            )
            self.nxt_kv_lens_gpu_buf = torch.empty(
                (capacity,), dtype=torch.int32, device=self.device
            )

    def record_ready(self, stream) -> None:
        if self.device_type == "cpu":
            return
        if self.ready_event is None:
            self.ready_event = torch.get_device_module(self.device_type).Event()
        self.ready_event.record(stream)


class _PrepareLengthStagingPool:
    """Per-device pool of reusable staging slots for DFlashDraftInputV2.

    `make_draft_input_v2` constructs a fresh `DFlashDraftInputV2` every decode
    step, so per-instance buffer fields never hit. Pooling the pinned-host and
    device staging tensors per device avoids per-step host-pin allocation and
    deallocation stalls while guarding async H2D reuse via per-slot events.
    """

    def __init__(
        self,
        device: torch.device,
        max_slots: int = _MAX_PREPARE_STAGING_SLOTS,
    ) -> None:
        self.device = device
        self.max_slots = max_slots
        self.slots: List[_PrepareLengthStagingSlot] = []
        self._next_idx = 0

    def acquire(self, bs: int) -> _PrepareLengthStagingSlot:
        n = len(self.slots)
        for offset in range(n):
            idx = (self._next_idx + offset) % n
            slot = self.slots[idx]
            if slot.is_ready():
                self._next_idx = (idx + 1) % n
                slot.ensure_capacity(bs)
                return slot

        if n < self.max_slots:
            slot = _PrepareLengthStagingSlot(self.device)
            self.slots.append(slot)
            self._next_idx = 0
            slot.ensure_capacity(bs)
            return slot

        slot = self.slots[self._next_idx]
        self._next_idx = (self._next_idx + 1) % n
        slot.wait_ready()
        slot.ensure_capacity(bs)
        return slot


_PREPARE_LENGTH_STAGING_POOLS: dict[str, _PrepareLengthStagingPool] = {}
_EMPTY_INT32_TENSORS: dict[str, torch.Tensor] = {}


def _get_prepare_length_staging_pool(
    device: torch.device | str,
) -> _PrepareLengthStagingPool:
    dev, key = _normalize_device_key(device)
    pool = _PREPARE_LENGTH_STAGING_POOLS.get(key)
    if pool is None:
        pool = _PrepareLengthStagingPool(dev)
        _PREPARE_LENGTH_STAGING_POOLS[key] = pool
    return pool


def _get_empty_int32_tensor(device: torch.device | str) -> torch.Tensor:
    dev, key = _normalize_device_key(device)
    buf = _EMPTY_INT32_TENSORS.get(key)
    if buf is None:
        buf = torch.empty((0,), dtype=torch.int32, device=dev)
        _EMPTY_INT32_TENSORS[key] = buf
    return buf


@dataclass
class DFlashDraftInputV2(SpecInput):
    """Draft-side state carried across overlap iterations (spec-v2)."""

    # Legacy Eagle-shaped fields; DFLASH relays via FutureMap so these are unused.
    topk_p: torch.Tensor
    topk_index: torch.Tensor
    bonus_tokens: torch.Tensor
    new_seq_lens: torch.Tensor
    hidden_states: torch.Tensor
    max_top_k: int = 1
    uniform_top_k_value: Optional[int] = None
    nxt_kv_lens_cpu: Optional[torch.Tensor] = None
    nxt_kv_lens_sum: Optional[int] = None

    # Filled by scheduler after dispatch.
    future_indices: Optional[torch.Tensor] = None

    verify_token_budget: Optional[int] = None

    def __post_init__(self):
        super().__init__(spec_input_type=SpecInputType.DFLASH_DRAFT)
        # Spec v2 draft state itself does not change token accounting.
        self.num_tokens_per_req = 1
        self.num_tokens_for_logprob_per_req = 1

    @classmethod
    def create_idle_input(cls, device: torch.device) -> "DFlashDraftInputV2":
        return cls(
            topk_p=torch.empty((0, 0), device=device, dtype=torch.float32),
            topk_index=torch.empty((0, 0), device=device, dtype=torch.int64),
            bonus_tokens=torch.empty((0,), device=device, dtype=torch.int64),
            new_seq_lens=torch.empty((0,), device=device, dtype=torch.int64),
            hidden_states=torch.empty((0, 0), device=device, dtype=torch.float16),
        )

    def prepare_for_decode(self, batch: ScheduleBatch):
        """Allocate headroom in the shared req_to_token pool for the next DFLASH step.

        DFLASH spec-v2 uses overlap scheduling's "over-allocation" approach: we reserve
        future KV slots ahead of time so the worker can gather `out_cache_loc` directly
        from `req_to_token` without allocator backup/restore. CPU metadata intentionally
        lags by one iteration; keep it separate from the reserved upper bound that backs
        the overallocated mapping.
        """
        bs = batch.batch_size()
        if bs == 0:
            return

        batch.maybe_evict_swa()

        allocated_lens, target_lens, num_new_tokens = decode_alloc_targets(
            batch.reqs, page_size=batch.token_to_kv_pool_allocator.page_size
        )
        target_lens, num_new_tokens = _add_prealloc_pages(
            batch, target_lens, num_new_tokens
        )

        committed_lens = [int(req.kv.kv_committed_len) for req in batch.reqs]
        top_ks = [int(req.sampling_params.top_k) for req in batch.reqs]
        batch_seq_lens_cpu_t = torch.empty((bs,), dtype=torch.int64, device="cpu")
        batch_seq_lens_cpu_t.numpy()[:] = committed_lens
        # Host upper bound of the over-allocated KV lengths (>= committed +
        # decode-ahead): bounds the NPU backend's mirrorless replay
        # page-table copies without a D2H sync, mirroring
        # eagle_utils.eagle_prepare_for_decode. Backend consumers gate on
        # seq_lens_cpu, so leaving this set in mirror mode is a no-op.
        batch.max_seq_len_host = max(allocated_lens)
        committed_seq_lens_sum = sum(committed_lens)
        nxt_kv_lens_sum = sum(target_lens)
        max_top_k = max(top_ks)
        uniform_top_k = top_ks.count(top_ks[0]) == bs
        uniform_top_k_value = top_ks[0]

        self.max_top_k = max(max_top_k, 1)
        self.uniform_top_k_value = uniform_top_k_value if uniform_top_k else None

        if num_new_tokens > 0:
            plan_stream, plan_stream_ctx = _get_overlap_plan_stream(batch.device)
            slot = _get_prepare_length_staging_pool(batch.device).acquire(bs)
            assert slot.cur_kv_lens_cpu_buf is not None
            assert slot.nxt_kv_lens_cpu_buf is not None
            assert slot.cur_kv_lens_gpu_buf is not None
            assert slot.nxt_kv_lens_gpu_buf is not None
            cur_kv_lens_cpu_t = slot.cur_kv_lens_cpu_buf[:bs]
            nxt_kv_lens_cpu_t = slot.nxt_kv_lens_cpu_buf[:bs]
            cur_kv_lens_cpu_t.numpy()[:] = allocated_lens
            nxt_kv_lens_cpu_t.numpy()[:] = target_lens
            # Detach an unpinned CPU copy for self.nxt_kv_lens_cpu so reusing
            # the pinned staging slot on a later step can never alias it.
            nxt_kv_lens_cpu_out = nxt_kv_lens_cpu_t.clone()

            caller_stream = None
            if plan_stream is not None:
                caller_stream = torch.get_device_module(batch.device).current_stream()

            with plan_stream_ctx:
                if plan_stream is not None and caller_stream is not None:
                    # `batch.seq_lens`, `batch.req_pool_indices`, and related tensors may
                    # have just been rebuilt on the scheduler stream by filter/merge ops.
                    # The plan stream must wait for those writes before reading them.
                    plan_stream.wait_stream(caller_stream)

                cur_kv_lens = slot.cur_kv_lens_gpu_buf[:bs]
                nxt_kv_lens = slot.nxt_kv_lens_gpu_buf[:bs]
                cur_kv_lens.copy_(cur_kv_lens_cpu_t, non_blocking=True)
                nxt_kv_lens.copy_(nxt_kv_lens_cpu_t, non_blocking=True)
                try:
                    alloc_for_spec_decode(
                        batch.tree_cache,
                        batch.req_to_token_pool,
                        reqs=batch.reqs,
                        req_pool_indices=batch.req_pool_indices,
                        cur_kv_lens=cur_kv_lens,
                        cur_kv_lens_cpu=cur_kv_lens_cpu_t,
                        nxt_kv_lens=nxt_kv_lens,
                        nxt_kv_lens_cpu=nxt_kv_lens_cpu_t,
                        num_needed_tokens=num_new_tokens,
                        batch=batch,
                    )
                finally:
                    if slot.device_type != "cpu":
                        active_stream = (
                            plan_stream
                            if plan_stream is not None
                            else torch.get_device_module(batch.device).current_stream()
                        )
                        slot.record_ready(active_stream)
            if caller_stream is not None:
                # Enqueue the dependency on the caller's stream, not inside the
                # plan-stream context, so forward work cannot observe partially
                # prepared req_to_token / KV allocation state.
                caller_stream.wait_stream(plan_stream)
        else:
            # Most steps stay within preallocated pages and perform no H2D DMA.
            # When num_new_tokens == 0, allocated_lens == target_lens elementwise.
            nxt_kv_lens_cpu_out = torch.empty((bs,), dtype=torch.int32, device="cpu")
            nxt_kv_lens_cpu_out.numpy()[:] = target_lens
            empty_gpu = _get_empty_int32_tensor(batch.device)
            alloc_for_spec_decode(
                batch.tree_cache,
                batch.req_to_token_pool,
                reqs=batch.reqs,
                req_pool_indices=batch.req_pool_indices,
                cur_kv_lens=empty_gpu,
                cur_kv_lens_cpu=nxt_kv_lens_cpu_out,
                nxt_kv_lens=empty_gpu,
                nxt_kv_lens_cpu=nxt_kv_lens_cpu_out,
                num_needed_tokens=0,
                batch=batch,
            )

        for req in batch.reqs:
            req.decode_batch_idx += 1
        # Seed committed; overlap's resolve overwrites it with the published value.
        batch.seq_lens_cpu = batch_seq_lens_cpu_t
        batch.seq_lens_sum = committed_seq_lens_sum
        self.nxt_kv_lens_cpu = nxt_kv_lens_cpu_out
        self.nxt_kv_lens_sum = nxt_kv_lens_sum

    def filter_batch(
        self,
        new_indices: torch.Tensor,
        new_indices_cpu: Optional[List[int]] = None,
    ):
        if self.nxt_kv_lens_cpu is not None:
            if new_indices_cpu is not None:
                self.nxt_kv_lens_cpu = self.nxt_kv_lens_cpu[new_indices_cpu]
            else:
                self.nxt_kv_lens_cpu = self.nxt_kv_lens_cpu[new_indices.cpu()]
            self.nxt_kv_lens_sum = int(self.nxt_kv_lens_cpu.sum().item())

        if self.future_indices is not None:
            self.future_indices = self.future_indices[new_indices]
            return

        self.topk_p = self.topk_p[new_indices]
        self.topk_index = self.topk_index[new_indices]
        self.bonus_tokens = self.bonus_tokens[new_indices]
        self.new_seq_lens = self.new_seq_lens[new_indices]
        self.hidden_states = self.hidden_states[new_indices]

    def merge_batch(self, spec_info: "DFlashDraftInputV2"):
        if self.nxt_kv_lens_cpu is not None:
            assert spec_info.nxt_kv_lens_cpu is not None
            self.nxt_kv_lens_cpu = torch.cat(
                [self.nxt_kv_lens_cpu, spec_info.nxt_kv_lens_cpu]
            )
            self.nxt_kv_lens_sum = int(self.nxt_kv_lens_cpu.sum().item())
        elif spec_info.nxt_kv_lens_cpu is not None:
            self.nxt_kv_lens_cpu = spec_info.nxt_kv_lens_cpu
            self.nxt_kv_lens_sum = spec_info.nxt_kv_lens_sum

        if self.future_indices is not None:
            assert spec_info.future_indices is not None
            self.future_indices = torch.cat(
                [self.future_indices, spec_info.future_indices]
            )
            return

        self.topk_p = torch.cat([self.topk_p, spec_info.topk_p], dim=0)
        self.topk_index = torch.cat([self.topk_index, spec_info.topk_index], dim=0)
        self.bonus_tokens = torch.cat(
            [self.bonus_tokens, spec_info.bonus_tokens], dim=0
        )
        self.new_seq_lens = torch.cat(
            [self.new_seq_lens, spec_info.new_seq_lens], dim=0
        )
        self.hidden_states = torch.cat(
            [self.hidden_states, spec_info.hidden_states], dim=0
        )
