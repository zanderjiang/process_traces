"""PR 36's BalancedPackedSFTDataLoader made resumable (torchtitan/components/data/pretokenized.py @ cddbec48, not changed).

The packing is deterministic: every rank reads the same seeded stream and runs the same first-fit decreasing, so a rank's
position in it is the number of rows it has taken. The checkpoint stores that count. After a restart the packing worker
repacks and drops that many rows before it serves any, so the run goes on with the rows an uninterrupted run would have
seen. PR 36's loader has an empty state_dict, so it restarts the stream from the beginning.

What changes: the worker starts at the first iteration, not in __init__. The trainer iterates only after the checkpoint
load, so the worker knows how many rows to drop. Packing, rows and collation are PR 36's.
"""

import logging
import multiprocessing as mp
import traceback
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

from torchtitan.components.data.collators import TextCollator, TrainerBatch
from torchtitan.components.data.pretokenized import _BalancedPacker, BalancedPackedSFTDataLoader
from torchtitan.components.data.types import DatasetBuildContext

logger = logging.getLogger(__name__)


def _worker(kwargs: dict, skip: int, queue) -> None:
    try:
        packer = _BalancedPacker(**kwargs)
        for _ in range(skip):
            packer.next()
        while True:
            queue.put(packer.next())
    except Exception:
        queue.put(RuntimeError(f"balanced packing worker failed:\n{traceback.format_exc()}"))


class ResumableBalancedPackedSFTDataLoader(BalancedPackedSFTDataLoader):
    @dataclass(kw_only=True, slots=True)
    class Config(BalancedPackedSFTDataLoader.Config):
        pass

    def __init__(self, config: Config, *, dp_world_size: int, dp_rank: int, max_context_length: int,
                 num_tokens_per_batch: int, **kwargs: Any) -> None:
        import grain.python as grain

        self.max_num_documents = config.max_num_documents
        context = DatasetBuildContext(
            tokenizer=None, max_context_length=max_context_length, num_tokens_per_batch=num_tokens_per_batch,
            read_options=grain.ReadOptions(), max_num_documents=config.max_num_documents,
        )
        self._collate = TextCollator(TextCollator.Config(), context=context)
        self._packer = dict(
            dataset_path=config.dataset_path, split=config.split, seed=config.seed, window_steps=config.window_steps,
            world=dp_world_size, rank=dp_rank, context=context,
        )
        self._world = dp_world_size
        self._rank_id = f"dp_rank_{dp_rank}"
        self._served = 0
        self._proc = None
        self._queue = None

    def __iter__(self) -> Iterator[TrainerBatch]:
        if self._proc is None:
            if self._served:
                logger.info(f"Resuming the packed stream: dropping the first {self._served} rows of this rank")
            ctx = mp.get_context("spawn")
            self._queue = ctx.Queue(maxsize=12)
            self._proc = ctx.Process(target=_worker, args=(self._packer, self._served, self._queue), daemon=True)
            self._proc.start()
        while True:
            item = self._queue.get()
            if isinstance(item, Exception):
                raise item
            self._served += 1
            yield self._collate(item)

    def state_dict(self) -> dict[str, Any]:
        return {"version": 1, "dp_world_size": self._world, self._rank_id: self._served}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        if not state_dict:
            return
        if state_dict.get("dp_world_size") != self._world:
            raise ValueError(f"checkpoint packed for {state_dict.get('dp_world_size')} ranks, this run has {self._world}")
        if self._proc is not None:
            raise RuntimeError("load_state_dict after the packed stream started")
        self._served = int(state_dict[self._rank_id])

    def close(self) -> None:
        if self._proc is not None and self._proc.is_alive():
            self._proc.terminate()
