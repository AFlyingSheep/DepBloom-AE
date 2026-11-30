import collections
import bisect
import math
import re
import time
from typing import Callable, Iterable, Iterator, List, Optional, Sequence, Union

import numpy as np
import pandas as pd
import torch
import torch.distributed
# from torch._six import string_classes
string_classes = str
from torch.utils.data import BatchSampler, Dataset, Sampler

from gnnflow.utils import DstRandEdgeSampler, RandEdgeSampler, local_rank

class DistributedBatchSampler(BatchSampler):
    """
    Distributed batch sampler.
    """

    def __init__(self, sampler: Union[Sampler[int], Iterable[int]],
                 batch_size: int, drop_last: bool,
                 rank: int, world_size: int,
                 num_chunks: int = 1):
        """
        Args:
            sampler: Base class for all Samplers.
            batch_size: Size of mini-batch.
            drop_last: Set to ``True`` to drop the last incomplete batch, if the
                dataset size is not divisible by the batch size. If ``False`` and
                the size of dataset is not divisible by the batch size, then the
                last batch will be smaller.
            rank: The rank of the current process.
            world_size: The number of processes.
            num_chunks: Number of chunks to split the batch into.
        """
        super(DistributedBatchSampler, self).__init__(sampler, batch_size,
                                                      drop_last)
        self.rank = rank
        self.world_size = world_size
        self.local_rank = local_rank()
        self.device = torch.device('cuda', self.local_rank)
        assert 0 < num_chunks < batch_size, "num_chunks must be in (0, batch_size)"

        self.num_chunks = num_chunks
        self.chunk_size = batch_size // num_chunks
        self.random_size = batch_size

    def __iter__(self) -> Iterator[List[int]]:
        batch = []
        for idx in self.sampler:
            # if idx % self.world_size != self.rank:
            if (idx // self.batch_size)%self.world_size != self.rank:
                continue
            batch.append(idx)
            if len(batch) == self.batch_size:
                yield batch
                batch = []
        if len(batch) > 0 and not self.drop_last:
            yield batch

    def global_num_batches(self) -> int:
        if self.drop_last:
            return len(self.sampler) // self.batch_size
        return math.ceil(len(self.sampler) / self.batch_size)

    def __len__(self) -> int:
        total_batches = self.global_num_batches()
        if self.rank >= total_batches:
            return 0
        return (
            (total_batches - 1 - self.rank) // self.world_size
        ) + 1


class SubChainDistributedBatchSampler(BatchSampler):
    """
    Chain-aware distributed batch sampler.
    """

    def __init__(self, sampler: Union[Sampler[int], Iterable[int]],
                 batch_size: int, drop_last: bool,
                 rank: int, world_size: int,
                 chain_num: int,
                 sync_round: int = 1,
                 num_chunks: int = 1):
        super(SubChainDistributedBatchSampler, self).__init__(sampler, batch_size,
                                                              drop_last)
        self.rank = rank
        self.world_size = world_size
        self.local_rank = local_rank()
        self.device = torch.device('cuda', self.local_rank)
        assert 0 < num_chunks < batch_size, "num_chunks must be in (0, batch_size)"

        self.num_chunks = num_chunks
        self.chunk_size = batch_size // num_chunks
        self.random_size = batch_size
        self.chain_num = chain_num
        self.sync_round = sync_round
        if self.world_size % self.chain_num != 0:
            raise ValueError("world_size must be divisible by chain_num")
        self._load_window_metadata()
        self.precompute = True
        if self.precompute:
            self._cached_batches = list(self._iter_events())

    def _load_window_metadata(self):
        self.window_batch_counts = list(getattr(self.sampler, "window_batch_counts", []) or [])
        self.chain_window_batch_counts = list(
            getattr(self.sampler, "chain_window_batch_counts", []) or []
        )
        self.rank_window_batch_counts = list(
            getattr(self.sampler, "rank_window_batch_counts", []) or []
        )
        self._rank_window_ends = []
        total = 0
        for count in self.rank_window_batch_counts:
            total += count
            self._rank_window_ends.append(total)

    def get_window_position(self, local_batch_idx: int) -> tuple:
        if local_batch_idx < 0:
            raise ValueError("local_batch_idx must be non-negative")
        if self._rank_window_ends:
            window_idx = bisect.bisect_right(self._rank_window_ends, local_batch_idx)
            if window_idx >= len(self._rank_window_ends):
                raise IndexError("local_batch_idx out of range")
            start = 0 if window_idx == 0 else self._rank_window_ends[window_idx - 1]
            end = self._rank_window_ends[window_idx]
            return local_batch_idx == start, (local_batch_idx + 1) == end, window_idx

        window_idx = local_batch_idx // self.sync_round
        offset = local_batch_idx % self.sync_round
        return offset == 0, offset == (self.sync_round - 1), window_idx

    # def __iter__(self) -> Iterator[List[int]]:
    def _iter_events(self) -> Iterator[List[int]]:
        if self.window_batch_counts:
            yield from self._iter_events_dynamic()
            return

        batch = []
        batch_idx = 0
        total_batches = len(self.sampler) // self.batch_size \
            if self.drop_last else (len(self.sampler) + self.batch_size - 1) // self.batch_size
        sub_batches_num = math.ceil(total_batches / (self.sync_round * self.world_size))

        per_chain = self.world_size // self.chain_num
        chain_id = self.rank // per_chain
        local_rank = self.rank % per_chain
        chain_block = per_chain * self.sync_round
        
        # 最后一个 sub-batch 的起始 batch idx
        last_sub_batch_start = int((sub_batches_num - 1) * \
                                   (self.sync_round * self.world_size / self.chain_num))  * self.chain_num 

        last_sub_batch_length = total_batches - last_sub_batch_start  # 最后一个 sub-batch 每个的 batch 数量
        last_sub_chain_length = last_sub_batch_length // self.chain_num
        into_last_sub_batch = False

        for idx in self.sampler:
            batch.append(idx)
            if len(batch) == self.batch_size:
                if batch_idx >= last_sub_batch_start:
                    into_last_sub_batch = True
                chain_of_batch = ((batch_idx - last_sub_batch_start)) // last_sub_chain_length \
                    if into_last_sub_batch else (batch_idx % (chain_block * self.chain_num)) // chain_block
                if chain_of_batch == chain_id:
                    # print(batch_idx, into_last_sub_batch)
                    if not into_last_sub_batch:
                        if (batch_idx % chain_block) % per_chain == local_rank:
                            yield batch
                    else:
                        # TODO： 需要获取当前 last chain 的长度
                        if ((batch_idx - last_sub_batch_start) % last_sub_chain_length) % per_chain == local_rank:
                            yield batch
                    # if \
                    #     ((not into_last_sub_batch) and (batch_idx % chain_block) % per_chain == local_rank) or \
                    #     (into_last_sub_batch and (batch_idx - last_sub_batch_start) % last_sub_chain_length == local_rank):
                    # yield batch
                batch = []
                batch_idx += 1
        # haha
        if len(batch) > 0 and not self.drop_last:
            # chain_of_batch = (batch_idx // chain_block) % self.chain_num
            # if chain_of_batch == chain_id:
            #     if (batch_idx % chain_block) % per_chain == local_rank:
            #         yield batch
            chain_of_batch = ((batch_idx - last_sub_batch_start)) // last_sub_chain_length \
                    if into_last_sub_batch else (batch_idx % (chain_block * self.chain_num)) // chain_block
            if chain_of_batch == chain_id:
                if not into_last_sub_batch:
                    if (batch_idx % chain_block) % per_chain == local_rank:
                        yield batch
                else:
                    # TODO： 需要获取当前 last chain 的长度
                    if ((batch_idx - last_sub_batch_start) % last_sub_chain_length) % per_chain == local_rank:
                        yield batch

    def _iter_events_dynamic(self) -> Iterator[List[int]]:
        batch = []
        batch_idx = 0
        per_chain = self.world_size // self.chain_num
        chain_id = self.rank // per_chain
        local_rank = self.rank % per_chain
        window_idx = 0
        window_start = 0

        for idx in self.sampler:
            batch.append(idx)
            if len(batch) != self.batch_size:
                continue

            while (
                window_idx < len(self.window_batch_counts)
                and batch_idx >= window_start + self.window_batch_counts[window_idx]
            ):
                window_start += self.window_batch_counts[window_idx]
                window_idx += 1

            if window_idx >= len(self.window_batch_counts):
                break

            offset = batch_idx - window_start
            chain_batches = self.chain_window_batch_counts[window_idx]
            chain_of_batch = offset // chain_batches
            pos_in_chain = offset % chain_batches
            if chain_of_batch == chain_id and (pos_in_chain % per_chain) == local_rank:
                yield batch

            batch = []
            batch_idx += 1

        if len(batch) > 0 and not self.drop_last:
            while (
                window_idx < len(self.window_batch_counts)
                and batch_idx >= window_start + self.window_batch_counts[window_idx]
            ):
                window_start += self.window_batch_counts[window_idx]
                window_idx += 1
            if window_idx < len(self.window_batch_counts):
                offset = batch_idx - window_start
                chain_batches = self.chain_window_batch_counts[window_idx]
                chain_of_batch = offset // chain_batches
                pos_in_chain = offset % chain_batches
                if chain_of_batch == chain_id and (pos_in_chain % per_chain) == local_rank:
                    yield batch
        
    def __iter__(self) -> Iterator[List[int]]:
        if self.precompute:
            for b in self._cached_batches:
                yield b
        else:
            for b in self._iter_events():
                yield b

    def __len__(self) -> int:
        return len(self._cached_batches)


class SubChainOverlapBatchSampler(BatchSampler):
    """
    Chain-aware sampler for overlap: yields all batches in the chain, in order.
    """

    def __init__(self, sampler: Union[Sampler[int], Iterable[int]],
                 batch_size: int, drop_last: bool,
                 rank: int, world_size: int,
                 chain_num: int,
                 sync_round: int = 1):
        super(SubChainOverlapBatchSampler, self).__init__(sampler, batch_size,
                                                          drop_last)
        self.rank = rank
        self.world_size = world_size
        self.chain_num = chain_num
        self.sync_round = sync_round
        if self.world_size % self.chain_num != 0:
            raise ValueError("world_size must be divisible by chain_num")
        self.window_batch_counts = list(getattr(self.sampler, "window_batch_counts", []) or [])
        self.chain_window_batch_counts = list(
            getattr(self.sampler, "chain_window_batch_counts", []) or []
        )

    # 需要返回当前 rank 所属的 chain 的每一个 batch idx
    # 但是要注意最后一个 sub-batch，是可能不足一整个的，因此特殊处理
    def __iter__(self) -> Iterator[List[int]]:
        if self.window_batch_counts:
            yield from self._iter_events_dynamic()
            return

        batch = []
        batch_idx = 0
        total_batches = len(self.sampler) // self.batch_size \
            if self.drop_last else (len(self.sampler) + self.batch_size - 1) // self.batch_size
        sub_batches_num = math.ceil(total_batches / (self.sync_round * self.world_size))
        
        per_chain = self.world_size // self.chain_num # 每个 chain 包含多少个 rank
        chain_id = self.rank // per_chain # 当前 rank 属于哪个 chain
        chain_block = per_chain * self.sync_round # 每个 chain 包含多少个 batch
        
        # 最后一个 sub-batch 的起始 batch idx
        last_sub_batch_start = int((sub_batches_num - 1) * \
                                   (self.sync_round * self.world_size / self.chain_num)) * self.chain_num

        last_sub_batch_length = total_batches - last_sub_batch_start  # 最后一个 sub-batch 每个的 batch 数量
        last_sub_chain_length = last_sub_batch_length // self.chain_num # TODO: 这个可能不一样
        into_last_sub_batch = False

        for idx in self.sampler:
            batch.append(idx)
            if len(batch) == self.batch_size:
                if batch_idx >= last_sub_batch_start:
                    into_last_sub_batch = True
                # if batch_idx == 25:
                #     haha
                chain_of_batch = ((batch_idx - last_sub_batch_start)) // last_sub_chain_length \
                    if into_last_sub_batch else (batch_idx % (chain_block * self.chain_num)) // chain_block
                if chain_of_batch == chain_id:
                    yield batch
                batch = []
                batch_idx += 1
        # haha
        # TODO： 需要 check 最后一个 sub-batch 的长度是否足够一个 batch
        # if len(batch) > 0 and not self.drop_last:
        #     chain_of_batch = (batch_idx // chain_block) % self.chain_num
        #     if chain_of_batch == chain_id:
        #         yield batch
        if len(batch) > 0 and not self.drop_last:
            # chain_of_batch = (batch_idx // chain_block) % self.chain_num
            # if chain_of_batch == chain_id:
            #     if (batch_idx % chain_block) % per_chain == local_rank:
            #         yield batch
            chain_of_batch = ((batch_idx - last_sub_batch_start)) // last_sub_chain_length \
                    if into_last_sub_batch else (batch_idx % (chain_block * self.chain_num)) // chain_block
            if chain_of_batch == chain_id:
                yield batch

    def _iter_events_dynamic(self) -> Iterator[List[int]]:
        batch = []
        batch_idx = 0
        per_chain = self.world_size // self.chain_num
        chain_id = self.rank // per_chain
        window_idx = 0
        window_start = 0

        for idx in self.sampler:
            batch.append(idx)
            if len(batch) != self.batch_size:
                continue

            while (
                window_idx < len(self.window_batch_counts)
                and batch_idx >= window_start + self.window_batch_counts[window_idx]
            ):
                window_start += self.window_batch_counts[window_idx]
                window_idx += 1

            if window_idx >= len(self.window_batch_counts):
                break

            offset = batch_idx - window_start
            chain_batches = self.chain_window_batch_counts[window_idx]
            chain_of_batch = offset // chain_batches
            if chain_of_batch == chain_id:
                yield batch

            batch = []
            batch_idx += 1

        if len(batch) > 0 and not self.drop_last:
            while (
                window_idx < len(self.window_batch_counts)
                and batch_idx >= window_start + self.window_batch_counts[window_idx]
            ):
                window_start += self.window_batch_counts[window_idx]
                window_idx += 1
            if window_idx < len(self.window_batch_counts):
                offset = batch_idx - window_start
                chain_batches = self.chain_window_batch_counts[window_idx]
                chain_of_batch = offset // chain_batches
                if chain_of_batch == chain_id:
                    yield batch

class InnerReorderStrategy:
    """
    Strategy interface for event-level reordering.
    """

    def set_epoch(self, epoch: int):
        pass

    def reorder_events(
        self,
        window_events: List[int],
        batch_size: int,
        epoch: int,
        rank: int,
        world_size: int,
        inner_window: int,
    ) -> List[List[int]]:
        if batch_size is None or batch_size <= 0:
            return [window_events]
        return [window_events[i:i + batch_size] for i in range(0, len(window_events), batch_size)]


class WindowSplitStrategy:
    """
    Strategy interface for deciding when to flush a reorder window.
    """

    def reset(self):
        pass

    def observe_event(self, idx: int):
        pass

    def should_emit_window(
        self,
        num_events: int,
        batch_size: int,
        num_batches: int,
        world_size: int,
        sub_chain_num: int,
    ) -> bool:
        return False


class FixedWindowSplitStrategy(WindowSplitStrategy):
    """
    Flush after a fixed number of batches.
    """

    def __init__(self, window_batches: int):
        self.window_batches = int(window_batches)

    def should_emit_window(
        self,
        num_events: int,
        batch_size: int,
        num_batches: int,
        world_size: int,
        sub_chain_num: int,
    ) -> bool:
        return num_batches >= self.window_batches


class GreedyTopNWindowSplitStrategy(WindowSplitStrategy):
    """
    Grow the window batch by batch and flush when the cumulative count of the
    top-k most frequent nodes reaches the threshold.

    Cuts only happen on world-size batch boundaries so every emitted window can
    still be evenly distributed across all ranks.
    """

    def __init__(
        self,
        idx_to_nodes: Callable[[int], np.ndarray],
        top_k: int,
        threshold: int,
    ):
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        if threshold <= 0:
            raise ValueError("threshold must be positive")
        self.idx_to_nodes = idx_to_nodes
        self.top_k = int(top_k)
        self.threshold = int(threshold)
        self.reset()

    def reset(self):
        self.node_counts = collections.Counter()

    def observe_event(self, idx: int):
        nodes = self.idx_to_nodes(idx)
        if nodes is None:
            return
        for node_id in np.asarray(nodes).reshape(-1):
            self.node_counts[int(node_id)] += 1

    def _topk_count_sum(self) -> int:
        if not self.node_counts:
            return 0
        return int(sum(cnt for _, cnt in self.node_counts.most_common(self.top_k)))

    def should_emit_window(
        self,
        num_events: int,
        batch_size: int,
        num_batches: int,
        world_size: int,
        sub_chain_num: int,
    ) -> bool:
        if batch_size <= 0 or num_batches <= 0:
            return False
        if num_batches < world_size or (num_batches % world_size) != 0:
            return False
        return self._topk_count_sum() >= self.threshold


class GreedyLowDegreeSpreadStrategy(InnerReorderStrategy):
    """
    Greedy strategy: spread low-degree nodes across different batches.
    """

    def __init__(
        self,
        node_degrees: Union[Sequence[int], np.ndarray, dict],
        idx_to_nodes: Callable[[int], np.ndarray],
        score: str = "inv_mean",
        eps: float = 1e-6,
    ):
        self.node_degrees = node_degrees
        self.idx_to_nodes = idx_to_nodes
        self.score = score
        self.eps = eps

    def _get_degree(self, node_id: int) -> float:
        if isinstance(self.node_degrees, dict):
            return float(self.node_degrees.get(int(node_id), 0.0))
        return float(self.node_degrees[int(node_id)])

    def _score_idx(self, idx: int) -> float:
        nodes = self.idx_to_nodes(idx)
        if nodes is None:
            return 0.0
        nodes = np.asarray(nodes).reshape(-1)
        if nodes.size == 0:
            return 0.0
        if isinstance(self.node_degrees, dict):
            degs = np.array([self._get_degree(n) for n in nodes], dtype=np.float32)
        else:
            degs = np.asarray(self.node_degrees, dtype=np.float32)[nodes]
        if self.score == "min":
            base = np.min(degs)
        elif self.score == "mean":
            base = np.mean(degs)
        else:
            base = np.mean(degs)
            base = 1.0 / (base + self.eps)
        return float(base)

    def reorder_events(
        self,
        window_events: List[int],
        batch_size: int,
        epoch: int,
        rank: int,
        world_size: int,
        inner_window: int,
    ) -> List[List[int]]:
        if not window_events:
            return [window_events]
        if batch_size is None or batch_size <= 0:
            return [window_events]

        total = len(window_events)
        num_batches = int(math.ceil(total / batch_size))
        target_sizes = [batch_size] * num_batches
        tail = total - batch_size * (num_batches - 1)
        target_sizes[-1] = tail

        items = [(idx, pos) for pos, idx in enumerate(window_events)]
        items.sort(key=lambda x: self._score_idx(x[0]), reverse=True)

        new_batches = [[] for _ in range(num_batches)]
        fills = [0 for _ in range(num_batches)]
        for idx, original_pos in items:
            best_i = None
            best_ratio = None
            for i, target in enumerate(target_sizes):
                if fills[i] >= target:
                    continue
                ratio = fills[i] / max(1, target)
                if best_ratio is None or ratio < best_ratio:
                    best_ratio = ratio
                    best_i = i
            if best_i is None:
                break
            new_batches[best_i].append((idx, original_pos))
            fills[best_i] += 1

        out = []
        for b in new_batches:
            b.sort(key=lambda x: x[1])
            out.append([idx for idx, _ in b])
        return out


class SequentialBatchAssignStrategy(InnerReorderStrategy):
    """
    Baseline strategy: keep original batch order and assign batches to
    sub-chains in round-robin order.
    """

    def reorder_events(
        self,
        window_events: List[int],
        batch_size: int,
        epoch: int,
        rank: int,
        world_size: int,
        inner_window: int,
    ) -> List[List[int]]:
        if not window_events:
            return [window_events]
        if batch_size is None or batch_size <= 0:
            return [window_events]

        total = len(window_events)
        num_batches = int(math.ceil(total / batch_size))
        nparts = max(1, int(inner_window))
        if nparts > num_batches:
            nparts = num_batches

        if num_batches % nparts != 0:
            keep_batches = (num_batches // nparts) * nparts
            keep_events = keep_batches * batch_size
            if keep_events == 0:
                return []
            window_events = window_events[:keep_events]
            total = len(window_events)
            num_batches = keep_batches

        batches = [
            window_events[i:i + batch_size]
            for i in range(0, total, batch_size)
        ]
        chain_batches: List[List[List[int]]] = [[] for _ in range(nparts)]
        for batch_id, batch in enumerate(batches):
            chain_id = batch_id % nparts
            chain_batches[chain_id].append(batch)

        out: List[List[int]] = []
        for batches_in_chain in chain_batches:
            out.extend(batches_in_chain)
        return out


class MetisMinCutStrategy(InnerReorderStrategy):
    """
    Build a subgraph from window events and partition it with METIS.
    Edge weights are based on (global) node degrees.
    """

    def __init__(
        self,
        idx_to_nodes: Callable[[int], np.ndarray],
        node_degrees: Optional[Union[Sequence[int], np.ndarray, dict]] = None,
        assign: str = "src",
        undirected: bool = True,
        edge_weight: str = "sum_degree",
        report_stats: bool = False,
        report_rank: int = 0,
    ):
        self.idx_to_nodes = idx_to_nodes
        self.node_degrees = node_degrees
        self.assign = assign
        self.undirected = undirected
        self.edge_weight = edge_weight
        self.report_stats = report_stats
        self.report_rank = report_rank
        self._window_count = 0
        self._cross_count = 0
        self._interaction_count = 0
        self._no_reorder_overlap_event_count = 0
        self._no_reorder_total_event_count = 0
        self._pre_part_time_sum = 0.0
        self._part_time_sum = 0.0
        self._post_part_time_sum = 0.0
        self._part_total_time_sum = 0.0

    def _build_csr(
        self,
        num_nodes: int,
        edges: List[tuple],
        global_degrees: Optional[Union[Sequence[int], np.ndarray, dict]] = None,
    ) -> tuple[List[int], List[int], List[int]]:
        if global_degrees is None:
            deg = [0] * num_nodes
            for u, v in edges:
                if u == v:
                    continue
                deg[u] += 1
                deg[v] += 1
        else:
            if isinstance(global_degrees, dict):
                deg = [float(global_degrees.get(i, 0.0)) for i in range(num_nodes)]
            else:
                arr = np.asarray(global_degrees, dtype=np.float32)
                deg = [float(arr[i]) for i in range(num_nodes)]

        weights: List[dict] = [dict() for _ in range(num_nodes)]
        for u, v in edges:
            if u == v:
                continue
            if self.edge_weight == "max_degree":
                w = max(deg[u], deg[v])
            elif self.edge_weight == "min_degree":
                w = min(deg[u], deg[v])
            else:
                w = deg[u] + deg[v]
            weights[u][v] = weights[u].get(v, 0) + w
            if self.undirected:
                weights[v][u] = weights[v].get(u, 0) + w

        xadj: List[int] = [0]
        adjncy: List[int] = []
        eweights: List[int] = []
        for u in range(num_nodes):
            for v, w in weights[u].items():
                adjncy.append(int(v))
                eweights.append(int(w))
            xadj.append(len(adjncy))
        return xadj, adjncy, eweights

    def reorder_events(
        self,
        window_events: List[int],
        batch_size: int,
        epoch: int,
        rank: int,
        world_size: int,
        inner_window: int,
    ) -> List[List[int]]:
        if not window_events:
            return [window_events]
        if batch_size is None or batch_size <= 0:
            return [window_events]
        window_start_time = time.perf_counter()

        total = len(window_events)
        num_batches = int(math.ceil(total / batch_size))
        target_sizes = [batch_size] * num_batches
        tail = total - batch_size * (num_batches - 1)
        target_sizes[-1] = tail

        edges = []
        node_ids = []
        event_nodes = []
        for idx in window_events:
            nodes = np.asarray(self.idx_to_nodes(idx)).reshape(-1)
            if nodes.size < 2:
                event_nodes.append(nodes)
                continue
            src, dst = int(nodes[0]), int(nodes[1])
            node_ids.extend([src, dst])
            edges.append((src, dst))
            event_nodes.append(np.array([src, dst], dtype=np.int64))

        if len(node_ids) == 0 or num_batches == 1:
            return [window_events[i:i + batch_size] for i in range(0, len(window_events), batch_size)]

        uniq = np.unique(np.array(node_ids, dtype=np.int64))
        id_map = {int(n): i for i, n in enumerate(uniq)}
        mapped_edges = [(id_map[u], id_map[v]) for u, v in edges]

        try:
            import pymetis
        except Exception:
            return [window_events[i:i + batch_size] for i in range(0, len(window_events), batch_size)]

        # Partition count equals sub-chain num (inner_window)
        nparts = max(1, int(inner_window))
        if nparts > num_batches:
            nparts = num_batches
        # Ensure equal batches per chain: drop tail if needed
        if num_batches % nparts != 0:
            keep_batches = (num_batches // nparts) * nparts
            keep_events = keep_batches * batch_size
            if keep_events == 0:
                return []
            window_events = window_events[:keep_events]
            total = len(window_events)
            num_batches = keep_batches
            target_sizes = [batch_size] * num_batches
            tail = total - batch_size * (num_batches - 1)
            target_sizes[-1] = tail

        xadj, adjncy, eweights = self._build_csr(len(uniq), mapped_edges, global_degrees=self.node_degrees)
        part_start_time = time.perf_counter()
        try:
            _, parts = pymetis.part_graph(
                nparts,
                adjacency=None,
                xadj=xadj,
                adjncy=adjncy,
                eweights=eweights,
            )
        except TypeError:
            _, parts = pymetis.part_graph(
                nparts,
                adjacency=None,
                xadj=xadj,
                adjncy=adjncy,
            )
        part_end_time = time.perf_counter()

        # Cross-chain coupling in this interaction window:
        # an interaction is cross-chain if src/dst are assigned to different parts.
        cross_chain_interactions = 0
        total_interactions = 0
        for pos, _ in enumerate(window_events):
            nodes = event_nodes[pos]
            if nodes is None or nodes.size < 2:
                continue
            src = int(nodes[0])
            dst = int(nodes[1])
            p_src = parts[id_map[src]]
            p_dst = parts[id_map[dst]]
            total_interactions += 1
            if p_src != p_dst:
                cross_chain_interactions += 1

        # Baseline without sub-chain reorder:
        # keep original event order, split by batch, then split batches into chains
        # (same chain batch counts) and measure node overlap across chains.
        chain_batches_baseline = num_batches // nparts
        no_reorder_chain_nodes = [set() for _ in range(nparts)]
        for pos, _ in enumerate(window_events):
            nodes = event_nodes[pos]
            if nodes is None or nodes.size == 0:
                continue
            batch_id = pos // batch_size
            chain_id = min(batch_id // chain_batches_baseline, nparts - 1)
            for nid in np.asarray(nodes).reshape(-1):
                no_reorder_chain_nodes[chain_id].add(int(nid))

        no_reorder_node_chain_freq = {}
        for chain_nodes in no_reorder_chain_nodes:
            for nid in chain_nodes:
                no_reorder_node_chain_freq[nid] = no_reorder_node_chain_freq.get(nid, 0) + 1
        no_reorder_overlap_nodes = {
            nid for nid, cnt in no_reorder_node_chain_freq.items() if cnt > 1
        }
        no_reorder_overlap_events = 0
        no_reorder_total_events = 0
        for pos, _ in enumerate(window_events):
            nodes = event_nodes[pos]
            if nodes is None or nodes.size < 2:
                continue
            no_reorder_total_events += 1
            hit = False
            for nid in np.asarray(nodes).reshape(-1):
                if int(nid) in no_reorder_overlap_nodes:
                    hit = True
                    break
            if hit:
                no_reorder_overlap_events += 1

        no_reorder_overlap_node_count = sum(
            1 for cnt in no_reorder_node_chain_freq.values() if cnt > 1
        )

        # Assign events to partitions (by src/dst/majority)
        part_events: List[List[tuple]] = [[] for _ in range(nparts)]
        for pos, idx in enumerate(window_events):
            nodes = event_nodes[pos]
            if nodes is None or nodes.size == 0:
                target = 0
            else:
                src = int(nodes[0])
                target = parts[id_map[src]]
                if self.assign == "dst" and nodes.size > 1:
                    dst = int(nodes[1])
                    target = parts[id_map[dst]]
                elif self.assign == "majority" and nodes.size > 1:
                    dst = int(nodes[1])
                    p_src = parts[id_map[src]]
                    p_dst = parts[id_map[dst]]
                    target = p_src if p_src == p_dst else p_src
            part_events[target].append((idx, pos))

        # Build batches per chain, preserving strict time order within each chain
        chain_batches = num_batches // nparts
        chain_outputs: List[List[List[tuple]]] = [
            [[] for _ in range(chain_batches)] for _ in range(nparts)
        ]
        chain_ptr = [0 for _ in range(nparts)]

        def try_place(chain_id: int, item: tuple) -> bool:
            while chain_id < nparts and chain_ptr[chain_id] < chain_batches:
                if len(chain_outputs[chain_id][chain_ptr[chain_id]]) < batch_size:
                    chain_outputs[chain_id][chain_ptr[chain_id]].append(item)
                    if len(chain_outputs[chain_id][chain_ptr[chain_id]]) >= batch_size:
                        chain_ptr[chain_id] += 1
                    return True
                chain_ptr[chain_id] += 1
            return False

        # Iterate events in original order; assign to preferred chain, else fallback
        for pos, idx in enumerate(window_events):
            # locate preferred chain for this event
            nodes = event_nodes[pos]
            if nodes is None or nodes.size == 0:
                preferred = 0
            else:
                src = int(nodes[0])
                preferred = parts[id_map[src]]
                if self.assign == "dst" and nodes.size > 1:
                    dst = int(nodes[1])
                    preferred = parts[id_map[dst]]
                elif self.assign == "majority" and nodes.size > 1:
                    dst = int(nodes[1])
                    p_src = parts[id_map[src]]
                    p_dst = parts[id_map[dst]]
                    preferred = p_src if p_src == p_dst else p_src

            if not try_place(preferred, (idx, pos)):
                for c in range(nparts):
                    if try_place(c, (idx, pos)):
                        break
        # Emit batches in chain order; within each batch preserve original order
        out: List[List[int]] = []
        for c in range(nparts):
            for b in chain_outputs[c]:
                out.append([idx for idx, _ in b])

        if self.report_stats and rank == self.report_rank:
            self._window_count += 1
            self._cross_count += cross_chain_interactions
            self._interaction_count += total_interactions
            self._no_reorder_overlap_event_count += no_reorder_overlap_events
            self._no_reorder_total_event_count += no_reorder_total_events

            pre_part_time = part_start_time - window_start_time
            part_time = part_end_time - part_start_time
            post_part_time = time.perf_counter() - part_end_time
            part_total_time = pre_part_time + part_time + post_part_time

            self._pre_part_time_sum += pre_part_time
            self._part_time_sum += part_time
            self._post_part_time_sum += post_part_time
            self._part_total_time_sum += part_total_time

            window_ratio = (
                float(cross_chain_interactions) / float(total_interactions)
                if total_interactions > 0
                else 0.0
            )
            accum_ratio = (
                float(self._cross_count) / float(self._interaction_count)
                if self._interaction_count > 0
                else 0.0
            )
            no_reorder_event_ratio = (
                float(no_reorder_overlap_events) / float(no_reorder_total_events)
                if no_reorder_total_events > 0
                else 0.0
            )
            no_reorder_event_ratio_running = (
                float(self._no_reorder_overlap_event_count) / float(self._no_reorder_total_event_count)
                if self._no_reorder_total_event_count > 0
                else 0.0
            )
            print(
                "[MetisMinCutStrategy] "
                f"window={self._window_count} "
                f"cross_chain={cross_chain_interactions}/{total_interactions} "
                f"ratio={window_ratio:.6f} "
                f"running={self._cross_count}/{self._interaction_count} "
                f"running_ratio={accum_ratio:.6f}"
            )
            # print(
            #     "[NoReorderChainNodeOverlap] "
            #     f"window={self._window_count} "
            #     f"overlap_nodes={no_reorder_overlap_node_count} "
            #     f"events={no_reorder_overlap_events}/{no_reorder_total_events} "
            #     f"event_ratio={no_reorder_event_ratio:.6f} "
            #     f"running_events={self._no_reorder_overlap_event_count}/{self._no_reorder_total_event_count} "
            #     f"running_event_ratio={no_reorder_event_ratio_running:.6f}"
            # )
            print(
                "[MetisPartTiming] "
                f"window={self._window_count} "
                f"pre_part={pre_part_time:.6f}s "
                f"part={part_time:.6f}s "
                f"post_part={post_part_time:.6f}s "
                f"window_total={part_total_time:.6f}s "
                f"running_pre_part={self._pre_part_time_sum:.6f}s "
                f"running_part={self._part_time_sum:.6f}s "
                f"running_post_part={self._post_part_time_sum:.6f}s "
                f"running_total={self._part_total_time_sum:.6f}s"
            )
        return out


class SubChainReorderSampler(Sampler[int]):
    """
    Reorder events before DistributedBatchSampler.
    Window boundaries can be fixed or decided dynamically by a window split
    strategy. Inside each window, events are reordered before being emitted.
    """

    def __init__(
        self,
        base_sampler: Sampler[int],
        batch_size: int,
        world_size: int,
        sub_chain_num: int,
        sync_round: int,
        strategy: InnerReorderStrategy,
        window_strategy: Optional[WindowSplitStrategy] = None,
        precompute: bool = False,
        rank: int = 0,
    ):
        self.base_sampler = base_sampler
        self.batch_size = batch_size
        self.world_size = world_size
        self.sub_chain_num = sub_chain_num
        self.sync_round = sync_round
        self.strategy = strategy
        self.window_strategy = window_strategy
        self.precompute = precompute
        self.rank = rank
        self._cached_events: Optional[List[int]] = None

        if self.world_size % self.sub_chain_num != 0:
            raise ValueError("world_size must be divisible by sub_chain_num")

        self.chain_world_size = self.world_size // self.sub_chain_num
        self.window_batches = self.sub_chain_num * self.chain_world_size * self.sync_round
        self.window_events = self.window_batches * self.batch_size
        if self.window_strategy is None:
            self.window_strategy = FixedWindowSplitStrategy(self.window_batches)
        self.window_event_counts: List[int] = []
        self.window_batch_counts: List[int] = []
        self.chain_window_batch_counts: List[int] = []
        self.rank_window_batch_counts: List[int] = []
        if self.precompute:
            self._cached_events = list(self._iter_events())

    def _reset_window_metadata(self):
        self.window_event_counts = []
        self.window_batch_counts = []
        self.chain_window_batch_counts = []
        self.rank_window_batch_counts = []

    def _record_window(self, kept_event_count: int, kept_batch_count: int):
        self.window_event_counts.append(kept_event_count)
        self.window_batch_counts.append(kept_batch_count)
        self.chain_window_batch_counts.append(kept_batch_count // self.sub_chain_num)
        self.rank_window_batch_counts.append(kept_batch_count // self.world_size)

    def _emit_window(self, window_events: List[int]) -> Iterator[int]:
        if not window_events:
            return
        batches = self.strategy.reorder_events(
            window_events,
            self.batch_size,
            epoch=0,
            rank=self.rank,
            world_size=self.world_size,
            inner_window=self.sub_chain_num,
        )
        if batches and len(batches[-1]) < self.batch_size:
            batches = batches[:-1]

        keep_batches = (len(batches) // self.world_size) * self.world_size
        if keep_batches == 0:
            return

        batches = batches[:keep_batches]
        kept_event_count = sum(len(batch) for batch in batches)
        self._record_window(kept_event_count, keep_batches)

        chain_batches = keep_batches // self.sub_chain_num
        for c in range(self.sub_chain_num):
            start = c * chain_batches
            end = start + chain_batches
            for batch in batches[start:end]:
                for event_idx in batch:
                    yield event_idx

    # 返回的是 
    # subbatch 0: chain 0 的每个 batch idx -> chain 1 的每个 batch idx
    # subbatch 1: chain 0 的每个 batch idx -> chain 1 的每个 batch idx
    # ...
    def _iter_events(self) -> Iterator[int]:
        self._reset_window_metadata()
        self.window_strategy.reset()
        buf: List[int] = []
        for idx in self.base_sampler:
            buf.append(idx)
            self.window_strategy.observe_event(idx)
            if (len(buf) % self.batch_size) == 0:
                num_batches = len(buf) // self.batch_size
                if self.window_strategy.should_emit_window(
                    len(buf),
                    self.batch_size,
                    num_batches,
                    self.world_size,
                    self.sub_chain_num,
                ):
                    for event_idx in self._emit_window(buf):
                        yield event_idx
                    buf = []
                    self.window_strategy.reset()

        if buf:
            for event_idx in self._emit_window(buf):
                yield event_idx
        # haha
                    

    def __iter__(self) -> Iterator[int]:
        if self.precompute:
            for e in self._cached_events:
                yield e
            return
        for e in self._iter_events():
            yield e

    def __len__(self) -> int:
        if self._cached_events is None:
            return len(self.base_sampler)
        return len(self._cached_events)
