import logging
from typing import Dict, Optional, Union

import torch
import torch.distributed as dist
import time
import numpy as np
from dgl.heterograph import DGLBlock
from dgl.utils.shared_mem import create_shared_mem_array, get_shared_mem_array
import os
import sys
path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(path)

from gnnflow.distributed.kvstore import KVStoreClient
import gnnflow.utils as utils
from modules import memory_updater
from modules.util import recv, send, recv_req, dist_print
import threading
from torch.cuda import nvtx

def local_rank_to_global(local_rank):
    local_world_size = int(os.environ['LOCAL_WORLD_SIZE'])
    node_rank = int(os.environ['GROUP_RANK'])
    global_rank = node_rank * local_world_size + local_rank
    return global_rank

class Memory:
    """
    Memory module proposed by TGN
    """

    def __init__(self, num_nodes: int, dim_edge: int, dim_memory: int,
                 device: Union[torch.device, str] = 'cpu',
                 shared_memory: bool = False,
                 kvstore_client: Optional[KVStoreClient] = None,
                 use_speculate: bool = False,
                 config_args: Optional[Dict] = None
                 ):
        """
        Args:
            num_nodes: number of nodes in the graph
            dim_edge: dimension of the edge features
            dim_time: dimension of the time encoding
            dim_memory: dimension of the output of the memory
            device: device to store the memory
            shared_memory: whether to store in shared memory (for multi-GPU training)
            kvstore_client: The KVStore_Client for fetching memorys when using partition
        """
        if shared_memory:
            device = 'cpu'

        self.num_nodes = num_nodes
        self.dim_edge = dim_edge
        self.dim_memory = dim_memory
        # raw message: (src_memory, dst_memory, edge_feat)
        self.dim_raw_message = 2 * dim_memory + dim_edge
        self.device = device
        self.args = config_args

        self.kvstore_client = kvstore_client
        self.partition = self.kvstore_client != None
        self.stable_nodes = torch.empty(0, dtype=torch.long)
        self.last_embedding_stable = torch.zeros(num_nodes, dim_memory, dtype=torch.float32)
        
        # print("kvstore_client: ", self.kvstore_client) # It's None

        # if not partition, not need to use kvstore_client
        if not self.partition:
            if shared_memory:
                local_rank = utils.local_rank()
                local_world_size = utils.local_world_size()
                world_size = dist.get_world_size()
                group_rank = os.environ.get("GROUP_RANK", "NA")
                group_rank = int(group_rank) if group_rank != "NA" else "NA"
                is_dist = group_rank != "NA"
            else:
                local_rank = 0
                local_world_size = 1

            # chain-aware shared memory (per-chain)
            chain_id = 0
            chain_world_size = local_world_size
            chain_local_rank = local_rank
            memory_prefix = ""
            if shared_memory and is_dist:
                memory_prefix = f"group{group_rank}_"
            if shared_memory and self.args is not None and getattr(self.args, "sub_chain_num", 1) > 1:
                chain_world_size = getattr(self.args, "chain_world_size", local_world_size)
                chain_local_rank = getattr(self.args, "chain_local_rank", local_rank)
                chain_id = getattr(self.args, "chain_id", 0)
                memory_prefix = memory_prefix + f"chain{chain_id}_"
            
            # if shared_memory and self.args is not None and 

            # memory_str = ['node_memory', 'node_memory_ts',
            #               'mailbox', 'mailbox_ts'] if use_speculate else ['rpc_node_memory', 'rpc_node_memory_ts',
            #               'rpc_mailbox', 'rpc_mailbox_ts']
            memory_str = [memory_prefix + s for s in [
                'node_memory', 'node_memory_ts', 'mailbox', 'mailbox_ts',
                'newest', 'node_memory_reuse', 'epoch',
                'stable_node_num', 'stable_node_idx'
            ]]

            if not shared_memory:
                self.node_memory = torch.zeros(
                    (num_nodes, dim_memory), dtype=torch.float32, device=device)
                self.node_memory_ts = torch.zeros(
                    num_nodes, dtype=torch.float32, device=device)
                self.mailbox = torch.zeros(
                    (num_nodes, self.dim_raw_message),
                    dtype=torch.float32, device=device)
                self.mailbox_ts = torch.zeros(
                    (num_nodes,), dtype=torch.float32, device=device)
            else:
                if chain_local_rank == 0 and not use_speculate:
                    self.node_memory = create_shared_mem_array(
                        memory_str[0], (num_nodes, dim_memory), dtype=torch.float32)
                    self.node_memory_ts = create_shared_mem_array(
                        memory_str[1], (num_nodes,), dtype=torch.float32)
                    self.mailbox = create_shared_mem_array(
                        memory_str[2], (num_nodes, self.dim_raw_message),
                        dtype=torch.float32)
                    self.mailbox_ts = create_shared_mem_array(
                        memory_str[3], (num_nodes,), dtype=torch.float32)
                    # 0: initial; 1: newest updated which never be used; 2: should be reused
                    self.newest = create_shared_mem_array(
                        memory_str[4], (num_nodes,), dtype=torch.int)
                    self.node_memory_reuse = create_shared_mem_array(
                        memory_str[5], (num_nodes, dim_memory), dtype=torch.float32)
                    self.epoch = create_shared_mem_array(
                        memory_str[6], (chain_world_size,), dtype=torch.int64
                    )
                    self.stable_node_num = create_shared_mem_array(
                        memory_str[7], (1,), dtype=torch.int64
                    )
                    self.stable_node_idx = create_shared_mem_array(
                        memory_str[8], (num_nodes,), dtype=torch.int64
                    )

                    self.node_memory.zero_()
                    self.node_memory_ts.zero_()
                    self.mailbox.zero_()
                    self.mailbox_ts.zero_()
                    self.stable_node_num.zero_()
                    self.stable_node_idx.zero_()

                torch.distributed.barrier()

                if chain_local_rank != 0 or use_speculate:
                    # NB: `num_nodes` should be same for all local processes because
                    # they share the same local graph
                    self.node_memory = get_shared_mem_array(
                        memory_str[0], (num_nodes, dim_memory), torch.float32)
                    self.node_memory_ts = get_shared_mem_array(
                        memory_str[1], (num_nodes,), torch.float32)
                    self.mailbox = get_shared_mem_array(
                        memory_str[2], (num_nodes, self.dim_raw_message), torch.float32)
                    self.mailbox_ts = get_shared_mem_array(
                        memory_str[3], (num_nodes,), torch.float32)
                    self.newest = get_shared_mem_array(
                        memory_str[4], (num_nodes,), torch.int)
                    self.node_memory_reuse = get_shared_mem_array(
                        memory_str[5], (num_nodes, dim_memory), torch.float32)
                    self.epoch = get_shared_mem_array(
                        memory_str[6], (chain_world_size,), torch.int64
                    )
                    self.stable_node_num = get_shared_mem_array(
                        memory_str[7], (1,), torch.int64
                    )
                    self.stable_node_idx = get_shared_mem_array(
                        memory_str[8], (num_nodes,), torch.int64
                    )

    def reset(self):
        """
        Reset the memory and the mailbox.
        """
        if self.partition:
            self.kvstore_client.reset_memory()
        else:
            self.node_memory.fill_(0)
            self.node_memory_ts.fill_(0)
            self.mailbox.fill_(0)
            self.mailbox_ts.fill_(0)
            self.newest.fill_(0)
            self.node_memory_reuse.fill_(0)
            self.epoch.fill_(0)
            self.stable_node_num.fill_(0)
            self.stable_node_idx.fill_(0)

    def resize(self, num_nodes):
        """
        Resize the memory and the mailbox.

        Args:
            num_nodes: number of nodes in the graph
        """
        if num_nodes <= self.num_nodes:
            return

        self.node_memory.resize_(num_nodes, self.dim_memory)
        self.node_memory_ts.resize_(num_nodes)
        self.mailbox.resize_(num_nodes, self.dim_raw_message)
        self.mailbox_ts.resize_(num_nodes,)
        self.epoch.resize_(num_nodes)

        # fill zeros for the new nodes
        self.node_memory[self.num_nodes:].fill_(0)
        self.node_memory_ts[self.num_nodes:].fill_(0)
        self.mailbox[self.num_nodes:].fill_(0)
        self.mailbox_ts[self.num_nodes:].fill_(0)
        self.newest[self.num_nodes:].fill_(0)
        self.node_memory_reuse[self.num_nodes:].fill_(0)
        self.epoch[self.num_nodes:].fill_(0)
        self.stable_node_num.resize_(1)
        self.stable_node_idx.resize_(num_nodes)

        self.num_nodes = num_nodes

    def backup(self) -> Dict:
        """
        Backup the current memory and mailbox.
        """
        return {
            'node_memory': self.node_memory.clone(),
            'node_memory_ts': self.node_memory_ts.clone(),
            'mailbox': self.mailbox.clone(),
            'mailbox_ts': self.mailbox_ts.clone(),
            'newest': self.newest.clone(),
            'node_memory_reuse': self.node_memory_reuse.clone(),
            'epoch': self.epoch.clone(),
            'stable_node_num': self.stable_node_num.clone(),
            'stable_node_idx': self.stable_node_idx.clone(),
        }

    def restore(self, backup: Dict):
        """
        Restore the memory and mailbox from the backup.

        Args:
            backup: backup of the memory and mailbox
        """
        self.node_memory.copy_(backup['node_memory'])
        self.node_memory_ts.copy_(backup['node_memory_ts'])
        self.mailbox.copy_(backup['mailbox'])
        self.mailbox_ts.copy_(backup['mailbox_ts'])
        self.newest.copy_(backup['newest'])
        self.node_memory_reuse.copy_(backup['node_memory_reuse'])
    
    def findOverlapMem(self, data_loader, length: int, rank: int, world_size: int):
        iteration_now = -1
        # use local iteration index (0..num_batches_per_rank-1)
        self.use_local_iter = True
        last_nodes, current_nodes = None, None
        self.recv_msg, self.pull_msg, self.send_msg, self.push_msg = [], [], [], []
        self.all_msg = []
        self.overlap_msg = []
        data_list = []
        item, cnt = 0, 0
        for all_nodes, _, _ in data_loader:
            all_nodes = all_nodes[:length]
            target_nodes = np.unique(all_nodes)
            data_list.append(target_nodes)
        # 针对当前 rank 所处理的 mini-batch 进行遍历
        for i in range(rank, len(data_list), world_size):
            if i-1 >= 0:
                last_nodes = data_list[i-1]
            else:
                last_nodes = None
            current_nodes = data_list[i]
            if i+1 < len(data_list):
                next_nodes = data_list[i+1]
            else:
                next_nodes = None
            # 获取上一个进程的 target nodes
            self.all_msg.append(current_nodes)
            if last_nodes is not None:
                # 获取上一个进程和当前进程的交集，即为接收的节点
                # 尝试减少 msg 的数量为一半
                # self.recv_msg.append(torch.from_numpy(np.intersect1d(last_nodes, current_nodes)))
                self.recv_msg.append(torch.from_numpy(np.intersect1d(last_nodes, current_nodes)[::2]))
                # 获取当前进程的 target nodes 中不在上一个进程中的节点，即为需要从内存中拉取的节点
                self.pull_msg.append(torch.from_numpy(np.setdiff1d(current_nodes, self.recv_msg[-1])))
                item += self.recv_msg[-1].shape[0] / (current_nodes.shape[0])
                cnt += 1
                # self.recv_msg.append(None)
                # self.pull_msg.append(None)
            else:
                self.recv_msg.append(None)
                self.pull_msg.append(torch.from_numpy(current_nodes))
                # self.recv_msg.append(None)
                # self.pull_msg.append(None)
            if next_nodes is not None:
                # 获取下一个进程和当前进程的交集，即为发送的节点
                # self.send_msg.append(torch.from_numpy(np.intersect1d(current_nodes, next_nodes)))
                self.send_msg.append(torch.from_numpy(np.intersect1d(current_nodes, next_nodes)[::2]))
                # 获取当前进程的 target nodes 中不在下一个进程中的节点，即为需要推送的节点
                self.push_msg.append(torch.from_numpy(np.setdiff1d(current_nodes, self.send_msg[-1])))
                # self.send_msg.append(None)
                # self.push_msg.append(None)
            else:
                self.send_msg.append(None)
                self.push_msg.append(torch.from_numpy(current_nodes))
                # self.send_msg.append(None)
                # self.push_msg.append(None)
        print(item/cnt)

        # print(f'{rank}recv: ', [msg[:5] for msg in self.recv_msg[:5]])
        # print(f'{rank}send: ', [msg[:5] for msg in self.send_msg[:5]])

    def _iter_idx(self, iteration_now: int, world_size: int) -> int:
        """
        Map iteration index to local batch index.
        When use_local_iter is set, iteration_now is already local.
        Otherwise, fall back to legacy iteration_now // world_size.
        """
        if getattr(self, "use_local_iter", False):
            return iteration_now
        return iteration_now // world_size

    def findOverlapMemSubChain(self, data_loader, length: int, rank: int, world_size: int,
                               sub_chain_num: int, sync_round: int):
        """
        Sub-chain aware overlap computation.
        Overlap is only computed within each chain. Between sub-chains, no overlap:
        - first batch in a sub-batch: recv_msg = None
        - last batch in a sub-batch: send_msg = None
        """
        if sync_round <= 0:
            raise ValueError("sync_round must be positive")
        if sub_chain_num <= 0:
            raise ValueError("sub_chain_num must be positive")

        # Each rank only sees its chain's batches (data_loader already chain-filtered)
        # use local iteration index (0..num_batches_per_rank-1)
        self.use_local_iter = True
        self.recv_msg, self.pull_msg, self.send_msg, self.push_msg = [], [], [], []
        self.all_msg = []
        self.overlap_msg = []

        data_list = []
        counter_count = 0
        for all_nodes, _, nid in data_loader:
            # dist_print(f"Processing batch {counter_count}, nodes: {nid}")
            # counter_count += 1
            # if counter_count > 8:
            #     exit(0)
            if all_nodes.shape[0] != length * 3 // 2: # last batch
                nodes_length = all_nodes.shape[0] * 2 // 3
                all_nodes = all_nodes[:nodes_length]
            else:
                all_nodes = all_nodes[:length]
            target_nodes = np.unique(all_nodes)
            data_list.append(target_nodes)

        total_batches = len(data_list)
        per_chain = world_size // sub_chain_num # 每个 chain 包含多少个 rank
        chain_block = per_chain * sync_round # 每个 chain 包含多少个 batch
        chain_window_batch_counts = list(
            getattr(getattr(data_loader, "sampler", None), "chain_window_batch_counts", []) or []
        )
        
        # precompute sub-batch nodes if not already provided
        if getattr(self, "subbatch_nodes", None) is None:
            self.subbatch_nodes = []
            if chain_window_batch_counts:
                start = 0
                for window_batch_count in chain_window_batch_counts:
                    chunk = data_list[start:start + window_batch_count]
                    start += window_batch_count
                    if len(chunk) == 0:
                        continue
                    self.subbatch_nodes.append(torch.from_numpy(np.unique(np.concatenate(chunk))))
            else:
                for start in range(0, total_batches, chain_block):
                    chunk = data_list[start:start + chain_block]
                    if len(chunk) == 0:
                        continue
                    self.subbatch_nodes.append(torch.from_numpy(np.unique(np.concatenate(chunk))))

        # A one-rank chain shares one local memory store and requires no P2P.
        # Treat every batch as a chain boundary so recv/update paths pull and
        # push the complete target-node state locally.
        if per_chain == 1:
            for current_nodes in data_list:
                current = torch.from_numpy(current_nodes)
                self.recv_msg.append(None)
                self.pull_msg.append(current)
                self.send_msg.append(None)
                self.push_msg.append(current)
                self.all_msg.append(current_nodes)
            return
        local_rank = rank % per_chain

        for i in range(total_batches):
            current_nodes = data_list[i]
            prev_nodes = data_list[i - 1] if i - 1 >= 0 else None
            next_nodes = data_list[i + 1] if i + 1 < total_batches else None

            if chain_window_batch_counts:
                window_idx = 0
                window_start = 0
                while (
                    window_idx < len(chain_window_batch_counts)
                    and i >= window_start + chain_window_batch_counts[window_idx]
                ):
                    window_start += chain_window_batch_counts[window_idx]
                    window_idx += 1
                if window_idx >= len(chain_window_batch_counts):
                    break
                offset = i - window_start
                current_window_batches = chain_window_batch_counts[window_idx]
                is_subbatch_first = offset == 0
                is_subbatch_last = offset == (current_window_batches - 1)
                is_my_batch = (offset % per_chain) == local_rank
            else:
                # data_list 的排列方式：
                # sub-batch 0: chain 0 的若干 batch, chain 1 的若干 batch, ...
                last_sub_batch_start = ((total_batches - 1) // chain_block) * chain_block
                last_sub_batch_num = total_batches % chain_block
                if i >= last_sub_batch_start: # 进入最后一个 sub batch
                    is_subbatch_first = i == last_sub_batch_start
                    is_subbatch_last = (i - last_sub_batch_start) == (last_sub_batch_num - 1)
                    is_my_batch = ((i - last_sub_batch_start) % per_chain) == local_rank
                else:
                    is_subbatch_first = (i % chain_block) == 0
                    is_subbatch_last = (i % chain_block) == (chain_block - 1) or i == (total_batches - 1)
                    is_my_batch = ((i % chain_block) % per_chain) == local_rank

            if not is_my_batch:
                continue

            # recv/pull
            if is_subbatch_first or prev_nodes is None:
                self.recv_msg.append(None)
                self.pull_msg.append(torch.from_numpy(current_nodes))
            else:
                recv = np.intersect1d(prev_nodes, current_nodes)
                self.recv_msg.append(torch.from_numpy(recv))
                pull = np.setdiff1d(current_nodes, recv)
                self.pull_msg.append(torch.from_numpy(pull))

            # send/push
            if is_subbatch_last or next_nodes is None:
                self.send_msg.append(None)
                self.push_msg.append(torch.from_numpy(current_nodes))
            else:
                send = np.intersect1d(current_nodes, next_nodes)
                self.send_msg.append(torch.from_numpy(send))
                push = np.setdiff1d(current_nodes, send)
                self.push_msg.append(torch.from_numpy(push))

            self.all_msg.append(current_nodes)

    def sync_memory_subbatch(self, nodes: torch.Tensor, device: torch.device,
                             strategy: str, leader_group, chain_group,
                             leader_rank: int, is_chain_leader: bool, chain_num: int):
        """
        Sync memory for given nodes across chains.
        strategy: "latest" or "avg"
        """
        if nodes is None or nodes.numel() == 0:
            return
        if strategy not in ["latest", "avg"]:
            raise ValueError("memory sync strategy must be 'latest' or 'avg'")

        # Chain processes share memory; only the leader needs to sync and write back.
        # print(f"Rank {dist.get_rank()} start to sync memory and is chain leader: {is_chain_leader}")
        if not is_chain_leader:
            return

        mem = self.node_memory[nodes].to(device)
        ts = self.node_memory_ts[nodes].to(device)

        # print(f"Rank {dist.get_rank()} before sync mem: {mem.sum().item()}, ts: {ts.sum().item()}")
        if strategy == "avg":
            dist.all_reduce(mem, op=dist.ReduceOp.SUM, group=leader_group)
            dist.all_reduce(ts, op=dist.ReduceOp.SUM, group=leader_group)
            mem /= float(chain_num)
            ts /= float(chain_num)
        else:
            mem_list = [torch.empty_like(mem) for _ in range(chain_num)]
            ts_list = [torch.empty_like(ts) for _ in range(chain_num)]
            dist.all_gather(mem_list, mem, group=leader_group)
            dist.all_gather(ts_list, ts, group=leader_group)
            stacked_ts = torch.stack(ts_list, dim=0)
            max_ts, idx = torch.max(stacked_ts, dim=0)
            stacked_mem = torch.stack(mem_list, dim=0)
            mem = stacked_mem[idx, torch.arange(idx.numel(), device=device)]
            ts = max_ts

        # print(f"Rank {dist.get_rank()} after sync mem: {mem.sum().item()}, ts: {ts.sum().item()}")
        # write back to shared memory (CPU); shared within chain
        nodes_cpu = nodes.to('cpu')
        self.node_memory[nodes_cpu] = mem.to('cpu')
        self.node_memory_ts[nodes_cpu] = ts.to('cpu')

    def finetune_mem(self, model, iteration_now, rank, world_size, device, group = None, src=-1):
        iter_idx = self._iter_idx(iteration_now, world_size)
        all_idx = self.all_msg[iter_idx]
        if src==-1:
            src = (rank-1+world_size)% world_size
        mem = self.node_memory[all_idx].to(device)
        finetune_updated_memory = model.finetune_module(mem)
        return finetune_updated_memory

    def recv_mem(self, iteration_now, rank, world_size, device, group = None, src=-1, event=None):
        recv_size = 0
        local_recv_time = 0
        local_cat_time = 0
        local_sort_time = 0

        local_cp_data_1 = 0
        local_cp_data_2 = 0
        local_cp_data_3 = 0
        events = [torch.cuda.Event(enable_timing=True) for _ in range(10)]
        # Returns the memory required for the current iteratio, the memory required for send to next iteration
        cached_mem, cached_mail = None, None
        # temp_time = time.perf_counter()
        events[0].record()
        iter_idx = self._iter_idx(iteration_now, world_size)
        print(f"======= In process {dist.get_rank()}, iter_idx = {iter_idx}")
        cached_idx = self.recv_msg[iter_idx]
        src = local_rank_to_global(src)
        if cached_idx is None or world_size==1:
            events[1].record()
            pass
        elif len(cached_idx) > 0:
            # 接受 memory 和 mail，注意，仅更新 target nodes，因此仅接受 target nodes 的 memory 和 mail
            cached_mem = torch.empty([len(cached_idx), self.dim_memory], device=device)
            cached_mail = torch.empty([len(cached_idx), self.dim_raw_message], device=device)
            if src==-1:
                src = (rank-1+world_size)% world_size
            t1 = time.time()
            print("===== Process {} recv memory's shape {}, from {}, group {}"
                  .format(dist.get_rank(), [cached_mem.shape, cached_mail.shape], src, group))
            if event is not None:
                event["memory_irecv_start"].record()
            recv_stream = torch.cuda.Stream(device=device)
            with torch.cuda.stream(recv_stream):
                reqs = recv_req([cached_mem, cached_mail], src, group)
                recv_size += len(cached_idx) * (self.dim_memory + self.dim_raw_message)
                for req in reqs:
                    req.wait()
            recv_stream.synchronize()
            # torch.cuda.synchronize
            events[1].record()
            # print(time.time()-t1)
            # print('debug2 ', cached_mem)
        else:
            if src==-1:
                src = (rank-1+world_size)% world_size
            recv(None, src, group, device)
            events[1].record()

        uncached_idx = self.pull_msg[iter_idx]
        uncached_mem = self.node_memory[uncached_idx].to(device)
        uncached_mail = self.mailbox[uncached_idx].to(device)
        
        # logging.info(f"Iter[{iteration_now}] Rank[{rank}] uncached mem: {uncached_idx.sum()}, {uncached_mem.sum()}, {uncached_mail.sum()}")

        if cached_idx is not None and len(cached_idx) > 0:
            # for req in reqs:
            #     req.wait()
            if event is not None:
                event["memory_irecv_end"].record()
            # local_recv_time += time.perf_counter() - temp_time
            
            # temp_time = time.perf_counter()
            idx = torch.cat((cached_idx, uncached_idx))
            mem = torch.cat((cached_mem, uncached_mem), dim=0)
            mail = torch.cat((cached_mail, uncached_mail), dim=0)
            # local_cat_time += time.perf_counter() - temp_time
            events[2].record()

        else:
            idx = uncached_idx
            mem = uncached_mem
            mail = uncached_mail
            events[2].record()

        # cpu, cuda0, cuda0
        # print(idx.device, mem.device, mail.device)
        # temp_time = time.perf_counter()
        # tt_time = time.perf_counter()
        # 根据 nodes id 对 mem 和 mail 进行排序，保证和 input nodes 顺序一致
        idx_idx = np.argsort(idx)
        mem = mem[idx_idx]
        # local_cp_data_2 += time.perf_counter() - tt_time
        # tt_time = time.perf_counter()
        mail = mail[idx_idx]
        # local_cp_data_3 += time.perf_counter() - tt_time
        # local_sort_time += time.perf_counter() - temp_time
        events[3].record()
        events[3].synchronize()
        local_recv_time += events[0].elapsed_time(events[1]) / 1000
        local_cat_time += events[1].elapsed_time(events[2]) / 1000
        local_sort_time += events[2].elapsed_time(events[3]) / 1000

        # if cached_mem is not None:
        #     logging.info(f"Iter[{iteration_now}] Rank[{rank}] recv mem: {cached_mem.sum()}, {cached_mail.sum()}")
        # logging.info(f"Iter[{iteration_now}] Rank[{rank}] recv output mem: {mem.sum()}, {mail.sum()}")
        # input()
        # print("Idxidx shape: {}, mem shape: {}, mail shape: {}".format(idx_idx.shape, mem.shape, mail.shape))
        return mem, mail, recv_size, local_recv_time, local_cat_time, local_sort_time

    def recv_mem_reorder(self, iteration_now, rank, world_size, device, group = None, src=-1, event=None):
        recv_size = 0
        local_recv_time = 0
        local_cat_time = 0
        local_sort_time = 0

        local_cp_data_1 = 0
        local_cp_data_2 = 0
        local_cp_data_3 = 0
        events = [torch.cuda.Event(enable_timing=True) for _ in range(10)]
        # Returns the memory required for the current iteratio, the memory required for send to next iteration
        
        # temp_time = time.perf_counter()
        events[0].record()
        iter_idx = self._iter_idx(iteration_now, world_size)
        cached_idx = self.recv_msg[iter_idx]
        uncached_idx = self.pull_msg[iter_idx]
        
        # print("Iter {}, Rank {}, recv from last node: {}({}%)".format(
        #     iteration_now, rank,
        #     0 if cached_idx is None else len(cached_idx),
        #     0.0 if cached_idx is None else len(cached_idx) / (len(cached_idx) + len(uncached_idx)) * 100
        # ))
        
        # if self.args.test_reuse_ratio:
        #     memory_state = self.newest[uncached_idx]
        #     reused_count = (memory_state == 2).sum().item()
        #     print("Rank{}, reused nodes: {}/{} ({:.2f}%)".format(
        #         device.index, reused_count, uncached_idx.shape[0],
        #         reused_count / uncached_idx.shape[0] * 100
        #     ))
        
        cached_mem, cached_mail = None, None
        uncached_mem, uncached_mail = None, None
        if cached_idx is None or world_size==1:
            pass
        elif len(cached_idx) > 0:
            # 接受 memory 和 mail，注意，仅更新 target nodes，因此仅接受 target nodes 的 memory 和 mail
            cached_mem = torch.empty([len(cached_idx), self.dim_memory], device=device)
            cached_mail = torch.empty([len(cached_idx), self.dim_raw_message], device=device)
            if src==-1:
                src = (rank-1+world_size)% world_size
            t1 = time.time()
            # print("=====Process {} recv memory's shape {}, from {}, group {}"
            #       .format(rank, [cached_mem.shape, cached_mail.shape], src, group))
            if event is not None:
                event["memory_irecv_start"].record()
            recv_stream = torch.cuda.Stream(device=device)
            with torch.cuda.stream(recv_stream):
                # print(f"Rank {device.index} from {src} start irecv at iter {iteration_now} for {len(cached_idx)} nodes")
                reqs = recv_req([cached_mem, cached_mail], src, group)
                recv_size += len(cached_idx) * (self.dim_memory + self.dim_raw_message)
            # for req in reqs:
            #     req.wait()
            # print(time.time()-t1)
            # print('debug2 ', cached_mem)
        else:
            if src==-1:
                src = (rank-1+world_size)% world_size
            # print(f"Rank {device.index} from {src} start irecv at iter {iteration_now} for {len(cached_idx)} nodes")
            recv(None, src, group, device)

        if cached_idx is not None and len(cached_idx) > 0:
            idx = torch.cat((cached_idx, uncached_idx))
        else:
            idx = uncached_idx
        
            
        idx_idx = np.argsort(idx)


        if cached_idx is not None and len(cached_idx) > 0:
            with torch.cuda.stream(recv_stream):
                for req in reqs:
                    req.wait()
            events[1].record()
            if event is not None:
                event["memory_irecv_end"].record()
            # local_recv_time += time.perf_counter() - temp_time
            
            # temp_time = time.perf_counter()
            recv_stream.synchronize()

        uncached_mem = self.node_memory[uncached_idx].to(device)
        uncached_mail = self.mailbox[uncached_idx].to(device)
            
        if cached_idx is not None and len(cached_idx) > 0:
            mem = torch.cat((cached_mem, uncached_mem), dim=0)
            mail = torch.cat((cached_mail, uncached_mail), dim=0)
            # local_cat_time += time.perf_counter() - temp_time

        else:
            events[1].record()
            mem = uncached_mem
            mail = uncached_mail

        # logging.info(f"Iter[{iteration_now}] Rank[{rank}] uncached mem: {uncached_idx.sum()}, {uncached_mem.sum()}, {uncached_mail.sum()}")
        
        events[2].record()

        # 根据 nodes id 对 mem 和 mail 进行排序，保证和 input nodes 顺序一致
        mem = mem[idx_idx]
        # local_cp_data_2 += time.perf_counter() - tt_time
        # tt_time = time.perf_counter()
        mail = mail[idx_idx]
        # local_cp_data_3 += time.perf_counter() - tt_time
        # local_sort_time += time.perf_counter() - temp_time
        events[3].record()
        events[3].synchronize()

        local_recv_time += events[0].elapsed_time(events[1]) / 1000
        local_cat_time += events[1].elapsed_time(events[2]) / 1000
        local_sort_time += events[2].elapsed_time(events[3]) / 1000

        # local_cp_data_1 += events[4].elapsed_time(events[5]) / 1000
        # local_cp_data_2 += events[5].elapsed_time(events[6]) / 1000
        # local_cp_data_3 += events[6].elapsed_time(events[3]) / 1000
        
        # if cached_mem is not None:
        #     logging.info(f"Iter[{iteration_now}] Rank[{rank}] recv mem: {cached_mem.sum()}, {cached_mail.sum()}")
        # logging.info(f"Iter[{iteration_now}] Rank[{rank}] recv output mem: {mem.sum()}, {mail.sum()}")

        # print("Idxidx shape: {}, mem shape: {}, mail shape: {}".format(idx_idx.shape, mem.shape, mail.shape))
        return mem, mail, recv_size, local_recv_time, local_cat_time, local_sort_time

    def recv_mem_cached(self, iteration_now, rank, world_size, device, group = None, src=-1, event=None):
        recv_size = 0
        local_recv_time = 0
        local_cat_time = 0
        local_sort_time = 0

        local_cp_data_1 = 0
        local_cp_data_2 = 0
        local_cp_data_3 = 0
        events = [torch.cuda.Event(enable_timing=True) for _ in range(10)]
        # Returns the memory required for the current iteratio, the memory required for send to next iteration
        
        # temp_time = time.perf_counter()
        events[0].record()
        iter_idx = self._iter_idx(iteration_now, world_size)
        cached_idx = self.recv_msg[iter_idx]
        # uncached_idx = self.pull_msg[iter_idx]
        
        cached_mem, cached_mail = None, None
        if cached_idx is None or world_size==1:
            pass
        elif len(cached_idx) > 0:
            # 接受 memory 和 mail，注意，仅更新 target nodes，因此仅接受 target nodes 的 memory 和 mail
            cached_mem = torch.empty([len(cached_idx), self.dim_memory], device=device)
            cached_mail = torch.empty([len(cached_idx), self.dim_raw_message], device=device)
            if src==-1:
                src = (rank-1+world_size)% world_size
            t1 = time.time()
            # print("=====Process {} recv memory's shape {}, from {}, group {}"
            #       .format(rank, [cached_mem.shape, cached_mail.shape], src, group))
            if event is not None:
                event["memory_irecv_start"].record()
            recv_stream = torch.cuda.Stream(device=device)
            with torch.cuda.stream(recv_stream):
                reqs = recv_req([cached_mem, cached_mail], src, group)
                recv_size += len(cached_idx) * (self.dim_memory + self.dim_raw_message)
        else:
            if src==-1:
                src = (rank-1+world_size)% world_size
            recv(None, src, group, device)

        if cached_idx is not None and len(cached_idx) > 0:
            with torch.cuda.stream(recv_stream):
                for req in reqs:
                    req.wait()
            events[1].record()
            if event is not None:
                event["memory_irecv_end"].record()
            # local_recv_time += time.perf_counter() - temp_time
            
            # temp_time = time.perf_counter()
            recv_stream.synchronize()
        else:
            events[1].record()

        # events[2].record()
        # events[3].record()
        # events[3].synchronize()
        events[1].synchronize()

        local_recv_time += events[0].elapsed_time(events[1]) / 1000
        # local_cat_time += events[1].elapsed_time(events[2]) / 1000
        # local_sort_time += events[2].elapsed_time(events[3]) / 1000

        # return mem, mail, recv_size, local_recv_time, local_cat_time, local_sort_time
        return cached_mem, cached_mail, recv_size, local_recv_time, 0, 0

    def send_mem(self, mem, mail, rank, world_size, group = None, dst = -1, device = None):
        if mem is None:
            send_thread = None
        elif mem.shape[0] > 0:
            if dst==-1:
                dst = (rank+1) % world_size
            
            send_thread = threading.Thread(target=send, args=([mem, mail], dst, group, device))
            send_thread.start()
        else:
            if dst==-1:
                dst = (rank+1) % world_size
            send_thread = threading.Thread(target=send, args=(None, dst, group, device))
            send_thread.start()

        # print("Send message is continuous? ", mem.is_contiguous())
        return send_thread
        
    def push_back_mem(self, mem, mail):
        pass
    
    def check_embedding_stable(self, b, embed):
        device = 'cpu'
        length = b.num_dst_nodes() // 3
        src_id = b.srcdata['ID'][:length].to(device)
        if dist.get_rank() == 0:
            print("Num of source nodes: {}, unique nodes: {}".format(
                length, torch.unique(src_id).shape[0]))
        embed1 = embed.clone().detach()[:length].to(device)
        
        # 统计 src_id 中，重复出现次数最多的节点出现的次数，以及每次出现与平均值的余弦相似度
        src_unique, src_counts = torch.unique(src_id, return_counts=True)
        max_count = torch.max(src_counts).item()
        if dist.get_rank() == 0:
            print("In rank {}, max count of source nodes: {}".format(
                dist.get_rank(), max_count))
        count_similarities = []
        for node, count in zip(src_unique, src_counts):
            if count.item() <= 1:
                continue
            node_mask = src_id == node
            node_embeds = embed1[node_mask]
            avg_embed = torch.mean(node_embeds, dim=0, keepdim=True)
            cos = torch.nn.CosineSimilarity(dim=1, eps=1e-6)
            similarities = cos(node_embeds, avg_embed.repeat(node_embeds.shape[0], 1))
            count_similarities.append((count.item(), similarities.cpu().numpy()))
        if dist.get_rank() == 0:
            for count, sims in count_similarities:
                avg_sim = np.mean(sims)
                max_sim = np.max(sims)
                min_sim = np.min(sims)
                print("In rank {}, count {}: avg similarity {:.6f}, max similarity {:.6f}, min similarity {:.6f}".format(
                    dist.get_rank(), count, avg_sim, max_sim, min_sim))
        
        # input()
        
        # compare with last embedding
        last_embed = self.last_embedding_stable[src_id].to(device)
        # compute cosine similarity
        cos = torch.nn.CosineSimilarity(dim=1, eps=1e-6)
        similarity = cos(embed1, last_embed)
        
        # skip the zero elements in last_embed
        mask = torch.norm(last_embed, dim=1) != 0
        similarity = similarity[mask]
        
        # output average of similarity
        if similarity.shape[0] == 0:
            if dist.get_rank() == 0:
                print("In rank {}, all zero last embedding, node {}".format(
                    dist.get_rank(), similarity.shape[0]))
        else:
            avg_similarity = torch.mean(similarity).item()
            max_similarity = torch.max(similarity).item()
            min_similarity = torch.min(similarity).item()
            
            if dist.get_rank() == 0:
                print("In rank {}, embed similarity - avg: {:.6f}, max: {:.6f}, min: {:.6f}, node {}".format(
                    dist.get_rank(), avg_similarity, max_similarity, min_similarity, similarity.shape[0]))
                print("In rank {}, above 0.9: {}, above 0.8: {}".format(
                    dist.get_rank(), torch.sum(similarity > 0.9).item(),
                    torch.sum(similarity > 0.8).item()))
        
        # update last embedding
        self.last_embedding_stable[src_id] = embed1.cpu()
        # input()
        
