import logging
from typing import Dict, List, Optional, Union

import concurrent
from networkx import all_node_cuts
import torch
from dgl.heterograph import DGLBlock
from gnnflow.distributed.kvstore import KVStoreClient
# from gnnflow.models.modules.layers import EdgePredictor, TransfomerAttentionLayer
from modules.layers import EdgePredictor, TransfomerAttentionLayer, IdentityNormLayer
import sys
import os
import numpy as np
import threading
from modules.memory import Memory
from modules.memory_updater import GRUMemeoryUpdater, TransformerMemeoryUpdater, RNNMemeoryUpdater
import time
import torch.distributed as dist
from finetune import FineTuneMemory
import torch.distributed.rpc as rpc
import rpc_worker
import torch.nn.functional as F
import keyword
from modules.util import recv, send, recv_req, send_async, send_signal, recv_signal
from torch.cuda import nvtx

def torch_setdiff1d(a, b):
    # a, b sorted + unique
    pos = torch.searchsorted(b, a)

    # 先创建一个全 False 的布尔张量（表示 “没有出现在 b 中”）
    in_b = torch.zeros_like(a, dtype=torch.bool)

    # 找到 pos 在合法范围内的元素（否则 b[pos] 会越界）
    valid = pos < b.numel()

    # 只对合法 index 进行比较，避免越界
    in_b[valid] = (b[pos[valid]] == a[valid])

    # 最终 a[not in_b]
    return a[~in_b]

def local_rank_to_global(local_rank):
    local_world_size = int(os.environ['LOCAL_WORLD_SIZE'])
    node_rank = int(os.environ['GROUP_RANK'])
    global_rank = node_rank * local_world_size + local_rank
    return global_rank

class TGNN(torch.nn.Module):

    def __init__(self, dim_node: int, dim_edge: int, dim_time: int,
                 dim_embed: int, num_layers: int, num_snapshots: int,
                 att_head: int, dropout: float, att_dropout: float,
                 use_memory: bool, dim_memory: Optional[int] = None,
                 num_nodes: Optional[int] = None,
                 memory_device: Union[torch.device, str] = 'cpu',
                 memory_shared: bool = False,
                 kvstore_client: Optional[KVStoreClient] = None,
                 use_speculate: bool = False,
                 finetune_module = None,
                 config_args = None,
                 gnn_type = 'TGN',
                 *args, **kwargs):
        """
        Args:
            dim_node: dimension of node features/embeddings
            dim_edge: dimension of edge features
            dim_time: dimension of time features
            dim_embed: dimension of output embeddings
            num_layers: number of layers
            num_snapshots: number of snapshots
            att_head: number of heads for attention
            dropout: dropout rate
            att_dropout: dropout rate for attention
            use_memory: whether to use memory
            dim_memory: dimension of memory
            num_nodes: number of nodes in the graph
            memory_device: device of the memory
            memory_shared: whether to share memory across local workers
            kvstore_client: The KVStore_Client for fetching memorys when using partition
        """
        super(TGNN, self).__init__()
        self.dim_node = dim_node
        self.dim_node_input = dim_node
        self.dim_edge = dim_edge
        self.dim_time = dim_time
        self.dim_embed = dim_embed
        self.num_layers = num_layers
        self.num_snapshots = num_snapshots
        self.att_head = att_head
        self.dropout = dropout
        self.att_dropout = att_dropout
        self.use_memory = use_memory
        self.test_process = False
        self.use_speculate = use_speculate
        self.finetune_module = finetune_module
        # self.dim_memory = dim_memory
        self.stable_node = torch.empty(0, dtype=torch.long, device=memory_device)
        self.counter = 0
        self.unstable_updater_counts = 0
        self.all_updater_counts = 0
        self.send_memory_size = 0 # MB
        self.args = config_args
        
        self.prepare_input_result = dict()
        self.precompute_result = dict()
        self.mail_result = dict()
        self.mem_result = dict()
        self.msg_result = dict()
          
        # 用于收集每一个节点每次更新前后的余弦相似度，key 为 node id, value 为 list of cos sim
        self.node_cos = dict()
        self.support_stable_node = torch.empty(0, dtype=torch.long)
        self.target_stable_node = torch.empty(0, dtype=torch.long)
        self.last_stable_target_node_mask = None
        self.last_stable_support_node_mask = None
        self.last_stable_nodes = None

        if self.use_memory:
            assert num_snapshots == 1, 'memory is not supported for multiple snapshots'
            assert dim_memory is not None, 'dim_memory should be specified'
            assert num_nodes is not None, 'num_nodes is required when using memory'

            self.memory = Memory(num_nodes, dim_edge, dim_memory,
                                 memory_device, memory_shared,
                                 kvstore_client, config_args=config_args)

            if gnn_type == 'TGN':
                self.memory_updater = GRUMemeoryUpdater(
                    dim_node, dim_edge, dim_time, dim_embed, dim_memory)

                # self.memory_updater_support = GRUMemeoryUpdater(
                #     dim_node, dim_edge, dim_time, dim_embed, dim_memory)
                
                # self.stable_updater = GRUMemeoryUpdater(
                #     dim_node, dim_edge, dim_time, dim_embed, dim_memory)
            elif gnn_type == 'APAN':
                self.memory_updater = TransformerMemeoryUpdater(
                    dim_node, dim_edge, dim_time, dim_embed, dim_memory, 2, 0.2, 0.2)

                # self.memory_updater_support = TransformerMemeoryUpdater(
                #     dim_node, dim_edge, dim_time, dim_embed, dim_memory, 2, 0.2, 0.2)
                
                # self.stable_updater = TransformerMemeoryUpdater(
                #     dim_node, dim_edge, dim_time, dim_embed, dim_memory, 2, 0.2, 0.2)
            elif gnn_type == 'JODIE':
                self.memory_updater = RNNMemeoryUpdater(
                    dim_node, dim_edge, dim_time, dim_embed, dim_memory)

                # self.memory_updater_support = RNNMemeoryUpdater(
                #     dim_node, dim_edge, dim_time, dim_embed, dim_memory)
                
                # self.stable_updater = RNNMemeoryUpdater(
                #     dim_node, dim_edge, dim_time, dim_embed, dim_memory)
            else:
                print(f"Error! Not support {gnn_type} now!")

            # 将 memory_updater 和 memory_updater_support 的参数初始化为相同
            # mu_param = self.memory_updater.parameters()
            # mus_param = self.memory_updater_support.parameters()
            # for p1, p2 in zip(mu_param, mus_param):
            #     p2.data = p1.data.clone()

            # self.finetune_memory_updater = torch.nn.Linear(
            #     2 * dim_memory + dim_edge, dim_memory
            # )
            dim_node = dim_memory

        self.layers = torch.nn.ModuleDict()
        for l in range(num_layers):
            for h in range(num_snapshots):
                if l == 0:
                    dim_node_input = dim_node
                else:
                    dim_node_input = dim_embed

                key = 'l' + str(l) + 'h' + str(h)
                if gnn_type == 'TGN':
                    self.layers[key] = TransfomerAttentionLayer(dim_node_input,
                                                                dim_edge,
                                                                dim_time,
                                                                dim_embed,
                                                                att_head,
                                                                dropout,
                                                                att_dropout)
                elif gnn_type == 'APAN' or gnn_type == 'JODIE':
                    self.layers[key] = IdentityNormLayer(
                        dim_out=dim_embed
                    )
                else:
                    print(f"Error! Not support {gnn_type} now!")

        if self.num_snapshots > 1:
            self.combiner = torch.nn.RNN(
                dim_embed, dim_embed)

        self.last_updated = None
        self.edge_predictor = EdgePredictor(dim_embed)

    def _chain_next_rank(self) -> int:
        """
        Return global next-rank within the current chain if sub-chain is enabled.
        Otherwise return -1 to let send_mem use the default ring.
        """
        if not hasattr(self.args, "sub_chain_num") or self.args.sub_chain_num <= 1:
            return -1
        if not hasattr(self.args, "chain_world_size"):
            return -1
        chain_world_size = self.args.chain_world_size
        if chain_world_size <= 0:
            return -1
        chain_local_rank = getattr(self.args, "chain_local_rank", self.args.local_rank % chain_world_size)
        chain_base = (self.args.local_rank // chain_world_size) * chain_world_size
        return chain_base + (chain_local_rank + 1) % chain_world_size

    def reset(self):
        if self.use_memory:
            self.memory.reset()

    def resize(self, num_nodes: int):
        if self.use_memory:
            self.memory.resize(num_nodes)

    def has_memory(self):
        return self.use_memory

    def backup_memory(self) -> Dict:
        if self.use_memory:
            return self.memory.backup()
        return {}

    def restore_memory(self, backup: Dict):
        if self.use_memory:
            self.memory.restore(backup)

    def forward(self, mfgs: List[List[DGLBlock]], return_embed: bool =False):
        """
        Args:
            mfgs: list of list of DGLBlocks
            neg_sample_ratio: negative sampling ratio
        """
        out = list()
        for l in range(self.num_layers):
            for h in range(self.num_snapshots):
                key = 'l' + str(l) + 'h' + str(h)
                rst = self.layers[key](mfgs[l][h])
                if l != self.num_layers - 1:
                    mfgs[l + 1][h].srcdata['h'] = rst
                else:
                    out.append(rst)
                    
        # print("Num dst nodes:", mfgs[-1][0].num_dst_nodes(), " Sample nodes:", mfgs[-1][0].srcdata['h'].shape[0])

        if self.num_snapshots == 1:
            embed = out[0]
        else:
            embed = torch.stack(out, dim=0)
            embed = self.combiner(embed)[0][-1, :, :]

        if return_embed:
            return embed
        return self.edge_predictor(embed)
    
    def predict_edge(self, embed: torch.Tensor):
        return self.edge_predictor(embed)
    
    def update_memory_and_mail(self, b: DGLBlock, length: int, edge_feats: Optional[torch.Tensor] = None, finetune_module=None,
                               ):
        t1 = time.time()
        device = b.device
        all_nodes = b.srcdata['ID'][:length]
        all_nodes_unique, inv = torch.unique(
            all_nodes.cpu(), return_inverse=True)
        
        transfer_finetune = finetune_module is not None
        
        # print(all_nodes_unique.shape, 'hello')
        
        mem = self.memory.node_memory[all_nodes_unique].to(device)
        mail = self.memory.mailbox[all_nodes_unique].to(device)
        mem_ts = self.memory.node_memory_ts[all_nodes_unique].to(device)
        mail_ts = self.memory.mailbox_ts[all_nodes_unique].to(device)

        t2 = time.time()

        updated_memory = self.memory_updater.forward(mem, mail, mem_ts, mail_ts)
        
        if torch.isnan(updated_memory).any():
            raise ValueError("Hi")

        if transfer_finetune:
            full_memory = updated_memory[inv]
            # TODO: maybe val is not True here, but now, only evaluate use this function
            rst, mask = finetune_module.forward(b, self.counter, None, writeback=False, mem=full_memory, val=True)
            full_memory[mask] = rst
            finetune_module.last_full_memory = full_memory
            new_memory = full_memory.clone().detach()
            self.counter += 1
        else:
            new_memory = updated_memory.clone().detach()
            new_memory = new_memory[inv]

        t3 = time.time()
        
        with torch.no_grad():
            last_updated_nid = all_nodes
            last_updated_memory = new_memory
            # last_updated_ts = mail_ts
            last_updated_ts = b.srcdata['ts'][:length]
            last_updated_mail_ts = mail_ts[inv]

            # genereate mail
            split_chunks = 2
            if edge_feats is None:
                # dummy edge features
                edge_feats = torch.zeros(
                    last_updated_nid.shape[0] // split_chunks, self.dim_edge,
                    device=self.memory.device)

            edge_feats = edge_feats.to(device)

            src, dst, *_ = last_updated_nid.tensor_split(split_chunks)
            mem_src, mem_dst, *_ = last_updated_memory.tensor_split(split_chunks)
            src_mail = torch.cat([mem_src, mem_dst, edge_feats], dim=1)
            dst_mail = torch.cat([mem_dst, mem_src, edge_feats], dim=1)
            mail = torch.cat([src_mail, dst_mail],
                            dim=1).reshape(-1, src_mail.shape[1])
            nid = torch.cat(
                [src.unsqueeze(1), dst.unsqueeze(1)], dim=1).reshape(-1)
            # mail_ts = last_updated_ts[:len(nid)]
            src_mail_ts, dst_mail_ts, *_ = last_updated_ts.tensor_split(split_chunks)
            mail_ts = torch.cat(
                [src_mail_ts.unsqueeze(1), dst_mail_ts.unsqueeze(1)], dim=1).reshape(-1)

            # find unique nid to update mailbox
            uni, inv = torch.unique(nid, return_inverse=True)
            perm = torch.arange(inv.size(0), dtype=inv.dtype, device=inv.device)
            # perm = inv.new_empty(uni.size(0)).scatter_(0, inv, perm)
            perm = perm.new_full((uni.size(0),), -1)
            perm.scatter_reduce_(
                dim=0,
                index=inv,
                src=torch.arange(inv.size(0), device=inv.device),
                reduce="amax"
            )

            if self.args.avg_finetune:
                K = uni.size(0)
                N, D = mail.size()
                mail_agg = mail.new_zeros((K, D))
                mail_agg.scatter_add_(0, inv[:, None].expand(-1, D), mail)
                counts = torch.bincount(inv, minlength=K).to(mail.dtype)
                mail = mail_agg / counts[:, None]
            else:
                mail = mail[perm]
                
            nid = nid[perm]
            mail_ts = mail_ts[perm]

            # prepare mem
            num_true_src_dst = last_updated_nid.shape[0] // split_chunks * 2
            nid = last_updated_nid[:num_true_src_dst]
            memory = last_updated_memory[:num_true_src_dst]
            ts = last_updated_mail_ts[:num_true_src_dst]
            # the nid of mem and mail is different
            # after unique they are the same but perm is still different
            uni, inv = torch.unique(nid, return_inverse=True)
            perm = torch.arange(inv.size(0), dtype=inv.dtype, device=inv.device)
            perm = inv.new_empty(uni.size(0)).scatter_(0, inv, perm)
            nid = nid[perm]
            mem = memory[perm]
            mem_ts = ts[perm]

            t4 = time.time()

            if self.memory.partition:
                # cat the memory first
                pass
            else:
                self.memory.mailbox_ts[nid] = mail_ts.to(self.memory.device)
                self.memory.node_memory_ts[nid] = mem_ts.to(self.memory.device)
                self.memory.node_memory[nid] = mem.to(self.memory.device)
                self.memory.mailbox[nid] = mail.to(self.memory.device)
            t5 = time.time()
            # print("--------------")
            # print(t2-t1)
            # print(t3-t2)
            # print(t4-t3)
            # print(t5-t4)
            # print(time.time()-t1)
            return updated_memory, all_nodes_unique

    def update_memory(self, b: DGLBlock, length: int, mem: torch.tensor = None, mail: torch.tensor = None, 
                               push_msg: torch.tensor = None, send_msg: torch.tensor = None, edge_feats: Optional[torch.Tensor] = None):
        t1 = time.time()
        device = b.device
        all_nodes = b.srcdata['ID'][:length]
        all_nodes_unique, inv = torch.unique(
            all_nodes.cpu(), return_inverse=True)
        if mem is None:
            mem = self.memory.node_memory[all_nodes_unique].to(device)
        if mail is None:
            mail = self.memory.mailbox[all_nodes_unique].to(device)
        mem_ts = self.memory.node_memory_ts[all_nodes_unique].to(device)
        mail_ts = self.memory.mailbox_ts[all_nodes_unique].to(device)

        t2 = time.time()

        updated_memory = self.memory_updater(mem, mail, mem_ts, mail_ts)
        new_memory = updated_memory.clone().detach()
        new_memory = new_memory[inv]
        
        # mail_ts = mail_ts[inv]

        t3 = time.time()
        
        with torch.no_grad():
            last_updated_nid = all_nodes
            last_updated_memory = new_memory
            # last_updated_ts = mail_ts
            last_updated_ts = b.srcdata['ts'][:length]
            last_updated_mail_ts = mail_ts[inv]

            # genereate mail
            split_chunks = 2
            if edge_feats is None:
                # dummy edge features
                edge_feats = torch.zeros(
                    last_updated_nid.shape[0] // split_chunks, self.dim_edge,
                    device=self.memory.device)

            edge_feats = edge_feats.to(device)

            src, dst, *_ = last_updated_nid.tensor_split(split_chunks)
            mem_src, mem_dst, *_ = last_updated_memory.tensor_split(split_chunks)
            src_mail = torch.cat([mem_src, mem_dst, edge_feats], dim=1)
            dst_mail = torch.cat([mem_dst, mem_src, edge_feats], dim=1)
            mail = torch.cat([src_mail, dst_mail],
                            dim=1).reshape(-1, src_mail.shape[1])
            nid = torch.cat(
                [src.unsqueeze(1), dst.unsqueeze(1)], dim=1).reshape(-1)
            # mail_ts = last_updated_ts
            src_mail_ts, dst_mail_ts, *_ = last_updated_ts.tensor_split(split_chunks)
            mail_ts = torch.cat(
                [src_mail_ts.unsqueeze(1), dst_mail_ts.unsqueeze(1)], dim=1).reshape(-1)

            # find unique nid to update mailbox
            uni, inv = torch.unique(nid, return_inverse=True)
            perm = torch.arange(inv.size(0), dtype=inv.dtype, device=inv.device)
            perm = inv.new_empty(uni.size(0)).scatter_(0, inv, perm)

            nid = nid[perm]
            mail = mail[perm]
            mail_ts = mail_ts[perm]

            # prepare mem
            num_true_src_dst = last_updated_nid.shape[0] // split_chunks * 2
            nid = last_updated_nid[:num_true_src_dst]
            memory = last_updated_memory[:num_true_src_dst]
            ts = last_updated_mail_ts[:num_true_src_dst]
            # the nid of mem and mail is different
            # after unique they are the same but perm is still different
            uni, inv = torch.unique(nid, return_inverse=True)
            perm = torch.arange(inv.size(0), dtype=inv.dtype, device=inv.device)
            perm = inv.new_empty(uni.size(0)).scatter_(0, inv, perm)
            nid = nid[perm]
            mem = memory[perm]
            mem_ts = ts[perm]

            t4 = time.time()

            if self.memory.partition:
                # cat the memory first
                pass
            else:
                self.memory.mailbox_ts[nid] = mail_ts.to(self.memory.device)
                self.memory.node_memory_ts[nid] = mem_ts.to(self.memory.device)
                if send_msg is not None:
                    idx = torch.searchsorted(nid, push_msg.to(device))
                    self.memory.node_memory[nid[idx]] = mem[idx].to(self.memory.device)
                    self.memory.mailbox[nid[idx]] = mail[idx].to(self.memory.device)
                else:
                    self.memory.node_memory[nid] = mem.to(self.memory.device)
                    self.memory.mailbox[nid] = mail.to(self.memory.device)
            t5 = time.time()
            # print("--------------")
            # print(t2-t1)
            # print(t3-t2)
            # print(t4-t3)
            # print(t5-t4)

        if send_msg is not None:
            idx = torch.searchsorted(nid, send_msg.to(device))
            return updated_memory, all_nodes_unique, mem[idx], mail[idx]
        else:
            return updated_memory, all_nodes_unique, None, None

    def pre_critical_process(self, all_nodes, all_node_ts, update_length, iteration_now, device, thread_pool=None):
        # all_nodes: [length, dim]
        length = all_nodes.shape[0]
        iter = self.memory._iter_idx(iteration_now, self.args.local_world_size)
        # all_nodes = all_nodes.to(device)
        # all_node_ts = all_node_ts.to(device)
        # device = all_nodes.device
        # device = 'cpu'
        # For preapre input stage
        # support_nodes = all_nodes[update_length:]
        # support_nodes_ts = all_node_ts[update_length:]
        
        # For send and recv
        # all_nodes = all_nodes[:update_length]
        # all_node_ts = all_node_ts[:update_length]
        push_msg, send_msg = self.memory.push_msg[iter], self.memory.send_msg[iter]
        push_msg = push_msg.contiguous().to(device, non_blocking=True) if push_msg is not None else None
        send_msg = send_msg.contiguous().to(device, non_blocking=True) if send_msg is not None else None
        
        all_nodes_unique, inv = torch.unique(
            all_nodes, return_inverse=True)

        all_nodes_unique = all_nodes_unique.cpu()
        
        self.precompute_result['all_nodes_unique'] = all_nodes_unique
        self.precompute_result['inv'] = inv
        
        # generate mail
        split_chunks = 2
        src, dst, *_ = all_nodes.tensor_split(split_chunks)
        nid = torch.cat(
                    [src.unsqueeze(1), dst.unsqueeze(1)], dim=1).reshape(-1)
        uni, inv = torch.unique(nid, return_inverse=True)
        perm = torch.arange(inv.size(0), device=inv.device)
        perm = perm.new_full((uni.size(0),), -1)
        perm.scatter_reduce_(
            dim=0,
            index=inv,
            src=torch.arange(inv.size(0), device=inv.device),
            reduce="amax"
        )

        src_mail_ts, dst_mail_ts, *_ = all_node_ts.tensor_split(split_chunks)
        mail_ts = torch.cat(
            [src_mail_ts.unsqueeze(1), dst_mail_ts.unsqueeze(1)], dim=1).reshape(-1)
        mail_ts = mail_ts[perm]
        
        nid = nid[perm]
        
        self.mail_result['perm'] = perm
        self.mail_result['inv'] = inv.to(device)
        self.mail_result['mail_ts'] = mail_ts
        
        # prepare mem
        nid = all_nodes
        uni, inv = torch.unique(nid, return_inverse=True)
        perm = torch.arange(inv.size(0), dtype=inv.dtype, device=inv.device)
        perm = perm.new_full((uni.size(0),), -1)
        perm.scatter_reduce_(
            dim=0,
            index=inv,
            src=torch.arange(inv.size(0), device=inv.device),
            reduce="amax"
        )
        
        nid = nid[perm].contiguous()
        self.mem_result['perm'] = perm
        self.mem_result['inv'] = inv
        self.mem_result['nid_perm'] = nid
        
        # perpare msg
        if self.memory.partition:
            #cat the memory first
            pass
        else:
            if send_msg is not None:

                idx = torch.searchsorted(nid, push_msg)
                self.msg_result['push_idx'] = idx
                self.msg_result['push_nid_idx'] = nid[idx]
                
                idx = torch.searchsorted(nid, send_msg)
                self.msg_result['send_idx'] = idx
        # if thread_pool is not None:
        #     concurrent.futures.wait([self.prepare_input_future])

    def update_memory_and_send_optim(self, b: DGLBlock, length: int, rank: int, world_size: int, group, mem: torch.tensor = None, mail: torch.tensor = None, 
                               push_msg: torch.tensor = None, send_msg: torch.tensor = None, edge_feats: Optional[torch.Tensor] = None, node_dst=-1, event = None,
                               thread_pool = None, finetune_model = None, iteration_now = None
                               ):
        send_prepare_time = 0
        new_sort_time = 0
        attract_time = 0
        updated_mem_time = 0
        assign_mem_time = 0
        other_time = 0
        transfer_finetune = finetune_model is not None
        
        t1 = time.time()
        zytmp = time.perf_counter()
        device = b.device
        # torch.cuda.synchronize()
        all_nodes_unique, inv = self.precompute_result['all_nodes_unique'], self.precompute_result['inv']
        # all_nodes = b.srcdata['ID'][:length]
        # all_nodes_unique, inv = torch.unique(
            # all_nodes.cpu(), return_inverse=True)
        
        send_prepare_time += time.perf_counter() - zytmp
        zytmp = time.perf_counter()
        if mem is None:
            mem = self.memory.node_memory[all_nodes_unique].to(device)
        if mail is None:
            mail = self.memory.mailbox[all_nodes_unique].to(device)
        mem_ts = self.memory.node_memory_ts[all_nodes_unique].to(device)
        mail_ts = self.memory.mailbox_ts[all_nodes_unique].to(device)
        attract_time += time.perf_counter() - zytmp
        zytmp = time.perf_counter()
        extract_origin_data = dict()
        
        if self.args.target_node_stable:
            # usm = self.precompute_result['usm']
            stable_node_num = self.memory.stable_node_num[0].item()
            stable_node_idx = self.memory.stable_node_idx[:stable_node_num]
            self.last_stable_nodes = stable_node_idx
            
            # last batch 之前的 memory 还是需要进行 update 获取到最新的
            usm = torch.isin(all_nodes_unique, stable_node_idx, assume_unique=True, invert=True)
            sm = ~usm
            # self.last_stable_target_node_mask = usm

            print("Rank {} Iter {} Target Stable Nodes: {}/{}({}%)".format(
                rank, iteration_now, (~usm).sum().item(), all_nodes_unique.shape[0], (~usm).sum().item() / all_nodes_unique.shape[0] * 100))
            updated_memory = mem
            memory_extract = updated_memory[usm]
            # assert(memory_extract.shape[0] == mem.shape[0])
            
            extract_origin_data['memory_ts'] = mem_ts[sm]
            extract_origin_data['mail'] = mail[sm]
            extract_origin_data['mail_ts'] = mail_ts[sm]
            extract_origin_data['mask'] = sm

            new_mem = self.memory_updater(memory_extract, mail[usm], mem_ts[usm], mail_ts[usm])
            # stable_mem = self.stable_updater(mem[~usm], mail[~usm], mem_ts[~usm], mail_ts[~usm])
            updated_memory[usm] = new_mem
            # updated_memory[~usm] = stable_mem
            # if device.index == 0:
            #     haha
            # else:
            #     while True:
            #         pass
            
            with torch.no_grad():
                target_cos = F.cosine_similarity(new_mem, memory_extract, dim=1)
                stable_mask = target_cos > self.args.target_node_threshold
                stable_nodes = all_nodes_unique[usm][stable_mask.cpu()]
                # if iteration_now % 20 == 0:
                #     self.memory.stable_node_num[0] = 0
                # else:
                if iteration_now % 2 == 0:
                # if True:
                    self.memory.stable_node_num[0] = 0
                elif stable_nodes.numel() > 0:
                    # 从 target_stable_node 中加入 stable_nodes
                    updated_stable_node = torch.unique(torch.cat([stable_node_idx, stable_nodes]))
                    self.memory.stable_node_num[0] = torch.tensor([updated_stable_node.shape[0]], dtype=torch.long)
                    self.memory.stable_node_idx[:updated_stable_node.shape[0]] = updated_stable_node
            
        else:
            updated_memory = self.memory_updater(mem, mail, mem_ts, mail_ts)
        
        updated_mem_time += time.perf_counter() - zytmp
        zytmp = time.perf_counter()

        # print(f"Rank {rank} Memory Update Cosine Similarity: Mean {similarity.mean().item():.6f}, Min {similarity.min().item():.6f}, Max {similarity.max().item():.6f}")

        # if transfer_finetune:
        #     full_memory = updated_memory[inv]
        #     rst, mask = finetune_model.forward(b, self.counter, None, writeback=False, mem=full_memory)
        #     full_memory[mask] = rst
        #     finetune_model.last_full_memory = full_memory
        #     new_memory = full_memory.clone().detach()
        #     self.counter += 1
        #     # print(f"Rank {rank} finetune over")
        # else:
        #     new_memory = updated_memory.clone().detach()
        #     new_memory = new_memory[inv]
        
        if transfer_finetune and b.edges()[0].shape[0] > 0:
            full_memory = updated_memory[inv]
            rst, mask = finetune_model.forward(b, self.counter, None, writeback=False, mem=full_memory)
            full_memory[mask] = rst
            finetune_model.last_full_memory = full_memory
            new_memory = full_memory.clone().detach()
            self.counter += 1
            finetune_model.last_finetune = True
            # print(f"Rank {rank} finetune over")
        else:
            if finetune_model is not None:
                finetune_model.last_finetune = False
            new_memory = updated_memory.clone().detach()
            new_memory = new_memory[inv]
        
        assign_mem_time += time.perf_counter() - zytmp
        
        # ============== 👆 update memory ===================
        # mail_ts = mail_ts[inv]

        if thread_pool is not None:
            sends_thread1 = thread_pool.submit(
                self.process_and_send_mem_optim, b, new_memory, mail_ts, inv, edge_feats, length, send_msg, 
                    push_msg, event, rank, world_size, group, iteration_now, origin_data=extract_origin_data
            )
            other_time = .0
        else:
            sends_thread1, other_time = self.process_and_send_mem_optim(b, new_memory, mail_ts, inv, edge_feats, length, 
                                                                        send_msg, push_msg, event, rank, world_size, group, 
                                                                        iteration_now, origin_data=extract_origin_data)
        return updated_memory, all_nodes_unique, sends_thread1, send_prepare_time, new_sort_time, attract_time, updated_mem_time, assign_mem_time, other_time

    def process_and_send_mem_optim(self, b, new_memory, mail_ts, inv, edge_feats, length, send_msg, push_msg, event, rank, world_size, group, iteration_now, origin_data=None):
        nvtx.range_push("process_and_send_mem")
        all_nodes = b.srcdata['ID'][:length]
        device = b.device
        torch.cuda.set_device(device)
        train_loader_length = self.args.train_loader_length

        if send_msg is not None:
            push_idx = self.msg_result['push_idx']
            push_nid_idx = self.msg_result['push_nid_idx']

        process_stream = torch.cuda.Stream(device)
        push_mem_stream = torch.cuda.Stream(device)
        push_mail_stream = torch.cuda.Stream(device)
        
        with torch.cuda.stream(process_stream):
            zytmp = time.perf_counter()
            with torch.no_grad():
                last_updated_nid = all_nodes
                last_updated_memory = new_memory
                # last_updated_ts = mail_ts
                # last_updated_ts = b.srcdata['ts'][:length]
                last_updated_mail_ts = mail_ts[inv]

                # genereate mail
                split_chunks = 2
                if edge_feats is None:
                    # dummy edge features
                    edge_feats = torch.zeros(
                        last_updated_nid.shape[0] // split_chunks, self.dim_edge,
                        device=self.memory.device)

                # edge_feats = edge_feats.to(device)

                mem_src, mem_dst, *_ = last_updated_memory.tensor_split(split_chunks)
                src_mail = torch.cat([mem_src, mem_dst, edge_feats], dim=1)
                dst_mail = torch.cat([mem_dst, mem_src, edge_feats], dim=1)
                mail = torch.cat([src_mail, dst_mail],
                                dim=1).reshape(-1, src_mail.shape[1])
                
                perm = self.mail_result['perm']
                inv = self.mail_result['inv']

                if self.args.avg_finetune:
                    K = perm.size(0)
                    N, D = mail.size()
                    mail_agg = mail.new_zeros((K, D))
                    mail_agg.scatter_add_(0, inv[:, None].expand(-1, D), mail)
                    counts = torch.bincount(inv, minlength=K).to(mail.dtype)
                    mail = mail_agg / counts[:, None]
                else:
                    mail = mail[perm] # [num_unique, dim]
                mail_ts = self.mail_result['mail_ts'] # [num_unique]

                # prepare mem
                num_true_src_dst = last_updated_nid.shape[0] // split_chunks * 2
                # nid = last_updated_nid[:num_true_src_dst]
                memory = last_updated_memory[:num_true_src_dst]
                ts = last_updated_mail_ts[:num_true_src_dst]
                # the nid of mem and mail is different
                # after unique they are the same but perm is still different
                # uni, inv = torch.unique(nid, return_inverse=True)
                # perm = torch.arange(inv.size(0), dtype=inv.dtype, device=inv.device)
                # perm = inv.new_empty(uni.size(0)).scatter_(0, inv, perm)
                nid = self.mem_result['nid_perm']
                inv = self.mem_result['inv']
                perm = self.mem_result['perm']
                
                mem = memory[perm] # [num_unique, dim]
                mem_ts = ts[perm] # [num_unique]
                if self.args.target_node_stable and origin_data is not None:
                    mask = origin_data['mask']
                    mem_ts[mask] = origin_data['memory_ts']
                    # 如果按 batch 扩大两倍来看，mail 和 mail_ts 应该都不变
                    # 如果能获取最新消息，那么 mail 和 mail_ts 应该确实是当前 batch 所产生的
                    mail[mask] = origin_data['mail']
                    mail_ts[mask] = origin_data['mail_ts']

                # if device.index == 0:
                #     haha
                # else:
                #     while True:
                #         pass
                t4 = time.time()

                # TEST: move it to here
                if self.memory.partition:
                    # cat the memory first
                    pass
                else:
                    self.memory.mailbox_ts[nid] = mail_ts.to(self.memory.device)
                    self.memory.node_memory_ts[nid] = mem_ts.to(self.memory.device)
                    if send_msg is not None:
                        # idx = torch.searchsorted(nid, push_msg)
                        idx = self.msg_result['push_idx']
                        nid_idx = self.msg_result['push_nid_idx']
                        self.memory.node_memory[nid_idx] = mem[idx].to(self.memory.device)
                        self.memory.mailbox[nid_idx] = mail[idx].to(self.memory.device)
                    else:
                        self.memory.node_memory[nid] = mem.to(self.memory.device)
                        self.memory.mailbox[nid] = mail.to(self.memory.device)

                if send_msg is not None:
                    # idx = torch.searchsorted(nid, send_msg.to(device))
                    idx = self.msg_result['send_idx']
                    if event is not None:
                        event["memory_isend_start"].record()
                    dst = self._chain_next_rank()
                    # print(f"Rank {device.index} to {dst} start isend at iter {iteration_now} for {len(send_msg)} nodes")
                    sends_thread1 = self.memory.send_mem(mem[idx], mail[idx], rank, world_size, group, dst=dst, device=device)
                    self.send_memory_size += (mem[idx].numel() + mail[idx].numel())*mem.element_size()/1000/1000
                    if event is not None:
                        event["memory_isend_end"].record()
                    # self.memory.node_memory[nid[idx]] = mem[idx].to(self.memory.device)
                    # self.memory.mailbox[nid[idx]] = mail[idx].to(self.memory.device)
                else:
                    sends_thread1 = None
                
                # print(f"Train loader length: {train_loader_length}, Iteration now: {iteration_now}, Rank: {rank}")
                # if iteration_now < train_loader_length - world_size - 2:
                #     dst = (rank + 2) % world_size
                #     # sends_thread2 = threading.Thread(target=send_signal, args=(dst, stride_group, device))
                #     sends_thread2 = threading.Thread(target=send, args=(None, dst, stride_group, device))
                #     sends_thread2.start()
                #     # print(f"Rank {rank} send stride msg to Rank {dst}")

                # self.memory.epoch[rank] = iteration_now

                t5 = time.time()
        process_stream.synchronize()
        # torch.cuda.synchronize()
        other_time = time.perf_counter() - zytmp

        nvtx.range_pop()
        return sends_thread1, other_time


    def update_memory_and_send(self, b: DGLBlock, length: int, rank: int, world_size: int, group, mem: torch.tensor = None, mail: torch.tensor = None, 
                               push_msg: torch.tensor = None, send_msg: torch.tensor = None, edge_feats: Optional[torch.Tensor] = None, node_dst=-1, event = None,
                               thread_pool = None, finetune_model = None, iteration_now = None,
                               ):
        send_prepare_time = 0
        new_sort_time = 0
        attract_time = 0
        updated_mem_time = 0
        assign_mem_time = 0
        other_time = 0
        transfer_finetune = finetune_model is not None
        
        t1 = time.time()
        zytmp = time.perf_counter()
        device = b.device
        # torch.cuda.synchronize()
        all_nodes = b.srcdata['ID'][:length]
        all_nodes_unique, inv = torch.unique(
            all_nodes.cpu(), return_inverse=True)
        
        send_prepare_time += time.perf_counter() - zytmp
        new_sort_time += time.perf_counter() - zytmp
        zytmp = time.perf_counter()
        if mem is None:
            mem = self.memory.node_memory[all_nodes_unique].to(device)
        if mail is None:
            mail = self.memory.mailbox[all_nodes_unique].to(device)
        mem_ts = self.memory.node_memory_ts[all_nodes_unique].to(device)
        mail_ts = self.memory.mailbox_ts[all_nodes_unique].to(device)

        t2 = time.time()

        if getattr(self, "_ae_urgency", False) and iteration_now is not None:
            from depbloom_ae.measurements import profile_urgency
            updated_memory = profile_urgency(self.memory_updater, all_nodes_unique, send_msg,
                                             mem, mail, mem_ts, mail_ts)
        else:
            updated_memory = self.memory_updater(mem, mail, mem_ts, mail_ts)
        # logging.info(f"Iter[{iteration_now}] Rank[{rank}], input param: {mem.sum(), mail.sum(), mem_ts.sum(), mail_ts.sum()}, param sum {sum(p.sum() for p in self.memory_updater.parameters())}")

        # logging.info(f"Iter[{iteration_now}] Rank[{rank}], updated_memory sum: {updated_memory.sum()}")

        if transfer_finetune and b.edges()[0].shape[0] > 0:
            full_memory = updated_memory[inv]
            rst, mask = finetune_model.forward(b, self.counter, None, writeback=False, mem=full_memory)
            full_memory[mask] = rst
            finetune_model.last_full_memory = full_memory
            new_memory = full_memory.clone().detach()
            self.counter += 1
            # print(f"Rank {rank} finetune over")
        else:
            if finetune_model is not None:
                finetune_model.last_finetune = False
            new_memory = updated_memory.clone().detach()
            new_memory = new_memory[inv]
            
        
        # ============== 👆 update memory ===================
        # mail_ts = mail_ts[inv]

        if thread_pool is not None:
            sends_thread1 = thread_pool.submit(
                self.process_and_send_mem, b, new_memory, mail_ts, inv, edge_feats, length, send_msg, push_msg, event, rank, world_size, group
            )
            other_time = .0
        else:
            sends_thread1, other_time = self.process_and_send_mem(b, new_memory, mail_ts, inv, edge_feats, length, send_msg, push_msg, event, rank, world_size, group, iteration_now)
        return updated_memory, all_nodes_unique, sends_thread1, send_prepare_time, new_sort_time, attract_time, updated_mem_time, assign_mem_time, other_time

    def process_and_send_mem(self, b, new_memory, mail_ts, inv, edge_feats, length, send_msg, push_msg, event, rank, world_size, group, iteration_now=None):
        nvtx.range_push("process_and_send_mem")
        all_nodes = b.srcdata['ID'][:length]
        device = b.device
        torch.cuda.set_device(device)
        process_stream = torch.cuda.Stream(device)
        with torch.cuda.stream(process_stream):
            zytmp = time.perf_counter()
            with torch.no_grad():
                last_updated_nid = all_nodes
                last_updated_memory = new_memory
                # last_updated_ts = mail_ts
                last_updated_ts = b.srcdata['ts'][:length]
                last_updated_mail_ts = mail_ts[inv]

                # genereate mail
                split_chunks = 2
                if edge_feats is None:
                    # dummy edge features
                    edge_feats = torch.zeros(
                        last_updated_nid.shape[0] // split_chunks, self.dim_edge,
                        device=self.memory.device)

                edge_feats = edge_feats.to(device)
                # logging.info(f"Iter[{iteration_now}] Rank[{rank}], edge_feats sum: {edge_feats.sum()}, new memory sum: {new_memory.sum()}")

                src, dst, *_ = last_updated_nid.tensor_split(split_chunks)
                mem_src, mem_dst, *_ = last_updated_memory.tensor_split(split_chunks)
                src_mail = torch.cat([mem_src, mem_dst, edge_feats], dim=1)
                dst_mail = torch.cat([mem_dst, mem_src, edge_feats], dim=1)
                mail = torch.cat([src_mail, dst_mail],dim=1).reshape(-1, src_mail.shape[1])
                nid = torch.cat(
                    [src.unsqueeze(1), dst.unsqueeze(1)], dim=1).reshape(-1)
                # mail_ts = last_updated_ts
                src_mail_ts, dst_mail_ts, *_ = last_updated_ts.tensor_split(split_chunks)
                mail_ts = torch.cat(
                    [src_mail_ts.unsqueeze(1), dst_mail_ts.unsqueeze(1)], dim=1).reshape(-1)

                # find unique nid to update mailbox
                uni, inv = torch.unique(nid, return_inverse=True)
                perm = torch.arange(inv.size(0), device=inv.device)
                perm = perm.new_full((uni.size(0),), -1)
                perm.scatter_reduce_(
                    dim=0,
                    index=inv,
                    src=torch.arange(inv.size(0), device=inv.device),
                    reduce="amax"
                )

                if self.args.avg_finetune:
                    K = perm.size(0)
                    N, D = mail.size()
                    mail_agg = mail.new_zeros((K, D))
                    mail_agg.scatter_add_(0, inv[:, None].expand(-1, D), mail)
                    counts = torch.bincount(inv, minlength=K).to(mail.dtype)
                    mail = mail_agg / counts[:, None]
                else:
                    mail = mail[perm]
                
                nid = nid[perm]
                mail_ts = mail_ts[perm]

                # prepare mem
                num_true_src_dst = last_updated_nid.shape[0] // split_chunks * 2
                nid = last_updated_nid[:num_true_src_dst]
                memory = last_updated_memory[:num_true_src_dst]
                ts = last_updated_mail_ts[:num_true_src_dst]
                # the nid of mem and mail is different
                # after unique they are the same but perm is still different
                uni, inv = torch.unique(nid, return_inverse=True)
                perm = torch.arange(inv.size(0), dtype=inv.dtype, device=inv.device)
                perm = perm.new_full((uni.size(0),), -1)
                perm.scatter_reduce_(
                    dim=0,
                    index=inv,
                    src=torch.arange(inv.size(0), device=inv.device),
                    reduce="amax"
                )

                nid = nid[perm]
                mem = memory[perm]
                mem_ts = ts[perm]

                t4 = time.time()
                
                if self.memory.partition:
                    # cat the memory first
                    pass
                else:
                    self.memory.mailbox_ts[nid] = mail_ts.to(self.memory.device)
                    self.memory.node_memory_ts[nid] = mem_ts.to(self.memory.device)
                    if send_msg is not None:
                        idx = torch.searchsorted(nid, push_msg.to(device))
                        self.memory.node_memory[nid[idx]] = mem[idx].to(self.memory.device)
                        self.memory.mailbox[nid[idx]] = mail[idx].to(self.memory.device)
                    else:
                        self.memory.node_memory[nid] = mem.to(self.memory.device)
                        self.memory.mailbox[nid] = mail.to(self.memory.device)
                        
                if send_msg is not None:
                    # CPATH: idx 可提前完成
                    idx = torch.searchsorted(nid, send_msg.to(device))
                    if event is not None:
                        event["memory_isend_start"].record()
                    # logging.info(f"Iter[{iteration_now}] Rank[{rank}], send tensor: {mem[idx].sum()}, {mail[idx].sum()}")
                    # input()
                    dst = self._chain_next_rank()
                    dst = local_rank_to_global(dst)
                    print("===== Process {} send memory to {} at iter {} for {} nodes".format(
                        dist.get_rank(), dst, iteration_now, len(send_msg)))
                    sends_thread1 = self.memory.send_mem(mem[idx], mail[idx], rank, world_size, group, dst=dst, device=device)
                    self.send_memory_size += (mem[idx].numel() + mail[idx].numel())*mem.element_size()/1000/1000
                    if event is not None:
                        event["memory_isend_end"].record()
                    # self.memory.node_memory[nid[idx]] = mem[idx].to(self.memory.device)
                    # self.memory.mailbox[nid[idx]] = mail[idx].to(self.memory.device)
                else:
                    sends_thread1 = None
                        
                t5 = time.time()
        # process_stream.synchronize()
        # torch.cuda.synchronize()
        other_time = time.perf_counter() - zytmp

        nvtx.range_pop()
        return sends_thread1, other_time
    
    def prepare_input(self, b: DGLBlock, updated_memory: torch.tensor, 
                      overlap_nid: torch.tensor, input=None, finetune_module=None, 
                      val=False, iteration_now=None, stride_group=None, src_index=-1):
        device = b.device
        all_nodes = b.srcdata['ID']

        all_nodes_unique, _ = torch.unique(
            all_nodes, return_inverse=True)
        all_nodes_unique = all_nodes_unique.to('cpu')
        
        if input is None:
            pull_nodes = torch.from_numpy(np.setdiff1d(all_nodes_unique.numpy(), overlap_nid.numpy()))
            mem = self.memory.node_memory[pull_nodes].to(device)
            mem_ts = self.memory.node_memory_ts[pull_nodes].to(device)
            mail = self.memory.mailbox[pull_nodes].to(device)
            mail_ts = self.memory.mailbox_ts[pull_nodes].to(device)
            # print(pull_nodes.shape)
        else:
            pull_nodes, mem, mem_ts, mail, mail_ts = input
        
        new_memory = self.memory_updater(mem, mail, mem_ts, mail_ts)
        
        # 计算 memory 更新前后的余弦相似度
        if self.args.check_support_node_stable:
            cos = F.cosine_similarity(new_memory, mem, dim=1)
            # 尝试统计余弦相似度与 mem, mail, mem_ts, mail_ts 的相关性
            if device.index == 0:
                print("Rank{}, Cosine similarity stats - max: {:.4f}, min: {:.4f}, mean: {:.4f}".format(
                    device.index,
                    torch.max(cos).item(),
                    torch.min(cos).item(),
                    torch.mean(cos).item()
                ))
            
                # 对于 pull_nodes 和 cos 中的每个元素，写入对应的 self.node_cos (which is a dict with key: int, value: list)
                for i in range(pull_nodes.shape[0]):
                    idx = pull_nodes[i].item()
                    sim = cos[i].item()
                    if idx not in self.node_cos:
                        self.node_cos[idx] = []
                    self.node_cos[idx].append(sim)

        memory = torch.cat((updated_memory, new_memory), dim=0)
        nid = torch.cat((overlap_nid, pull_nodes), dim=0).to(device)
        sorted_res = torch.sort(nid)
        nid = sorted_res.values
        memory = memory[sorted_res.indices]

        if finetune_module is not None and finetune_module.last_finetune:
        # if finetune_module is not None:
            finetune_length = finetune_module.last_full_memory.shape[0]
            inv = torch.searchsorted(nid, all_nodes[finetune_length:])
            # b.srcdata['h'][:finetune_length] = finetune_module.last_full_memory
            if 'h' in b.srcdata:
                b.srcdata['h'] = torch.cat([
                    finetune_module.last_full_memory,
                    memory[inv]]) + self.memory_updater.node_feat_proj(b.srcdata['h'])

            else:
                b.srcdata['h'] = torch.cat([
                    finetune_module.last_full_memory,
                    memory[inv]
                ])
        else:
            inv = torch.searchsorted(nid, all_nodes)
            # print(f"Rank{device.index}, prepare input inv:", inv.sum(), memory.sum())
            if 'h' in b.srcdata:
                b.srcdata['h'] = memory[inv] +  self.memory_updater.node_feat_proj(b.srcdata['h'])
            else:
                b.srcdata['h'] = memory[inv]

    def prepare_input_optim(self, b: DGLBlock, updated_memory: torch.tensor, 
                            overlap_nid: torch.tensor, input=None, finetune_module=None, 
                            val=False, iteration_now=None, rank=-1, world_size=-1):
        device = b.device
        all_nodes = b.srcdata['ID']

        all_nodes_unique, _ = torch.unique(
            all_nodes, return_inverse=True)
        all_nodes_unique = all_nodes_unique.to('cpu')
        
        if input is None:
            pull_nodes = torch.from_numpy(np.setdiff1d(all_nodes_unique.numpy(), overlap_nid.numpy()))
            # TEST: no polling...
            # if self.args.critical_send_optim and not val:
            #     check_epoch = iteration_now - (world_size - 1)
            #     skip_index = (rank + world_size - 1) % world_size
            #     ready = torch.all(self.memory.epoch[:skip_index] >= check_epoch) \
            #                           and torch.all(self.memory.epoch[skip_index + 1:] >= check_epoch)
            #     while not ready:
            #         ready = torch.all(self.memory.epoch[:skip_index] >= check_epoch) \
            #                           and torch.all(self.memory.epoch[skip_index + 1:] >= check_epoch)
                    # print(f"Rank{device.index}, waiting for epoch {check_epoch} from rank {skip_index}")
            mem = self.memory.node_memory[pull_nodes].to(device)
            mem_ts = self.memory.node_memory_ts[pull_nodes].to(device)
            mail = self.memory.mailbox[pull_nodes].to(device)
            mail_ts = self.memory.mailbox_ts[pull_nodes].to(device)
            # mem = self.prepare_input_result['node_memory']
            # mem_ts = self.prepare_input_result['node_memory_ts']
            # mail = self.prepare_input_result['mail']
            # mail_ts = self.prepare_input_result['mail_ts']
            # print(pull_nodes.shape)
        else:
            pull_nodes, mem, mem_ts, mail, mail_ts = input
        
        # if self.args.target_node_stable and not val:
        if False:
            # with torch.no_grad():
            usm = torch.isin(
                pull_nodes, self.last_stable_nodes, assume_unique=True, invert=True)
            # self.last_stable_support_node_mask = usm[:1200]
            new_memory = mem
            new_memory[usm] = self.memory_updater(mem[usm], mail[usm], mem_ts[usm], mail_ts[usm])
            print("Rank {} Iter {} Support Stable Nodes: {}/{}({}%)".format(
                device.index, iteration_now, (~usm).sum().item(), pull_nodes.shape[0], (~usm).sum().item() / pull_nodes.shape[0] * 100))
            # new_memory[~usm] = self.stable_updater(mem[~usm], mail[~usm], mem_ts[~usm], mail_ts[~usm])
        else:
            new_memory = self.memory_updater(mem, mail, mem_ts, mail_ts)
        
        # 计算 memory 更新前后的余弦相似度
        if self.args.check_support_node_stable:
            cos = F.cosine_similarity(new_memory, mem, dim=1)
            # 尝试统计余弦相似度与 mem, mail, mem_ts, mail_ts 的相关性
            if device.index == 0:
                print("Rank{}, Cosine similarity stats - max: {:.4f}, min: {:.4f}, mean: {:.4f}".format(
                    device.index,
                    torch.max(cos).item(),
                    torch.min(cos).item(),
                    torch.mean(cos).item()
                ))
            
                # 对于 pull_nodes 和 cos 中的每个元素，写入对应的 self.node_cos (which is a dict with key: int, value: list)
                for i in range(pull_nodes.shape[0]):
                    idx = pull_nodes[i].item()
                    sim = cos[i].item()
                    if idx not in self.node_cos:
                        self.node_cos[idx] = []
                    self.node_cos[idx].append(sim)

        memory = torch.cat((updated_memory, new_memory), dim=0)
        nid = torch.cat((overlap_nid, pull_nodes), dim=0).to(device)
        sorted_res = torch.sort(nid)
        nid = sorted_res.values
        memory = memory[sorted_res.indices]

        # if finetune_module is not None:
        if finetune_module is not None and finetune_module.last_finetune:
            finetune_length = finetune_module.last_full_memory.shape[0]
            inv = torch.searchsorted(nid, all_nodes[finetune_length:])
            # b.srcdata['h'][:finetune_length] = finetune_module.last_full_memory
            if 'h' in b.srcdata:
                b.srcdata['h'] = torch.cat([
                    finetune_module.last_full_memory,
                    memory[inv]]) + self.memory_updater.node_feat_proj(b.srcdata['h'])

            else:
                b.srcdata['h'] = torch.cat([
                    finetune_module.last_full_memory,
                    memory[inv]
                ])
        else:
            inv = torch.searchsorted(nid, all_nodes)
            # print(f"Rank{device.index}, prepare input inv:", inv.sum(), memory.sum())
            if 'h' in b.srcdata:
                b.srcdata['h'] = memory[inv] +  self.memory_updater.node_feat_proj(b.srcdata['h'])
            else:
                b.srcdata['h'] = memory[inv]

    def get_updated_memory(self, b: DGLBlock, updated_memory: torch.tensor, mem, mail, mem_ts, mail_ts):
        memory = self.memory_updater(mem, mail, mem_ts, mail_ts)
        if 'h' in b.srcdata:
            b.srcdata['h'] += torch.cat((updated_memory, memory), dim=0)
        else:
            b.srcdata['h'] = torch.cat((updated_memory, memory), dim=0)
