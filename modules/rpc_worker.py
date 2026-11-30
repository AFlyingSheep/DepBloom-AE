import torch
import dgl
import time
import torch.nn as nn
from torch.multiprocessing import Event
from modules.util import recv, send, recv_req
import numpy as np
from modules.memory import Memory
from dgl.heterograph import DGLBlock
from dgl.utils.shared_mem import create_shared_mem_array, get_shared_mem_array
from modules.memory_updater import GRUMemeoryUpdater
from typing import Dict, List, Optional, Union
import torch.distributed as dist
import torch.distributed.rpc as rpc


class SharedMemory:
    def __init__(self):
        self.shared_updated_memory = create_shared_mem_array(
            "up_mem", (batch_size, dim_memory), dtype=torch.float32
        )


class RPCMemory(nn.Module):
    def __init__(
        self,
        local_rank,
        world_size,
        num_nodes,
        dim_edge,
        dim_memory,
        device,
        shared_memory,
        memory_device,
        kvstore_client,
        # queue,
        dim_node,
        dim_time,
        dim_embed,
    ):
        super(RPCMemory, self).__init__()
        # In another process
        self.memory = None
        self.num_nodes = num_nodes
        self.dim_edge = dim_edge
        self.dim_memory = dim_memory
        self.device = device
        self.shared_memory = shared_memory

        self.local_rank = local_rank
        self.world_size = world_size

        self.memory = Memory(
            num_nodes,
            dim_edge,
            dim_memory,
            memory_device,
            shared_memory,
            kvstore_client,
            use_speculate=True,
        )

        self.memory_updater = GRUMemeoryUpdater(
            dim_node, dim_edge, dim_time, dim_embed, dim_memory
        )

        # self.queue = queue
        self.test_tensor = torch.ones((4, 3), requires_grad=True)

    def forward(self, x):
        return self.memory

    # def rpc_update_and_send(self, b, length):
    def update_memory_and_send(
        self,
        # b,
        device,
        all_nodes: torch.tensor,
        last_updated_ts: torch.tensor,
        rank: int,
        world_size: int,
        group,
        mem: torch.tensor = None,
        mail: torch.tensor = None,
        push_msg: torch.tensor = None,
        send_msg: torch.tensor = None,
        edge_feats: Optional[torch.Tensor] = None,
        node_dst=-1,
        idx_idx=None,
        event=None,
    ):

        t1 = time.time()
        zytmp = time.perf_counter()
        # device = b.device
        # all_nodes = b.srcdata["ID"][:length]
        all_nodes_unique, inv = torch.unique(all_nodes.cpu(), return_inverse=True)
        torch.cuda.synchronize()
        # send_prepare_time += time.perf_counter() - zytmp

        zytmp = time.perf_counter()
        reverse_idx = torch.argsort(idx_idx) if idx_idx is not None else None
        torch.cuda.synchronize()
        # new_sort_time += time.perf_counter() - zytmp

        # print("Inv shape: {}, idx_idx shape: {}".format(inv.shape, idx_idx.shape if idx_idx is not None else None))
        # print("All node unique:{}".format(all_nodes_unique[:50]))
        # print("len all nodes unique: {}".format(all_nodes_unique.shape))
        need_to_change = True
        zytmp = time.perf_counter()
        if mem is None:
            mem = self.memory.node_memory[all_nodes_unique].to(device)
            need_to_change = False
        if mail is None:
            mail = self.memory.mailbox[all_nodes_unique].to(device)
        # print("mem ts.device: ", self.memory.node_memory_ts.device)
        if reverse_idx is not None:
            mem_ts = self.memory.node_memory_ts[all_nodes_unique][reverse_idx].to(
                device
            )  # src device: cpu
            mail_ts = self.memory.mailbox_ts[all_nodes_unique][reverse_idx].to(device)
        else:
            mem_ts = self.memory.node_memory_ts[all_nodes_unique].to(
                device
            )  # src device: cpu
            mail_ts = self.memory.mailbox_ts[all_nodes_unique].to(device)
        torch.cuda.synchronize()
        # attract_time += time.perf_counter() - zytmp
        t2 = time.time()

        zytmp = time.perf_counter()
        updated_memory = self.memory_updater(mem, mail, mem_ts, mail_ts)
        torch.cuda.synchronize()
        # updated_mem_time += time.perf_counter() - zytmp

        zytmp = time.perf_counter()
        new_memory = updated_memory.clone().detach()
        if need_to_change and idx_idx is not None:
            inv = idx_idx[inv]

        new_memory = new_memory[inv]
        torch.cuda.synchronize()
        # assign_mem_time += time.perf_counter() - zytmp

        # ============== 👆 update memory ===================
        # mail_ts = mail_ts[inv]

        t3 = time.time()
        zytmp = time.perf_counter()
        with torch.no_grad():
            last_updated_nid = all_nodes
            last_updated_memory = new_memory
            # last_updated_ts = mail_ts
            # last_updated_ts = b.srcdata["ts"][:length]
            last_updated_mail_ts = mail_ts[inv]

            # genereate mail
            split_chunks = 2
            if edge_feats is None:
                # dummy edge features
                edge_feats = torch.zeros(
                    last_updated_nid.shape[0] // split_chunks,
                    self.dim_edge,
                    device=self.memory.device,
                )

            edge_feats = edge_feats.to(device)

            src, dst, *_ = last_updated_nid.tensor_split(split_chunks)
            mem_src, mem_dst, *_ = last_updated_memory.tensor_split(split_chunks)
            src_mail = torch.cat([mem_src, mem_dst, edge_feats], dim=1)
            dst_mail = torch.cat([mem_dst, mem_src, edge_feats], dim=1)
            mail = torch.cat([src_mail, dst_mail], dim=1).reshape(-1, src_mail.shape[1])
            nid = torch.cat([src.unsqueeze(1), dst.unsqueeze(1)], dim=1).reshape(-1)
            # mail_ts = last_updated_ts
            src_mail_ts, dst_mail_ts, *_ = last_updated_ts.tensor_split(split_chunks)
            mail_ts = torch.cat(
                [src_mail_ts.unsqueeze(1), dst_mail_ts.unsqueeze(1)], dim=1
            ).reshape(-1)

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

        torch.cuda.synchronize()
        # other_time += time.perf_counter() - zytmp

        if send_msg is not None:
            idx = torch.searchsorted(nid, send_msg.to(device))
            # iiddxx = mem[idx]
            # print(send_msg.shape[0] / nid.shape[0])
            # print("=====Process {} send memory's shape {}, to {}, group {}"
            #       .format(rank, [mem[idx].shape, mail[idx].shape], node_dst, group))
            # send mem in a new thread
            # 统计一下，发送 memory 的数据量
            sends_size = mem[idx].numel() + mail[idx].numel()
            # print("Sends's type: {}, size: {}".format(mem[idx].dtype, sends_size))
            if event is not None:
                event["memory_isend_start"].record()
            sends_thread = self.memory.send_mem(
                mem[idx], mail[idx], rank, world_size, group, dst=node_dst
            )
            if event is not None:
                event["memory_isend_end"].record()
            # self.memory.node_memory[nid[idx]] = mem[idx].to(self.memory.device)
            # self.memory.mailbox[nid[idx]] = mail[idx].to(self.memory.device)
            return (
                updated_memory,
                all_nodes_unique,
                sends_thread,
            )
        else:
            return (
                updated_memory,
                all_nodes_unique,
                None,
            )

    def prepare_input_combine(
        self, srcdata_id, device, updated_memory, overlap_nid, input=None
    ):
        all_nodes = srcdata_id
        all_nodes_unique, _ = torch.unique(all_nodes.cpu(), return_inverse=True)

        if input is None:
            pull_nodes = torch.from_numpy(
                np.setdiff1d(all_nodes_unique.numpy(), overlap_nid.numpy())
            )
            mem = self.memory.node_memory[pull_nodes].to(device)
            mem_ts = self.memory.node_memory_ts[pull_nodes].to(device)
            mail = self.memory.mailbox[pull_nodes].to(device)
            mail_ts = self.memory.mailbox_ts[pull_nodes].to(device)
            # print(pull_nodes.shape)
        else:
            pull_nodes, mem, mem_ts, mail, mail_ts = input

        new_memory = self.memory_updater(mem, mail, mem_ts, mail_ts)
        memory = torch.cat((updated_memory, new_memory), dim=0)
        nid = torch.cat((overlap_nid, pull_nodes), dim=0).to(device)
        sorted_res = torch.sort(nid)
        nid = sorted_res.values
        memory = memory[sorted_res.indices]

        inv = torch.searchsorted(nid, all_nodes)
        return memory[inv]

    def prepare_input(self, b, updated_memory, overlap_nid, input=None):
        device = b.device
        all_nodes = b.srcdata["ID"]

        all_nodes_unique, _ = torch.unique(all_nodes.cpu(), return_inverse=True)

        if input is None:
            pull_nodes = torch.from_numpy(
                np.setdiff1d(all_nodes_unique.numpy(), overlap_nid.numpy())
            )
            mem = self.memory.node_memory[pull_nodes].to(device)
            mem_ts = self.memory.node_memory_ts[pull_nodes].to(device)
            mail = self.memory.mailbox[pull_nodes].to(device)
            mail_ts = self.memory.mailbox_ts[pull_nodes].to(device)
            # print(pull_nodes.shape)
        else:
            pull_nodes, mem, mem_ts, mail, mail_ts = input

        new_memory = self.memory_updater(mem, mail, mem_ts, mail_ts)
        memory = torch.cat((updated_memory, new_memory), dim=0)
        nid = torch.cat((overlap_nid, pull_nodes), dim=0).to(device)
        sorted_res = torch.sort(nid)
        nid = sorted_res.values
        memory = memory[sorted_res.indices]

        inv = torch.searchsorted(nid, all_nodes)
        if "h" in b.srcdata:
            return memory[inv] + self.memory_updater.node_feat_proj(b.srcdata["h"])
        else:
            return memory[inv]


worker_send_thread = None
rpc_memory = None
groups = []
global_test_tensor = None
global_device = None


def init_rpc_worker(
    local_rank,
    world_size,
    num_nodes,
    dim_node,
    dim_edge,
    dim_memory,
    dim_time,
    dim_embed,
    device,
    shared_memory,
    memory_device,
    kvstore_client,
    batch_size=1,
    findOverlap_loader: torch.utils.data.DataLoader = None,
    # queue,
):
    global rpc_memory
    global groups
    global global_device
    global_device = device
    torch.cuda.set_device(global_device)
    rpc_memory = RPCMemory(
        local_rank,
        world_size,
        num_nodes,
        dim_edge,
        dim_memory,
        device,
        shared_memory,
        memory_device,
        kvstore_client,
        # queue,
        dim_node,
        dim_time,
        dim_embed,
    ).to(device)
    # rpc_memory.memory_updater = GRUMemeoryUpdater(
    #     dim_node, dim_edge, dim_time, dim_embed, dim_memory
    # )

    rpc_memory.memory.findOverlapMem(
        findOverlap_loader, batch_size * 2, local_rank, world_size
    )

    for i in range(world_size):
        g = dist.new_group([i, (i + 1) % world_size])
        groups.append(g)

    # print("[RPC Worker] RPC Memory Worker initialized.")
    return "[RPC Worker] RPC Memory Worker initialized."


def get_remote_model_rref():
    global rpc_memory
    global global_device
    torch.cuda.set_device(global_device)
    return rpc.RRef(rpc_memory)
    # return rpc_memory


def get_remote_model_parameters_rref():
    # return rpc_memory.parameters()
    global rpc_memory
    global global_device
    torch.cuda.set_device(global_device)
    return [rpc.RRef(p) for p in rpc_memory.parameters()]
    # return rpc_memory


def get_remote_memory_updater_rref():
    global rpc_memory
    global global_device
    torch.cuda.set_device(global_device)
    # return rpc.RRef(rpc_memory.memory_updater)
    return rpc_memory.memory_updater


def get_remote_model():
    global rpc_memory
    global global_device
    torch.cuda.set_device(global_device)
    return rpc_memory


def get_memory_updater_gradients():
    global rpc_memory
    global global_device
    torch.cuda.set_device(global_device)
    p = rpc_memory.memory_updater.updater.weight_hh
    print(p, "requires_grad=", p.requires_grad, "is_leaf=", p.is_leaf, "grad=", p.grad)
    # print(rpc_memory.memory_updater.updater.weight_hh.grad)
    # return [p for p in rpc_memory.memory_updater.parameters()]


def start(
    iteration_now,
    train_loader_length,
    # b,
    update_length: int,
    all_nodes: torch.tensor,
    # all_nodes_meta,
    # all_all_nodes: torch.tensor,
    last_updated_ts: torch.tensor,
    target_edge_features,
):
    global worker_send_thread
    global rpc_memory
    global global_device
    torch.cuda.set_device(global_device)

    # func, args = all_nodes_meta
    # all_nodes = func(*args)
    local_rank = rpc_memory.local_rank
    world_size = rpc_memory.world_size

    if worker_send_thread is not None:
        worker_send_thread.join()

    use_memory = rpc_memory.dim_memory > 0
    if use_memory:
        idx = (local_rank - 1 + world_size) % world_size
        mem, mail, recv_size, idx_idx, _, _, _, _, _, _ = rpc_memory.memory.recv_mem(
            iteration_now,
            local_rank,
            world_size,
            rpc_memory.device,
            groups[idx],
        )

        push_msg, send_msg = (
            rpc_memory.memory.push_msg[iteration_now // world_size],
            rpc_memory.memory.send_msg[iteration_now // world_size],
        )

        if iteration_now + 1 + rpc_memory.world_size == int(train_loader_length):
            push_msg, send_msg = None, None
        idx = local_rank

        (
            updated_memory,
            overlap_nid,
            worker_send_thread,
        ) = rpc_memory.update_memory_and_send(
            rpc_memory.device,
            all_nodes[:update_length],
            last_updated_ts,
            local_rank,
            world_size,
            groups[idx],
            mem,
            mail,
            push_msg,
            send_msg,
            edge_feats=target_edge_features,
        )

        # all_updated_memory = rpc_memory.prepare_input_combine(
        #     all_all_nodes,
        #     rpc_memory.device,
        #     updated_memory,
        #     overlap_nid,
        # )

    # rpc_memory.queue.put((updated_memory, overlap_nid))
    return updated_memory, overlap_nid
    # return all_updated_memory


# def eval_start():
#     global rpc_memory
#     sign = True
#     flag = False
#     sends_thread = None
#     flag = False
#     rank = rpc_memory.local_rank
#     world_size = rpc_memory.world_size

#     if sends_thread != None:
#         sends_thread.join()
#     if rank != 0 or flag:
#         src = (rank-1+world_size)%world_size
#         idx = src
#         recv(None, src, groups[idx])

start_send_thread = None

# def start_send(
#     nid, device, mem, mail, rank, world_size, group_idx,
# ):
#     if send_msg is not None:
#         idx = torch.searchsorted(nid, send_msg.to(device))
#         # iiddxx = mem[idx]
#         # print(send_msg.shape[0] / nid.shape[0])
#         # print("=====Process {} send memory's shape {}, to {}, group {}"
#         #       .format(rank, [mem[idx].shape, mail[idx].shape], node_dst, group))
#         # send mem in a new thread
#         # 统计一下，发送 memory 的数据量
#         sends_size = mem[idx].numel() + mail[idx].numel()
#         # print("Sends's type: {}, size: {}".format(mem[idx].dtype, sends_size))
#         if event is not None:
#             event["memory_isend_start"].record()
#         start_send_thread = self.memory.send_mem(mem[idx], mail[idx], rank, world_size, group, dst=node_dst)
#         if event is not None:
#             event["memory_isend_end"].record()
#         # self.memory.node_memory[nid[idx]] = mem[idx].to(self.memory.device)
#         # self.memory.mailbox[nid[idx]] = mail[idx].to(self.memory.device)


def rpc_prepare_input(b, updated_memory, overlap_nid):
    global rpc_memory
    return rpc_memory.prepare_input(b, updated_memory, overlap_nid)


def rpc_memory_updater_forward(mem, mail, mem_ts, mail_ts):
    global rpc_memory
    return rpc_memory.memory_updater.forward(mem, mail, mem_ts, mail_ts)


def get_model_memory():
    global rpc_memory
    return rpc_memory.memory


def print_rpc_model():
    global rpc_memory
    print("hihi", rpc_memory)


def print_model_updater_param():
    global rpc_memory
    print("[RPC] updater:", rpc_memory.memory_updater.updater.weight_hh)


def get_global_test_tensor_grad():
    global rpc_memory
    print(
        rpc_memory.test_tensor,
        "requires_grad=",
        rpc_memory.test_tensor.requires_grad,
        "is_leaf=",
        rpc_memory.test_tensor.is_leaf,
        "grad=",
        rpc_memory.test_tensor.grad,
    )

# def update_memory_updater(params):
#     global rpc_memory
#     for old_param, new_param in zip(rpc_memory.memory_updater.parameters(), params):
#         old_param.data.copy_(new_param.data)

def update_memory_updater(state_dict):
    global rpc_memory
    rpc_memory.memory_updater.load_state_dict(state_dict)
  

def test_change_tensor(t):
    t[0][0] = 31415
    print("Before execute:", t)
