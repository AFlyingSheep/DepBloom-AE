import logging
import os
import random
import time
import gc
from typing import List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
from dgl.heterograph import DGLBlock
from dgl.utils.shared_mem import create_shared_mem_array, get_shared_mem_array


def push_model(model, model_data):
    i = 0
    for param in model.parameters():
        model_data[i][:] = param.data[:].to('cpu')
        i += 1

def pull_model(model, model_data, device):
    i = 0
    for param in model.parameters():
        param.data[:] = model_data[i][:].to(device)
        i += 1

def resolve_global_rank(rank: int) -> int:
    if rank is None:
        raise ValueError("rank must not be None")
    world_size = dist.get_world_size()
    if rank < 0 or rank >= world_size:
        raise ValueError(f"rank {rank} is out of range for world_size {world_size}")
    return rank


def _current_global_rank() -> int:
    return dist.get_rank()

# 下面默认 target rank 已经是 global rank 了
def send(tensors: list, target: int, group: object = None, device = None):
    if device is not None:
        torch.cuda.set_device(device=device)
    stream = torch.cuda.Stream(device=device)
    target = resolve_global_rank(target)
    if target == _current_global_rank():
        return
    if tensors == None:
        with torch.cuda.Stream(stream):
            tensors = [torch.tensor([_current_global_rank()], device=device)]
            ops = [dist.P2POp(dist.isend, tensor, target, group) for tensor in tensors]
            reqs = dist.batch_isend_irecv(ops)
    else:
        with torch.cuda.Stream(stream):
            ops = []
            for tensor in tensors:
                ops.append(dist.P2POp(dist.isend, tensor, target, group))
            reqs = dist.batch_isend_irecv(ops)

def send_signal(target: int, group: object = None, device = None):
    if device is not None:
        torch.cuda.set_device(device=device)
    stream = torch.cuda.Stream(device=device)
    target = resolve_global_rank(target)
    if target == _current_global_rank():
        return
    with torch.cuda.Stream(stream):
        tensor = torch.tensor([0], device=device)
        req = dist.isend(tensor, target, group)

def recv_signal(target: int, group: object = None, device = None):
    if device is not None:
        torch.cuda.set_device(device=device)
    stream = torch.cuda.Stream(device=device)
    target = resolve_global_rank(target)
    if target == _current_global_rank():
        return
    with torch.cuda.Stream(stream):
        tensor = torch.tensor([0], device=device)
        req = dist.irecv(tensor, target, group)
        req.wait()

def send_async(tensors: list, rank: int, target: int, group: object = None, device = None):
    if device is not None:
        torch.cuda.set_device(device=device)
    
    stream = torch.cuda.Stream(device=device)
    target = resolve_global_rank(target)
    if tensors is None:
        with torch.cuda.stream(stream):
            tensor = torch.tensor([rank]).to(f'cuda:{rank}')
            req = dist.isend(tensor, target, group)
            reqs = [req]
    else:
        with torch.cuda.stream(stream):
            ops = []
            for tensor in tensors:
                ops.append(dist.P2POp(dist.isend, tensor, target, group))
            reqs = dist.batch_isend_irecv(ops)
    return reqs
    
def recv(tensors: list, target: int, group: object = None, device = None):
    if device is not None:
        torch.cuda.set_device(device=device)
    target = resolve_global_rank(target)
    if target == _current_global_rank():
        return
    if tensors == None:
        tensors = [torch.tensor([_current_global_rank()], device=device)]
        ops = [dist.P2POp(dist.irecv, tensor, target, group) for tensor in tensors]
        reqs = dist.batch_isend_irecv(ops)
        for req in reqs:
            req.wait()
        return True
    else:
        ops = []
        for tensor in tensors:
            ops.append(dist.P2POp(dist.irecv, tensor, target, group))
        reqs = dist.batch_isend_irecv(ops)
        for req in reqs:
            req.wait()

def recv_req(tensors: list, target: int, group: object = None):
    target = resolve_global_rank(target)
    ops = []
    for tensor in tensors:
        ops.append(dist.P2POp(dist.irecv, tensor, target, group))
    reqs = dist.batch_isend_irecv(ops)
    return reqs
    

def load_feat(dataset: str, data_dir: Optional[str] = None,
              shared_memory: bool = False, local_rank: int = 0, rank: int = 0, local_world_size: int = 1,
              memmap: bool = False, load_node: bool = True, load_edge: bool = True, local_group=None):
    """
    Loads the node and edge features for the given dataset.

    NB: either node_feats or edge_feats can be None, but not both.

    Args:
        dataset: the name of the dataset.
        data_dir: the directory where the dataset is stored.
        shared_memory: whether to use shared memory.
        local_rank: the local rank of the process.
        local_world_size: the local world size of the process.
        memmap (bool): whether to use memmap.
        load_node (bool): whether to load node features.
        load_edge (bool): whether to load edge features.

    Returns:
        node_feats: the node features. (None if not available)
        edge_feats: the edge features. (None if not available)
    """

    dataset_path = os.path.join(data_dir, dataset)
    node_feat_path = os.path.join(dataset_path, 'node_features.npy')
    edge_feat_path = os.path.join(dataset_path, 'edge_features.npy')

    if not os.path.exists(node_feat_path) and \
            not os.path.exists(edge_feat_path):
        raise ValueError("Both {} and {} do not exist".format(
            node_feat_path, edge_feat_path))

    mmap_mode = "r+" if memmap else None

    node_feats = None
    edge_feats = None
    if not shared_memory or (shared_memory and local_rank == 0):
        if os.path.exists(node_feat_path) and load_node:
            node_feats = np.load(
                node_feat_path, mmap_mode=mmap_mode, allow_pickle=False)
            if not memmap:
                node_feats = torch.from_numpy(node_feats)

        if os.path.exists(edge_feat_path) and load_edge:
            edge_feats = np.load(
                edge_feat_path, mmap_mode=mmap_mode, allow_pickle=False)
            if not memmap:
                edge_feats = torch.from_numpy(edge_feats)

    if shared_memory:
        node_feats_shm, edge_feats_shm = None, None
        memory_prefix = ""
        world_size = dist.get_world_size()
        if local_world_size < world_size:
            memory_prefix = f"group{dist.get_rank()//local_world_size}_"
        if local_rank == 0:
            if node_feats is not None:
                node_feats = node_feats.to(torch.float32)
                node_feats_shm = create_shared_mem_array(
                    f"{memory_prefix}node_feats", node_feats.shape, node_feats.dtype)
                node_feats_shm[:] = node_feats[:]
            if edge_feats is not None:
                edge_feats = edge_feats.to(torch.float32)
                edge_feats_shm = create_shared_mem_array(
                    f"{memory_prefix}edge_feats", edge_feats.shape, edge_feats.dtype)
                edge_feats_shm[:] = edge_feats[:]
            # broadcast the shape and dtype of the features
            node_feats_shape = node_feats.shape if node_feats is not None else None
            edge_feats_shape = edge_feats.shape if edge_feats is not None else None
            shapes = [node_feats_shape, edge_feats_shape]
            # dist.barrier()
                    
            torch.distributed.broadcast_object_list(
                shapes, src=0)

        if local_rank != 0:
            # dist.barrier()
            shapes = [None, None]
            torch.distributed.broadcast_object_list(
                shapes, src=0)
            node_feats_shape, edge_feats_shape = shapes
            if node_feats_shape is not None:
                node_feats_shm = get_shared_mem_array(
                    f"{memory_prefix}node_feats", node_feats_shape, torch.float32)
            if edge_feats_shape is not None:
                edge_feats_shm = get_shared_mem_array(
                    f"{memory_prefix}edge_feats", edge_feats_shape, torch.float32)

        torch.distributed.barrier()
        if node_feats_shm is not None:
            logging.info("rank {} node_feats_shm shape {}".format(
                local_rank, node_feats_shm.shape))

        if edge_feats_shm is not None:
            logging.info("rank {} edge_feats_shm shape {}".format(
                local_rank, edge_feats_shm.shape))

        return node_feats_shm, edge_feats_shm

    return node_feats, edge_feats


def save_memory(model):
    node_memory = model.memory.node_memory.clone()
    node_memory_ts = model.memory.node_memory_ts.clone()
    mailbox = model.memory.mailbox.clone()
    mailbox_ts = model.memory.mailbox_ts.clone()
    return (node_memory, node_memory_ts, mailbox, mailbox_ts)


def put_memory(input, model):
    node_memory, node_memory_ts, mailbox, mailbox_ts = input
    model.memory.node_memory[:] = node_memory[:]
    model.memory.node_memory_ts[:] = node_memory_ts[:]
    model.memory.mailbox[:] = mailbox[:]
    model.memory.mailbox_ts[:] = mailbox_ts[:]
    
def detach_mfgs(mfgs):
    for mfg in mfgs:
        for b in mfg:
            b.srcdata['h'] = b.srcdata['h'].detach()

def dist_print(*args, **kwargs):
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    for i in range(world_size):
        if i == rank:
            print(f"[Rank {rank}]", *args, **kwargs)
        dist.barrier()
