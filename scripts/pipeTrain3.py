import argparse
import csv
import itertools
import logging
import math
import os
import json
import random
import threading
import time
from venv import create
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import pdb
import sys
import torch.distributed as dist

# from torch_cka import CKA
import torch
import numpy as np
import random
import dgl

import faulthandler, signal
faulthandler.register(signal.SIGUSR1, all_threads=True)

def debug_on_error(exctype, value, tb):
    if os.environ.get("PIPETGL_REFERENCE_METRICS") == "1":
        sys.__excepthook__(exctype, value, tb)
        return
    rank = dist.get_rank()
    local_rank = int(os.environ['LOCAL_RANK'])
    print(f"[Rank {rank}] Caught exception: {value}")

    if local_rank == 0:
        pdb.post_mortem(tb)
    else:
        # 其他 rank 不进入调试，避免挂死
        while True:
            time.sleep(1)
        return
    pdb.post_mortem(tb)
    
def trigger_debugger(device, rank=0):
    if device.index == rank:
        hahahahha
    else:
        while True:
            pass

sys.excepthook = debug_on_error

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    dgl.random.seed(seed)
    dgl.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.enabled = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

import concurrent
import torch.distributed.autograd
path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# 设置环境变量，可见显卡为 2,3,4,5
# os.environ["CUDA_VISIBLE_DEVICES"] = "4,5,6,7"
# os.environ["CUDA_VISIBLE_DEVICES"] = "1,2,3,4,5,6,7"
os.environ["CUDA_LAUNCH_BLOCKING"] = "0"
os.environ["OMP_NUM_THREADS"] = "8"
sys.path.append(path)
sys.path.append(os.path.join(path, 'modules'))
import faulthandler
import faulthandler, signal

import numpy as np
import torch
import torch.distributed as dist
import torch.nn
import torch.nn.parallel
import torch.utils.data
import queue
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import BatchSampler, SequentialSampler
from tqdm import tqdm
from torch.multiprocessing import Process, Queue, Event
from dgl.utils.shared_mem import create_shared_mem_array, get_shared_mem_array
import torch.multiprocessing as mp

import gnnflow.cache as caches
from modules.cache import Cache
from config import get_default_config
from gnnflow.data import (EdgePredictionDataset,
                          RandomStartBatchSampler, default_collate_ndarray)
from modules.tgnn import TGNN
from modules.sampler import DistributedBatchSampler, SubChainDistributedBatchSampler, SubChainOverlapBatchSampler, SubChainReorderSampler, MetisMinCutStrategy, SequentialBatchAssignStrategy, GreedyTopNWindowSplitStrategy, FixedWindowSplitStrategy
from gnnflow.models.dgnn import DGNN
from gnnflow.models.gat import GAT
from gnnflow.models.graphsage import SAGE
from gnnflow.temporal_sampler import TemporalSampler
from gnnflow.utils import (DstRandEdgeSampler, EarlyStopMonitor,
                           build_dynamic_graph, get_pinned_buffers,
                           get_project_root_dir, load_dataset,
                           mfgs_to_cuda)
from modules.util import detach_mfgs, push_model, pull_model, load_feat, dist_print
from modules.FetchClient import FetchClient, startFetchClient
from modules.SendClient import SendClient, startSendClient
from modules.IOProcess import start_IOProcess
from concurrent.futures import ThreadPoolExecutor, as_completed

from finetune import FineTuneMemory

from torch.distributed.autograd import backward as dist_backward
from torch.distributed.autograd import get_gradients
import torch.distributed.autograd as dist_autograd
from torch.distributed.optim import DistributedOptimizer
import torch.distributed.rpc as rpc
from torch import optim
# import torch.autograd.profiler as profiler
from torch.profiler import profile, record_function, ProfilerActivity
from torch.multiprocessing.reductions import reduce_tensor

import rpc_worker
from torch.cuda import nvtx
# torch.autograd.set_detect_anomaly(True)

_thread_local = threading.local()

class DummyCtx:
    def __enter__(self): return None
    def __exit__(self, *args): pass

datasets = ['REDDIT', 'GDELT', 'LASTFM', 'MAG', 'MOOC', 'WIKI', 'WIKI_TALK', 'TEST']
model_names = ['TGNN']
cache_names = sorted(name for name in caches.__dict__
                     if not name.startswith("__")
                     and callable(caches.__dict__[name]))

parser = argparse.ArgumentParser()
parser.add_argument("--model", choices=model_names, default='TGNN',
                    help="model architecture" + '|'.join(model_names))
parser.add_argument("--data", choices=datasets, default='REDDIT',
                    help="dataset:" + '|'.join(datasets))
parser.add_argument("--epoch", help="maximum training epoch",
                    type=int, default=50)
parser.add_argument("--batch-size", type=int, default=-1)
parser.add_argument("--lr", help='learning rate', type=float, default=0.0001)
parser.add_argument("--num-workers", help="num workers for dataloaders",
                    type=int, default=1)
parser.add_argument("--num-chunks", help="number of chunks for batch sampler",
                    type=int, default=1)
parser.add_argument("--print-freq", help="print frequency",
                    type=int, default=1000)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--ingestion-batch-size", type=int, default=10000000,
                    help="ingestion batch size")
parser.add_argument("--edge-cache-ratio", type=float, default=0,
                    help="cache ratio for edge feature cache")
parser.add_argument("--node-cache-ratio", type=float, default=0,
                    help="cache ratio for node feature cache")
parser.add_argument("--snapshot-time-window", type=float, default=0,
                    help="time window for sampling")
parser.add_argument("--cache", choices=cache_names, default='LRUCache', help="feature cache:" +
                    '|'.join(cache_names))
parser.add_argument("--lazy-cycle", type=int, default=1)
# parser.add_argument("--self-stable-node", action='store_true', default=False)
# parser.add_argument("--check-embedding-stable", action='store_true', default=False)

parser.add_argument("--thread-overlap", action='store_true', default=True)
parser.add_argument("--thread-overlap-sample", action='store_true', default=True)
parser.add_argument("--thread-overlap-memory-send", action='store_true', default=False)

# in_batch_finetune and transfer_finetune can't be set true simultaneously
parser.add_argument("--in-batch-finetune", action='store_true', default=False)
parser.add_argument("--transfer-finetune", action='store_true', default=False)

parser.add_argument("--mini-batch-split", type=int, default=4)

# avg_finetune only can be set true when transfer_finetune is true
parser.add_argument("--avg-finetune", action='store_true', default=False)

# warning: this optimization will use multi-thread parallel, so make sure thread_overlap is True.
parser.add_argument("--critical-recv-optim", action='store_true', default=False)
parser.add_argument("--critical-send-optim", action='store_true', default=False)

parser.add_argument("--ncu-profiling", action='store_true', default=False)

# parser.add_argument("--target-overlap", action='store_true', default=False)
parser.add_argument("--check-support-node-stable", action='store_true', default=False)
parser.add_argument("--support-node-stable", action='store_true', default=False)
parser.add_argument("--support-node-threshold", type=float, default=0.90)

parser.add_argument("--target-node-stable", action='store_true', default=False)
parser.add_argument("--target-node-threshold", type=float, default=-2)

parser.add_argument("--pre-computing-memory", action='store_true', default=True)
parser.add_argument("--sub-chain-num", type=int, default=2)
parser.add_argument("--sync-round", type=int, default=4)
parser.add_argument("--sub-chain-partition", type=str, default="metis",
                    choices=["metis", "sequential"])
parser.add_argument("--sub-chain-window-policy", type=str, default="fixed",
                    choices=["fixed", "greedy_topn"])
parser.add_argument("--sub-chain-window-threshold", type=int, default=0)
parser.add_argument("--sub-chain-window-topk", type=int, default=-1)
parser.add_argument("--memory-sync", type=str, default="latest",
                    choices=["latest", "avg"])
parser.add_argument("--gnn-type", default="TGN")

parser.add_argument("--log-name", default="x.log")
parser.add_argument("--determinism-debug", action="store_true", default=False)

args = parser.parse_args()
ae_figure = os.environ.get("DEPBLOOM_AE_FIGURE", "")
set_seed(args.seed)

# if os.environ['LOCAL_WORLD_SIZE'] == "2":
#     os.environ["CUDA_VISIBLE_DEVICES"] = "6,7"
# if os.environ['LOCAL_WORLD_SIZE'] == "4":
#     os.environ["CUDA_VISIBLE_DEVICES"] = "4,5,6,7"

# 日志文件名为 数据集名称
logging_file_name = "log/ " + "DATA-" + args.data + \
                    "-NODE-" + os.environ['LOCAL_WORLD_SIZE'] + "-LS-" + str(args.lazy_cycle) + ".log"
                    # "-NNODE-" + str(dist.get_world_size()) + \
logging.basicConfig(level=logging.INFO, filename=logging_file_name, filemode='a')
logging.info(args)

def local_rank_to_global(local_rank):
    local_world_size = int(os.environ['LOCAL_WORLD_SIZE'])
    node_rank = int(os.environ['GROUP_RANK'])
    global_rank = node_rank * local_world_size + local_rank
    return global_rank

def check_nan_ratio(t: torch.Tensor):
    """
    返回：(has_nan, nan_ratio)
    has_nan: bool 是否包含 NaN
    nan_ratio: float NaN 占比
    """
    if not torch.is_floating_point(t):
        # 非浮点 Tensor 不可能出现 NaN
        return False, 0.0

    # 统计 NaN 数
    nan_mask = torch.isnan(t)
    nan_count = nan_mask.sum().item()
    total = t.numel()

    has_nan = nan_count > 0
    nan_ratio = nan_count / total if total > 0 else 0.0
    return has_nan, nan_ratio

def set_default_grad_to_zero(model):
    for param in model.parameters():
        if param.grad is None:
            param.grad = torch.zeros_like(param)

def sync_model(model, is_training: int, group):
    if args.num_nodes == 1:
        return
    num_gpus = torch.tensor(data=(is_training), device=f'cuda:{args.local_rank}')
    dist.all_reduce(num_gpus, op=dist.ReduceOp.SUM, group=group)
    if is_training == 0:
        set_default_grad_to_zero(model)
    for param in model.parameters():
        dist.all_reduce(param.grad, op=dist.ReduceOp.SUM, group=group)
        param.grad /= num_gpus.item()
    pass

class TimeLine:
    def reset_time(self):
        self.all_time = .0
        self.sample = .0
        self.sample_join = .0
        self.sample_next = .0
        self.sample_sample = .0
        self.fetch = .0
        self.memory_send_join = .0
        self.memory_recv = .0
        self.memory_recv_post_processing = .0
        self.memory_update = .0
        self.rpc_wait = .0
        # self.model_train = .0
        self.model_train_embedding = .0
        self.model_param_recv = .0
        self.model_param_step = .0
        self.model_param_send = .0
        self.model_param_clone = .0
        
        self.critical = .0
        self.other = .0

    def __init__(self):
        self.all_time = .0
        self.sample = .0
        self.sample_join = .0
        self.sample_next = .0
        self.sample_sample = .0
        self.fetch = .0
        self.memory_send_join = .0
        self.memory_recv = .0
        self.memory_recv_post_processing = .0
        self.memory_update = .0
        self.rpc_wait = .0
        # self.model_train = .0
        self.model_train_prepare = .0
        self.model_train_shm = .0
        self.model_train_embedding = .0
        self.model_train_model = .0
        self.model_train_loss = .0
        self.model_train_backward = .0
        self.model_param_recv = .0
        self.model_param_step = .0
        self.model_param_send = .0
        self.model_param_clone = .0
        
        self.critical = .0
        self.other = .0
        
        self.write_label = True

    def distribute_write(self, process_id):
        self.critical = (self.memory_recv + self.memory_recv_post_processing + self.memory_update) * float(os.environ['LOCAL_WORLD_SIZE'])-1
        self.other = self.sample + self.fetch + self.memory_send_join + self.memory_recv_post_processing + self.model_train + self.model_param_recv + self.model_param_step + self.model_param_send
        file_name = "log/timeline/DATA-" + args.data + "-NNODE-" + str(args.world_size) + "-NODE-" + os.environ['LOCAL_WORLD_SIZE'] + "-LS-" + str(args.lazy_cycle) + "-timeline.csv"
        file_name = os.environ.get("DEPBLOOM_AE_TIMELINE", file_name)
        file_exists = os.path.isfile(file_name)
        with open(file_name, mode='a', newline='') as file:
            writer = csv.writer(file)
            # if not file_exists:
            if self.write_label and process_id == 0:
                writer.writerow([f"{args.data}-{args.gnn_type}-{args.world_size}/{args.local_world_size}-{args.critical_recv_optim}"])
                writer.writerow(['process_id', 'all_time', 'sample', "sample_join", 'sample_next', 'sample_sample', 'fetch', 'memory_send_join', 'memory_recv', 'memory_recv_post_processing', 'memory_update', 'model_train_prepare', 'model_train_shm', 'model_train_embedding', 
                                 'model_train_model', 'model_train_loss', 'model_train_backward', 'model_param_recv', 'model_param_step', 'model_param_clone', 'model_param_send', 'critical', 'other', 'join_time'] + (['refinement_seconds'] if ae_figure == '19' else []))
                self.write_label = False
            dist.barrier()
            file.flush()
            for i in range(args.world_size):
                if i == args.rank:
                    writer.writerow([process_id, self.all_time, self.sample, self.sample_join, self.sample_next, self.sample_sample, self.fetch, self.memory_send_join, self.memory_recv, self.memory_recv_post_processing, self.memory_update, 
                                    #  self.model_train, 
                                    self.model_train_prepare, self.model_train_shm, self.model_train_embedding, self.model_train_model, self.model_train_loss, self.model_train_backward, self.model_param_recv, self.model_param_step, self.model_param_clone, self.model_param_send, self.critical, self.other, self.rpc_wait] + ([self.refinement_seconds] if ae_figure == "19" else []))
                dist.barrier()
                file.flush()
timeline = TimeLine()

# def set_seed(seed):
#     random.seed(seed)
#     np.random.seed(seed)
#     torch.manual_seed(seed)
#     torch.cuda.manual_seed_all(seed)


# set_seed(args.seed)


def evaluate(dataloader, sampler, model, criterion, cache, device, groups, is_speculate=False):
    benchmark = os.environ.get("PIPETGL_REFERENCE_METRICS") == "1"
    if ae_figure == "15":
        validation_bce = torch.zeros(2, dtype=torch.float64, device=device)
    benchmark_scores = []
    benchmark_labels = []
    nvtx.range_push("evaluate")
    dist.barrier()
    model.eval()
    val_losses = list()
    aps = list()
    aucs_mrrs = list()
    
    # if model_memory is not None:
    #     model.memory = model_memory

    sign = True
    flag = False
    # iteration_now = 0
    iteration_now = args.local_rank
    chain_world_size = args.local_world_size // args.sub_chain_num
    chain_id = args.local_rank // chain_world_size
    chain_local_rank = args.local_rank % chain_world_size
    chain_base = chain_id * chain_world_size
    prev_rank = chain_base + (chain_local_rank - 1 + chain_world_size) % chain_world_size
    next_rank = chain_base + (chain_local_rank + 1) % chain_world_size
    sends_thread = None
    global_num_batches = getattr(dataloader.sampler, "global_num_batches", None)
    if callable(global_num_batches):
        total_batches = global_num_batches()
    else:
        total_batches = len(dataloader)
    model.counter = 0
    with torch.no_grad():
        total_loss = 0
        nvtx.range_push("eval_loop")
        iii = 0
        for target_nodes, ts, eid in dataloader:
            nvtx.range_push("sample" + str(iii))
            mfgs = sampler.sample(target_nodes, ts)
            nvtx.range_pop()
            
            nvtx.range_push("fetch" + str(iii))
            mfgs_to_cuda(mfgs, device)
            mfgs = cache.fetch_feature(
                mfgs, eid)

            update_length = mfgs[-1][0].num_dst_nodes() * 2 // 3
            nvtx.range_pop()
            
            nvtx.range_push("memory" + str(iii))
            if sends_thread != None:
               sends_thread.join() 
            # if chain_local_rank != 0 or flag:
            #     src = prev_rank
            #     recv(None, src, groups[prev_rank], device)
            if args.local_world_size > 1 and (args.local_rank != 0 or flag):
                src = (args.local_rank-1+args.local_world_size)%args.local_world_size
                idx = src
                recv(None, local_rank_to_global(src), groups[idx], device)

            if args.use_memory:
                b = mfgs[0][0]
                if args.transfer_finetune:
                    fm = model.finetune_module
                else:
                    fm = None

                updated_memory, overlap_nodes = model.update_memory_and_mail(
                    b, update_length, edge_feats=cache.target_edge_features, finetune_module=fm
                )

            # if iteration_now + 1 != int(len(dataloader)):
            #     dst = next_rank
            #     sends_thread = threading.Thread(target=send, args=(None, dst, groups[args.rank], device))

            if args.local_world_size > 1 and iteration_now + 1 != total_batches:
                dst = (args.local_rank+1)%args.local_world_size
                idx = args.local_rank
                sends_thread = threading.Thread(target=send, args=(None, local_rank_to_global(dst), groups[idx], device))
                sends_thread.start()
            flag = True
            nvtx.range_pop()
            
            nvtx.range_push("model" + str(iii))
            if args.use_memory:
                b = mfgs[0][0]
                model.prepare_input(b, updated_memory, overlap_nodes, finetune_module=fm, val=True)

            if args.in_batch_finetune:
                model.finetune_module(b, iteration_now, edges=cache.target_edge_features, val=True)
            if args.transfer_finetune:
                model.finetune_module.finetune_neg(b, iteration_now//args.local_world_size, edges=cache.target_edge_features, val=True)
            # print("prepare input's output: ", check_nan_ratio(b.srcdata['h']))

            pred_pos, pred_neg = model(mfgs)
            # print("pred_pos: ", check_nan_ratio(pred_pos))
            # print("pred_neg: ", check_nan_ratio(pred_neg))

            total_loss += criterion(pred_pos, torch.ones_like(pred_pos))
            total_loss += criterion(pred_neg, torch.zeros_like(pred_neg))
            if ae_figure == "15":
                validation_bce[0] += torch.nn.functional.softplus(-pred_pos).double().sum()
                validation_bce[0] += torch.nn.functional.softplus(pred_neg).double().sum()
                validation_bce[1] += pred_pos.numel() + pred_neg.numel()
            y_pred = torch.cat([pred_pos, pred_neg], dim=0).sigmoid().cpu()
            # print("y_pred: ", check_nan_ratio(y_pred))
            y_true = torch.cat(
                [torch.ones(pred_pos.size(0)),
                 torch.zeros(pred_neg.size(0))], dim=0)
            # print("y_true: ", y_true)
            aucs_mrrs.append(roc_auc_score(y_true, y_pred))
            aps.append(average_precision_score(y_true, y_pred))
            if benchmark:
                benchmark_scores.append(y_pred.flatten())
                benchmark_labels.append(y_true)
            # iteration_now += 1
            iteration_now += args.local_world_size
            nvtx.range_pop()

        nvtx.range_pop()
        val_losses.append(float(total_loss))

    ap = float(torch.tensor(aps).mean())
    auc_mrr = float(torch.tensor(aucs_mrrs).mean())
    nvtx.range_pop()
    if benchmark:
        from run_reference_baseline import BinaryMetrics

        metrics = BinaryMetrics()
        scores = torch.cat(benchmark_scores)
        labels = torch.cat(benchmark_labels).bool()
        metrics.add(scores[labels].numpy(), scores[~labels].numpy())
        args.reference_validation = metrics.summary(0.5)
    if ae_figure == "15":
        dist.all_reduce(validation_bce)
        if args.rank == 0:
            print("AE_VALIDATION_BCE", float(validation_bce[0] / validation_bce[1]), flush=True)
    return ap, auc_mrr

def main():

    torch.multiprocessing.set_start_method('spawn', force=True)
    torch.use_deterministic_algorithms(True)
    # torch.autograd.set_detect_anomaly(True)
    args.distributed = True
    args.local_rank = int(os.environ['LOCAL_RANK'])
    args.local_world_size = int(os.environ['LOCAL_WORLD_SIZE'])
    if os.environ.get("PIPETGL_REFERENCE_METRICS") == "1" and args.local_world_size != 1:
        raise ValueError("Reference metrics require a one-GPU run")
    torch.cuda.set_device(args.local_rank)
    if os.environ.get("DEPBLOOM_DISABLE_AUTOGRAD_MT") == "1":
        torch.autograd.set_multithreading_enabled(False)
    # 输出当前 process 对应的 GPU ID
    print(f"Process {args.local_rank} is using GPU {torch.cuda.current_device()}")
    
    # dist.init_process_group(
    #     backend='nccl', world_size=args.world_size, rank=args.rank, device_id=args.local_rank
    # )
    # TODO: check here, args.rank and args.world_size
    dist.init_process_group(backend='nccl')
    args.rank = torch.distributed.get_rank()
    args.world_size = torch.distributed.get_world_size()
    args.group_rank = args.rank // args.local_world_size
    args.group_world_size = args.world_size // args.local_world_size
    args.num_nodes = args.world_size // args.local_world_size
    # args.local_rank = int(os.environ["LOCAL_RANK"])
    # args.local_world_size = int(os.environ["LOCAL_WORLD_SIZE"])

    # Precompute chain info for memory sharing
    if args.sub_chain_num > 1:
        args.chain_world_size = args.local_world_size // args.sub_chain_num
        args.chain_local_rank = args.local_rank % args.chain_world_size
        args.chain_id = args.local_rank // args.chain_world_size
    else:
        args.chain_world_size = args.local_world_size
        args.chain_local_rank = args.local_rank
        args.chain_id = 0
    
    if dist.get_rank() == 0:
        print("Use finetune memory: ", args.in_batch_finetune)
        print("Transfer finetune memory: ", args.transfer_finetune)
        print("Avg finetune memory: ", args.avg_finetune)
        print("Thread overlap sample: ", args.thread_overlap_sample)
        print("Critical recv optim: ", args.critical_recv_optim)
        print("Critical send optim: ", args.critical_send_optim)

    standard_event = torch.cuda.Event(enable_timing=True)
    args.standard_event = standard_event

    model_config, data_config = get_default_config(args.model, args.data)
    if model_config["snapshot_time_window"] > 0 and args.data == "GDELT":
        model_config["snapshot_time_window"] = 25
    else:
        model_config["snapshot_time_window"] = args.snapshot_time_window
    logging.info("snapshot_time_window's value is {}".format(model_config["snapshot_time_window"]))
    args.use_memory = model_config['use_memory']

    # graph is stored in shared memory
    # data_config["mem_resource_type"] = "shared"

    data_path = '../data'
    train_data, val_data, test_data, full_data = load_dataset(args.data, data_path)
    
    train_rand_sampler = DstRandEdgeSampler(
        train_data['dst'].to_numpy(dtype=np.int32), seed=args.seed)
    val_rand_sampler = DstRandEdgeSampler(
        full_data['dst'].to_numpy(dtype=np.int32),
        seed=0 if os.environ.get("PIPETGL_REFERENCE_METRICS") == "1" else args.seed + 1)
    test_rand_sampler = DstRandEdgeSampler(
        full_data['dst'].to_numpy(dtype=np.int32), seed=args.seed + 2)

    train_ds = EdgePredictionDataset(train_data, train_rand_sampler)
    if args.local_rank == 0:
        print(f"train dataset len: {len(train_ds)}")
    val_ds = EdgePredictionDataset(val_data, val_rand_sampler)
    # test_ds = EdgePredictionDataset(test_data, test_rand_sampler)
    batch_size = model_config['batch_size'] if args.batch_size == -1 else args.batch_size
    # NB: learning rate is scaled by the number of workers
    args.lr = args.lr * math.sqrt(args.local_world_size)
    # args.lr = args.lr
    logging.info("batch size: {}, lr: {}".format(batch_size, args.lr))
    args.batch_size = batch_size

    # Prepare idx->nodes mapping for sub-chain reorder
    src_train = np.asarray(train_data["src"], dtype=np.int64)
    dst_train = np.asarray(train_data["dst"], dtype=np.int64)

    def idx_to_nodes(idx: int) -> np.ndarray:
        return np.array([src_train[idx], dst_train[idx]], dtype=np.int64)

    subbatch_nodes = None
    if args.sub_chain_num > 1:
        def build_window_strategy():
            if args.sub_chain_window_policy == "greedy_topn":
                top_k = args.sub_chain_window_topk if args.sub_chain_window_topk > 0 else args.sub_chain_num
                return GreedyTopNWindowSplitStrategy(
                    idx_to_nodes=idx_to_nodes,
                    top_k=top_k,
                    threshold=args.sub_chain_window_threshold,
                )
            return FixedWindowSplitStrategy(
                args.sub_chain_num * (args.local_world_size // args.sub_chain_num) * args.sync_round
            )

        if args.sub_chain_partition == "metis":
            src_full = np.asarray(full_data["src"], dtype=np.int64)
            dst_full = np.asarray(full_data["dst"], dtype=np.int64)
            max_node_id = int(max(src_full.max(initial=0), dst_full.max(initial=0)))
            node_degrees = np.bincount(
                np.concatenate([src_full, dst_full]), minlength=max_node_id + 1
            )
            pre_strategy = MetisMinCutStrategy(
                idx_to_nodes=idx_to_nodes,
                node_degrees=node_degrees,
                assign="src",
                undirected=True,
                edge_weight="sum_degree",
                report_stats=(args.rank == 0),
                # report_stats=False,
            )
            overlap_strategy = MetisMinCutStrategy(
                idx_to_nodes=idx_to_nodes,
                node_degrees=node_degrees,
                assign="src",
                undirected=True,
                edge_weight="sum_degree",
                report_stats=False,
            )
        else:
            pre_strategy = SequentialBatchAssignStrategy()
            overlap_strategy = SequentialBatchAssignStrategy()
        if ae_figure == "19":
            nvtx.range_push("AE partition construction")
        base_sampler = SubChainReorderSampler(
            base_sampler=SequentialSampler(train_ds),
            batch_size=batch_size,
            world_size=args.local_world_size,
            sub_chain_num=args.sub_chain_num,
            sync_round=args.sync_round,
            strategy=pre_strategy,
            window_strategy=build_window_strategy(),
            precompute=True,
            rank=args.local_rank,
        )
        overlap_base_sampler = SubChainReorderSampler(
            base_sampler=SequentialSampler(train_ds),
            batch_size=batch_size,
            world_size=args.local_world_size,
            sub_chain_num=args.sub_chain_num,
            sync_round=args.sync_round,
            strategy=overlap_strategy,
            window_strategy=build_window_strategy(),
            precompute=True,
            rank=args.local_rank,
        )
        if ae_figure == "19":
            nvtx.range_pop()
        if ae_figure == "5" and args.rank == 0:
            from depbloom_ae.measurements import report_partition
            report_partition(base_sampler, src_train)
        # Precompute sub-batch node sets across all chains (global union per sub-batch)
        # 返回的是 
        # subbatch 0 的 unique nodes, subbatch 1 的 unique nodes, ...
        def build_subbatch_nodes(events, window_event_counts):
            nodes_list = []
            if not window_event_counts:
                window_event_counts = [len(events)]
            cursor = 0
            for event_count in window_event_counts:
                window_events = events[cursor:cursor + event_count]
                buf_nodes = []
                for idx in window_events:
                    nodes = idx_to_nodes(idx)
                    if nodes is not None and len(nodes) > 0:
                        buf_nodes.append(nodes)
                if buf_nodes:
                    nodes_list.append(torch.from_numpy(np.unique(np.concatenate(buf_nodes))))
                else:
                    nodes_list.append(torch.empty(0, dtype=torch.long))
                cursor += event_count
            return nodes_list

        window_event_counts = list(getattr(base_sampler, "window_event_counts", []) or [])
        if not window_event_counts:
            window_event_counts = [len(getattr(base_sampler, "_cached_events", []) or [])]

        if getattr(base_sampler, "_cached_events", None) is not None:
            subbatch_nodes = build_subbatch_nodes(base_sampler._cached_events, window_event_counts)
        else:
            subbatch_nodes = build_subbatch_nodes(list(base_sampler), window_event_counts)
    else:
        total_train_batches = math.ceil(len(train_ds) / batch_size)
        complete_round_batches = (
            total_train_batches // args.local_world_size
        ) * args.local_world_size
        usable_train_events = min(
            len(train_ds), complete_round_batches * batch_size
        )
        if usable_train_events == 0:
            raise ValueError("training dataset does not contain one complete GPU round")
        if args.local_rank == 0 and usable_train_events != len(train_ds):
            print(
                f"Drop {len(train_ds) - usable_train_events} tail events "
                "to keep equal training steps on all ranks"
            )
        base_sampler = SequentialSampler(range(usable_train_events))

    if args.sub_chain_num > 1:
        train_sampler = SubChainDistributedBatchSampler(
            base_sampler, batch_size=batch_size,
            drop_last=False, rank=args.local_rank, world_size=args.local_world_size,
            chain_num=args.sub_chain_num, sync_round=args.sync_round,
            num_chunks=args.num_chunks)
        findOverlap_sampler = SubChainOverlapBatchSampler(
            overlap_base_sampler, batch_size=batch_size,
            drop_last=False, rank=args.local_rank, world_size=args.local_world_size,
            chain_num=args.sub_chain_num, sync_round=args.sync_round)
        args.all_batches_count = len(findOverlap_sampler)
    else:
        train_sampler = DistributedBatchSampler(
            base_sampler, batch_size=batch_size,
            drop_last=False, rank=args.local_rank, world_size=args.local_world_size,
            num_chunks=args.num_chunks)
        findOverlap_sampler = BatchSampler(
                base_sampler, batch_size=batch_size, drop_last=False)
    args.all_batches_count = len(findOverlap_sampler)
    val_sampler = DistributedBatchSampler(
        SequentialSampler(val_ds),
        batch_size=batch_size, drop_last=False, rank=args.local_rank,
        world_size=args.local_world_size)
    # test_sampler = DistributedBatchSampler(
    #     SequentialSampler(test_ds),
    #     batch_size=batch_size, drop_last=False, rank=args.local_rank,
    #     world_size=args.local_world_size)

    findOverlap_loader = torch.utils.data.DataLoader(
        train_ds, sampler=findOverlap_sampler,
        collate_fn=default_collate_ndarray, num_workers=args.num_workers)
    findFinetune_loader = torch.utils.data.DataLoader(
        train_ds, sampler=train_sampler,
        collate_fn=default_collate_ndarray, num_workers=args.num_workers)
    val_findFinetune_loader = torch.utils.data.DataLoader(
        val_ds, sampler=val_sampler,
        collate_fn=default_collate_ndarray, num_workers=args.num_workers)
    train_loader = torch.utils.data.DataLoader(
        train_ds, sampler=train_sampler,
        collate_fn=default_collate_ndarray, num_workers=args.num_workers)
    val_loader = torch.utils.data.DataLoader(
        val_ds, sampler=val_sampler,
        collate_fn=default_collate_ndarray, num_workers=args.num_workers)
    # test_loader = torch.utils.data.DataLoader(
    #     test_ds, sampler=test_sampler,  
    #     collate_fn=default_collate_ndarray, num_workers=args.num_workers)

    dgraph = build_dynamic_graph(
        **data_config, device=args.local_rank)

    torch.distributed.barrier()
    # insert in batch
    for i in tqdm(range(0, len(full_data), args.ingestion_batch_size)):
        batch = full_data[i:i + args.ingestion_batch_size]
        src_nodes = batch["src"].values.astype(np.int64)
        dst_nodes = batch["dst"].values.astype(np.int64)
        timestamps = batch["time"].values.astype(np.float32)
        eids = batch["eid"].values.astype(np.int64)
        dgraph.add_edges(src_nodes, dst_nodes, timestamps,
                         eids, add_reverse=False)
        torch.distributed.barrier()

    num_nodes = dgraph.max_vertex_id() + 1
    num_edges = dgraph.num_edges()
    # put the features in shared memory when using distributed training
    node_feats, edge_feats = load_feat(
        args.data, data_dir=data_path, shared_memory=args.distributed,
        local_rank=args.local_rank, local_world_size=args.local_world_size)

    dim_node = 0 if node_feats is None else node_feats.shape[1]
    dim_edge = 0 if edge_feats is None else edge_feats.shape[1]

    device = torch.device('cuda:{}'.format(args.local_rank))
    args.device = device
    args.train_loader_length = len(train_loader)
    logging.debug("device: {}".format(device))

    if args.in_batch_finetune or args.transfer_finetune:
        finetune_module = FineTuneMemory(
            batch_size=batch_size,
            dim_in=model_config['dim_memory'] + dim_edge,
            dim_rnn_in=2*model_config['dim_memory'] + dim_edge,
            dim_out=model_config['dim_memory'],
            dim_time=model_config.get('dim_time', 0),
            device=device,
            config_args=args,
        )
        finetune_module.to(device)
        finetune_module.generate_strategy(findFinetune_loader, rank=args.local_rank)
        finetune_module.generate_strategy(val_findFinetune_loader, is_eval=True, rank=args.local_rank)
    else:
        finetune_module = None

    model = TGNN(dim_node, dim_edge, **model_config, config_args=args, num_nodes=num_nodes,
                    memory_device=device, memory_shared=args.distributed, finetune_module=finetune_module, gnn_type=args.gnn_type)
    model._ae_urgency = ae_figure == "7"
    model.to(device)
    if args.sub_chain_num > 1:
        window_batch_counts = list(getattr(base_sampler, "window_batch_counts", []) or [])
        if window_batch_counts and args.local_rank == 0:
            print(f"Window batch counts before training: {window_batch_counts}")
        model.window_batch_counts = window_batch_counts
    if subbatch_nodes is not None:
        model.memory.subbatch_nodes = subbatch_nodes
    
    if args.in_batch_finetune and args.transfer_finetune:
        raise ValueError("in_batch_finetune and transfer_finetune can't be set true simultaneously")
    if args.avg_finetune and not args.transfer_finetune:
        raise ValueError("avg_finetune can only be set true when transfer_finetune is true")
    if args.critical_send_optim and not args.thread_overlap:
        raise ValueError("critical_send_optim optimization need thread_overlap to be true")
    if False:
        # Test sample chain
        train_iter = iter(train_loader)
        test_num = 4
        for i in range(test_num):
            next_target_nodes, next_ts, next_id = next(train_iter)
            print(f"Rank {args.rank}, node: {next_target_nodes}, id: {next_id}")

    model.memory.findOverlapMemSubChain(
        findOverlap_loader, batch_size*2, args.local_rank, args.local_world_size,
        args.sub_chain_num, args.sync_round
    )

    model_data = []
    i = 0
    memory_prefix = ""
    if args.local_world_size < args.world_size:
        memory_prefix = f"group{args.group_rank}_"
    if args.local_rank == 0:
        for param in model.parameters():
            data = create_shared_mem_array(f"{memory_prefix}data"+str(i), param.data.shape, param.data.dtype)
            model_data.append(data)
            i += 1
        dist.barrier()
        push_model(model, model_data)
    else:
        dist.barrier()
        for param in model.parameters():
            data = get_shared_mem_array(f"{memory_prefix}data"+str(i), param.data.shape, param.data.dtype)
            model_data.append(data)
            i += 1
    
    if args.local_rank == 0:
        print("TGNN model size: {:.2f} MB".format(
            sum([param.numel()*param.element_size() for param in model.parameters()])/1000/1000))

    sampler = TemporalSampler(dgraph, **model_config)

    # model = torch.nn.parallel.DistributedDataParallel(
    #     model, device_ids=[args.local_rank], find_unused_parameters=False)

    pinned_nfeat_buffs, pinned_efeat_buffs = get_pinned_buffers(
        model_config['fanouts'], model_config['num_snapshots'], batch_size,
        dim_node, dim_edge)

    # Cache
    cache = caches.__dict__[args.cache](args.edge_cache_ratio, args.node_cache_ratio,
                                        num_nodes, num_edges, device,
                                        node_feats, edge_feats,
                                        dim_node, dim_edge,
                                        pinned_nfeat_buffs, 
                                        pinned_efeat_buffs,
                                        None,
                                        False)

    # only gnnlab static need to pass param
    if args.cache == 'GNNLabStaticCache':
        cache.init_cache(sampler=sampler, train_df=train_data,
                         pre_sampling_rounds=2)
    else:
        cache.init_cache()
    
    logging.info("cache mem size: {:.2f} MB".format(
        cache.get_mem_size() / 1000 / 1000))

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    
    criterion = torch.nn.BCEWithLogitsLoss()
    finetune_criterion = torch.nn.MSELoss()
    if args.sub_chain_num > 1 or args.local_world_size == 1:
        model.memory.findOverlapMemSubChain(
            findOverlap_loader, batch_size*2, args.local_rank, args.local_world_size,
            args.sub_chain_num, args.sync_round
        )
    else:
        model.memory.findOverlapMem(findOverlap_loader, batch_size*2, args.local_rank, args.local_world_size)
    print("I'm rank {}".format(args.rank))

    # 测试传递 model.param 所需要的时间
    if False:
        torch.distributed.barrier()
        if args.rank == 0:
            all_time = 0
            for i in range(len(train_loader)):
                params = [param.data.clone() for param in model.parameters()]
                start = time.perf_counter()
                # 创建一个 thread 来发送参数
                # send_thread = threading.Thread(target=send, args=(params, 1, None))
                # send_thread.start()
                # send_thread.join()
                send_sync(params, 1, None)
                torch.cuda.synchronize()
                end = time.perf_counter()
                all_time += end - start
            model_size = sum([param.numel()*param.element_size() for param in model.parameters()])/1000/1000*len(train_loader)
            logging.info(f"send model params time: {all_time:.6f} s, total transfer model size: {model_size} MB, Bandwidth: {model_size/all_time:.2f} MB/s")
        else:
            all_time = 0
            for i in range(len(train_loader)):
                params = [param.data for param in model.parameters()]
                start = time.perf_counter()
                recv(params, 0, None)
                torch.cuda.synchronize()
                end = time.perf_counter()
                all_time += end - start
            model_size = sum([param.numel()*param.element_size() for param in model.parameters()])/1000/1000*len(train_loader)
            logging.info(f"recv model params time: {all_time:.6f} s, total transfer model size: {model_size} MB, Bandwidth: {model_size/all_time:.2f} MB/s")
        
        exit(0)

    dist_print(f"Rank {args.local_rank}, train len: {len(train_loader)}")

    chain_world_size = args.local_world_size // args.sub_chain_num
    chain_id = args.local_rank // chain_world_size
    chain_local_rank = args.local_rank % chain_world_size
    chain_base = chain_id * chain_world_size

    args.chain_world_size = chain_world_size
    args.chain_local_rank = chain_local_rank
    best_e = train(train_loader, val_loader, sampler,
                   model, optimizer, criterion, finetune_criterion, cache, device, model_data, node_feats, edge_feats)

    logging.info('Loading model at epoch {}...'.format(best_e))

    # ap, auc = evaluate(test_loader, sampler, model,
    #                    criterion, cache, device)
    
    # metrics = torch.tensor([ap, auc], device=device)
    # torch.distributed.all_reduce(metrics)
    # metrics /= args.local_world_size
    # ap, auc = metrics.tolist()
    # if args.local_rank == 0:
    #     logging.info('Test ap:{:4f}  test auc:{:4f}'.format(ap, auc))

    torch.distributed.barrier()
    torch.distributed.destroy_process_group()


def train(train_loader, val_loader, sampler, model, optimizer, criterion, ft_criterion,
          cache, device, model_data, node_feats, edge_feats):
    def tensor_sum(tensor):
        return float(tensor.detach().to(dtype=torch.float64).sum().item())

    def model_sum():
        return sum(tensor_sum(param) for param in model.parameters())

    def optimizer_sum():
        return sum(
            tensor_sum(value)
            for state in optimizer.state.values()
            for value in state.values()
            if torch.is_tensor(value)
        )

    best_ap = 0
    best_e = 0
    epoch_time_sum = 0
    early_stopper = EarlyStopMonitor()

    next_data = None

    def sampling(target_nodes, ts, eid):
        torch.cuda.set_device(device=device)
        sample_stream = torch.cuda.Stream(device=device)
        nonlocal next_data
        with torch.cuda.stream(sample_stream):
            nvtx.range_push("sample_c++")
            mfgs = sampler.sample(target_nodes, ts)
            nvtx.range_pop()
            # print(mfgs[0][0].srcdata["ID"])
            # print("ts:", mfgs[0][0].srcdata["ts"])
            nvtx.range_push("sample next")
            next_data = (mfgs, eid)
            nvtx.range_pop()
        sample_stream.synchronize()

    logging.info('Start training...')
    torch.distributed.barrier()

    if args.thread_overlap:
        finetune_executor = ThreadPoolExecutor(max_workers=32)
        fetch_executor = ThreadPoolExecutor(max_workers=32)

    # Chain-aware groups
    chain_world_size = args.local_world_size // args.sub_chain_num
    chain_id = args.local_rank // chain_world_size
    chain_local_rank = args.local_rank % chain_world_size
    chain_base = chain_id * chain_world_size

    args.chain_world_size = chain_world_size
    args.chain_local_rank = chain_local_rank

    #TODO: change chain groups
    all_chain_groups = []
    for group_id in range(args.group_world_size):
        rank_base = group_id * args.local_world_size
        chain_groups = []
        for c in range(args.sub_chain_num):
            ranks = list(range(c * chain_world_size + rank_base, (c + 1) * chain_world_size + rank_base))
            chain_groups.append(dist.new_group(ranks))
        all_chain_groups.append(chain_groups)
    chain_group = all_chain_groups[args.group_rank][chain_id]

    grad_group = None
    for i in range(args.local_world_size):
        if i == args.local_rank:
            grad_group = dist.new_group([i+j*args.local_world_size for j in range(args.group_world_size)], backend='gloo')
        else:
            dist.new_group([i+j*args.local_world_size for j in range(args.group_world_size)], backend='gloo')

    all_leader_groups = []
    for group_id in range(args.group_world_size):
        rank_base = group_id * args.local_world_size
        leader_ranks = [((c + 1) * chain_world_size - 1) for c in range(args.sub_chain_num)]
        leader_ranks = [r + rank_base for r in leader_ranks]
        tmp_leader_group = dist.new_group(leader_ranks)
        all_leader_groups.append(tmp_leader_group)
    leader_group = all_leader_groups[args.group_rank]
    
    chain_leader_rank = chain_base + chain_world_size - 1

    chain_prev_rank = chain_base + (chain_local_rank - 1 + chain_world_size) % chain_world_size
    chain_next_rank = chain_base + (chain_local_rank + 1) % chain_world_size
    
    rank_window_batch_counts = list(
        getattr(getattr(train_loader, "sampler", None), "rank_window_batch_counts", []) or []
    )

    # P2P groups within each chain ring (memory)
    # TODO: check group
    all_p2p_groups = []
    for group_id in range(args.group_world_size):
        tmp_p2p_groups = [None for _ in range(args.local_world_size)]
        rank_base = group_id * args.local_world_size
        for c in range(args.sub_chain_num):
            base = c * chain_world_size
            for l in range(chain_world_size):
                r = base + l
                nxt = base + ((l + 1) % chain_world_size)
                ranks = list(dict.fromkeys([r + rank_base, nxt + rank_base]))
                tmp_p2p_groups[r] = dist.new_group(ranks)
        all_p2p_groups.append(tmp_p2p_groups)
    p2p_groups = all_p2p_groups[args.group_rank]
            # print(f"Rank {r} has p2p group with ranks {[r, nxt]} in chain {c}")
    # P2P groups within each chain ring (params)
    # param_p2p_groups = [None for _ in range(args.world_size)]
    # for c in range(args.sub_chain_num):
    #     base = c * chain_world_size
    #     for l in range(chain_world_size):
    #         r = base + l
    #         nxt = base + ((l + 1) % chain_world_size)
    #         param_p2p_groups[r] = dist.new_group([r, nxt], backend='gloo')
    # reuse name for downstream code
    groups = p2p_groups

    all_val_groups = []
    for group_id in range(args.group_world_size):
        tmp_val_groups = []
        rank_base = group_id * args.local_world_size
        for i in range(args.local_world_size):
            ranks = list(dict.fromkeys([i + rank_base, (i + 1) % args.local_world_size + rank_base]))
            g = dist.new_group(ranks)
            tmp_val_groups.append(g)
        for i in range(args.local_world_size):
            ranks = list(dict.fromkeys([i + rank_base, (i + 1) % args.local_world_size + rank_base]))
            g = dist.new_group(ranks)
            tmp_val_groups.append(g)
        all_val_groups.append(tmp_val_groups)
    val_groups = all_val_groups[args.group_rank]

    all_param_groups = []
    for group_id in range(args.group_world_size):
        start_idx = group_id * args.local_world_size
        tmp_param_groups = dist.new_group(list(range(start_idx, start_idx + args.local_world_size)), backend='gloo')
        all_param_groups.append(tmp_param_groups)
    param_groups = all_param_groups[args.group_rank]

    auc_list, tb_list, loss_list, train_list = [], [], [], []
        
    # stride communication group
    # stride_groups = []
    # for i in range(args.world_size):
    #     g = dist.new_group([i, (i+2)%args.world_size], 
    #                     #    backend='gloo'
    #                        )
    #     stride_groups.append(g)

    q = queue.Queue()
    q_input = queue.Queue()
    q_send = queue.Queue()
    q_syn = queue.Queue()
    fetchClient = FetchClient(args.local_rank, args.rank, args.local_world_size, args.world_size, len(train_loader), model, device, cache, model_data, groups, args.batch_size*3, node_feats, edge_feats, args.epoch)

    if args.thread_overlap:
        # fetchThread = fetch_executor.submit(startFetchClient, fetchClient, q, q_input, q_syn)
        process = fetch_executor.submit(start_IOProcess, fetchClient.IOClient, fetchClient.event1, fetchClient.event2)
    else:
        # fetchThread = threading.Thread(target=startFetchClient, args=(fetchClient, q, q_input, q_syn))
        # fetchThread.start()   
        process = Process(target=start_IOProcess, args=(fetchClient.IOClient, fetchClient.event1, fetchClient.event2))
        process.start()

    if False:
        f_dim = 128
        f_dim_1 = 1
        test_size_MB = 400 / args.world_size
        trans_count = len(train_loader) / args.world_size
        print(f"trans_count is {trans_count}")
        memory_size = test_size_MB * 1e6 # 143.83 MB
        memory_count = memory_size // 4 // (f_dim + f_dim_1) // trans_count
        print(f"memory count is {memory_count}, memory size is {memory_size/1000/1000} MB")
        # 构造一个和 memory size 相等的 tensor
        dummy_tensor = [
            torch.randn((int(memory_count), int(f_dim)), dtype=torch.float32, device=device), 
            torch.randn((int(memory_count), int(f_dim_1)), dtype=torch.float32, device=device)
        ]
        torch.distributed.barrier()
        if args.local_rank == 0:
            # 测试通信 memory 所需要的时间
            print(f"Train loader length: {trans_count}")
            all_time = 0
            for _ in range(100):
                for i in range(int(trans_count)):
                    start = time.perf_counter()
                    send_sync(dummy_tensor, target=1)
                    torch.cuda.synchronize()
                    end = time.perf_counter()
                    if i >= 10:
                        all_time += end - start
            all_time /= 90
            print(f"send memory tensor time: {all_time:.6f} s, memory size: {memory_size/1000/1000} MB, Bandwidth: {memory_size/all_time/1000/1000/1000:.2f} GB/s")
        elif args.local_rank == 1:
            all_time = 0
            for _ in range(100):
                for i in range(int(trans_count)):
                    start = time.perf_counter()
                    recv(dummy_tensor, target=0)
                    torch.cuda.synchronize()
                    end = time.perf_counter()
                    if i >= 10:
                        all_time += end - start
            all_time /= 90
            print(f"recv memory tensor time: {all_time:.6f} s, memory size: {memory_size/1000/1000} MB, Bandwidth: {memory_size/all_time/1000/1000/1000:.2f} GB/s")
        torch.distributed.barrier()
        exit(0)
    if False:
        f_dim = 128
        f_dim_1 = 1
        test_size_MB = 400 / args.world_size
        trans_count = len(train_loader) / args.world_size
        print(f"trans_count is {trans_count}")
        memory_size = test_size_MB * 1e6 # 143.83 MB
        memory_count = memory_size // 4 // (f_dim + f_dim_1) // trans_count
        print(f"memory count is {memory_count}, memory size is {memory_size/1000/1000} MB")
        # 构造一个和 memory size 相等的 tensor
        dummy_tensor = [
            torch.randn((int(memory_count), int(f_dim)), dtype=torch.float32, device=device), 
            torch.randn((int(memory_count), int(f_dim_1)), dtype=torch.float32, device=device)
        ]
        recv_tensor = [
            torch.randn((int(memory_count), int(f_dim)), dtype=torch.float32, device=device), 
            torch.randn((int(memory_count), int(f_dim_1)), dtype=torch.float32, device=device)
        ]
        torch.distributed.barrier()
        if args.local_rank == 0 or args.local_rank == 1:
            dst = (args.local_rank+1)%args.world_size
            print("Rank {} will send to rank {}".format(args.local_rank, dst))
            # 测试通信 memory 所需要的时间
            print(f"Train loader length: {trans_count}")
            all_time = 0
            for _ in range(1):
                for i in range(int(trans_count)):
                    start = time.perf_counter()
                    # tensors = [param.clone() for param in dummy_tensor]
                    # torch.cuda.synchronize()
                    # send_thread = threading.Thread(target=send_sync, args=(tensors, 1))
                    # send_thread.start()
                    if dst:
                        send(dummy_tensor, target=dst)
                    else:
                        recv(recv_tensor, target=dst) 
                    torch.cuda.synchronize()
                    # send_thread.join()
                    end = time.perf_counter()
                    if i >= 10:
                        all_time += end - start
            all_time /= 90
            print(f"send memory tensor time: {all_time:.6f} s, memory size: {memory_size/1000/1000} MB, Bandwidth: {memory_size/all_time/1000/1000/1000:.2f} GB/s")
        torch.distributed.barrier()
        exit(0)

    # warm_up(train_loader, val_loader, sampler, model, optimizer, criterion, cache, device, model_data, groups, fetchClient, q_input)
    dist.barrier()
    # torch.cuda.synchronize()
    # args.standard_event.record()
    if args.local_rank == 0:
        print("warm up done")

    # fetchThread, sendThread, process = None, None, None
    length = len(train_loader)
    dist_print("train loader length: ", length)
    record = True
    

    opt = None

    # torch.cuda.cudart().cudaProfilerStart()
    
    train_data_list = list(train_loader)
    
    for e in range(args.epoch):
        print(f"Rank {args.local_rank} into epoch {e}")
        start_time = time.time()
        t1 = time.time()
        model.train()
        cache.reset()
        # if e > 0:
        model.reset()
        model.counter = 0
        if args.determinism_debug:
            print(
                f"[DET] epoch={e} rank={args.local_rank} stage=epoch_start "
                f"model_sum={model_sum():.12f} optimizer_sum={optimizer_sum():.12f}",
                flush=True,
            )
        total_loss = 0
        cache_edge_ratio_sum = 0
        cache_node_ratio_sum = 0
        total_sampling_time = 0
        total_sample_join = 0
        total_sample_next = 0
        total_sample_sample = 0
        total_feature_fetch_time = 0
        total_memory_update_time = 0
        total_memory_write_back_time = 0
        total_model_train_time = 0
        total_model_update_time = 0
        total_samples = 0
        total_param_recv_time = 0
        total_optim_step_time = 0
        total_param_send_time = 0
        total_param_clone_time = 0

        total_mu_send_time = 0
        total_mu_recv_mem_time = 0
        total_mu_push_msg_time = 0
        total_mu_update_time = 0

        total_mu_recv_mem_cp1_time = 0
        total_mu_recv_mem_cp2_time = 0
        total_mu_recv_mem_cp3_time = 0

        total_send_optim_join_time = 0

        total_train_prepare_time = 0
        refinement_seconds = 0.0
        total_train_shm_time = 0
        total_train_embedding_time = 0
        total_train_model_time = 0
        total_train_loss_time = 0
        total_train_backward_time = 0
        total_train_backward_time_cpu = 0

        total_recv_mem_size = 0
        total_send_mem_size = 0
        
        total_mu_recv_mem_recv_time = 0
        total_mu_recv_mem_cat_time = 0
        total_mu_recv_mem_sort_time = 0
        
        total_upd_mem_send_send_prepare_time = 0
        total_upd_mem_send_new_sort_time = 0
        total_upd_mem_send_attract_time = 0
        total_upd_mem_send_updated_mem_time = 0
        total_upd_mem_send_assign_mem_time = 0
        total_upd_mem_send_other_time = 0
        
        total_finetune_join_time = 0
        
        epoch_time = 0
        
        total_sample_num = 0

        train_iter = iter(train_data_list)
        target_nodes, ts, eid = next(train_iter)
        # print("Target nodes len: ", len(target_nodes))
        mfgs = sampler.sample(target_nodes, ts)
        # print("mfgs edge len: ", mfgs[0][0].num_edges())
        next_data = (mfgs, eid)
        # q_input.put(next_data)

        next_mfgs, next_eid = next_data
        nodes, edges = next_mfgs[0][0].srcdata['ID'], next_mfgs[0][0].edata['ID']
        if fetchClient.dim_node != 0:
            num_nodes = nodes.shape[0]
            fetchClient.shm_nodes[0] = num_nodes
            fetchClient.shm_nodes[1:num_nodes+1] = nodes[:]
        if fetchClient.dim_edge != 0:
            num_edges = edges.shape[0]
            fetchClient.shm_edges[0] = num_edges
            num_target_edges = len(next_eid)
            fetchClient.shm_target_edges[0] = num_target_edges
            fetchClient.shm_edges[1:num_edges+1], fetchClient.shm_target_edges[1:num_target_edges+1] = edges[:], torch.tensor(next_eid)
        fetchClient.event1.set()

        transform_events = [
            {
            "memory_isend_start": torch.cuda.Event(enable_timing=True),
            "memory_irecv_start": torch.cuda.Event(enable_timing=True),
            "memory_isend_end": torch.cuda.Event(enable_timing=True),
            "memory_irecv_end": torch.cuda.Event(enable_timing=True),
            } for _ in range(len(train_loader))
        ]

        sampling_thread = None
        flag = False
        iteration_now = 0
        
        sizes = [p.numel() for p in model.parameters()]
        flat_tensor = torch.empty(sum(sizes), device=device)

        i = 0 
        
        global tb
        tb = time.perf_counter()
        sends_thread1 = None
        sends_thread2 = None
        param_send_task = None
        if args.local_rank == 0:
            logging.info(f'data load time = {(time.time()-t1):.2f}')
        ttt = 0
        # print("=========={}".format(model.memory.recv_msg[0]))
        train_time_start = time.perf_counter()
        torch.distributed.barrier()
        torch.cuda.synchronize()
        args.standard_event.record()
        # with profile(
        #     activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        #     # schedule=torch.profiler.schedule(wait=1, warmup=1, active=3),
        #     on_trace_ready=torch.profiler.tensorboard_trace_handler('./event/profiler_demo'+str(args.local_rank)+'-'+str(e)),
        #     record_shapes=True,
        #     with_stack=True
        # ) as prof:
        # with open("rmm_log.txt") as fff:
        with DummyCtx():
            while True:
                # pre-define timer
                train_events = [torch.cuda.Event(enable_timing=True) for _ in range(10)] 
                # with dist_autograd.context() as context_id:
                # print("Rank {}, in epoch {}, iteration {}".format(args.local_rank, e, i))
                with DummyCtx():
                    # =============== Sampling ===============
                    nvtx.range_push("sample" + str(i))
                    sample_start_time = time.perf_counter()
                    sample_join = time.perf_counter()
                    if sampling_thread is not None:
                        if args.thread_overlap_sample:
                            # sampling_thread.result()
                            concurrent.futures.wait([sampling_thread])
                        else:
                            sampling_thread.join()
                            
                    mfgs, eid = next_data
                    num_target_nodes = len(eid) * 3
                    sample_join = time.perf_counter() - sample_join

                    sample_next = time.perf_counter()
                    # Sampling for next batch
                    # batch_size = 1200
                    # next_target_nodes: [3600,]   next_ts: [3600,]  next_eid: [1200,]
                    has_next = True
                    try:
                        next_target_nodes, next_ts, next_eid = next(train_iter)
                    except StopIteration:
                        has_next = False
                        next_target_nodes = next_ts = next_eid = None
                    sample_next = time.perf_counter() - sample_next
                    
                    sample_sample = time.perf_counter()
                    # sampling_thread = threading.Thread(target=sampling, args=(
                    #     next_target_nodes, next_ts, next_eid))
                    # sampling_thread.start()

                    # mfgs: 
                    # num_src_nodes [num_root_nodes+num_sampled_nodes]
                    # num_dst_ndoes [num_root_nodes]

                    # 当前 batch 的边的 feats 用于当前 target nodes 的 msg and mail 生成；
                    # b.edata['ID'] 里面保存有 sample 出来的边的 ID，不包含 target nodes 的边
                    
                    if has_next:
                        if args.thread_overlap_sample:
                            # change the start point
                            # sampling_thread = finetune_executor.submit(sampling, next_target_nodes, next_ts, next_eid)
                            pass
                        else:
                            sampling(next_target_nodes, next_ts, next_eid)
                    sample_sample = time.perf_counter() - sample_sample
                    # torch.cuda.synchronize()
                    total_sampling_time += time.perf_counter() - sample_start_time
                    total_sample_join += sample_join
                    total_sample_next += sample_next
                    total_sample_sample += sample_sample
                    nvtx.range_pop()

                    block_all_nodes, block_all_nodes_ts = mfgs[0][0].srcdata['ID'].to(device, non_blocking=True), mfgs[0][0].srcdata['ts'].to(device, non_blocking=True)
                    update_length = mfgs[-1][0].num_dst_nodes() * 2 // 3
                    # print(update_length)

                    # Pre-compute for updated memory
                    time_pre_critical_process = .0
                    if args.critical_send_optim:
                        # def prepare_send_worker(model, all_nodes, all_nodes_ts):
                        #     torch.cuda.set_device(device=device)
                        #     pss_stream = torch.cuda.Stream(device=device)
                        #     with torch.cuda.stream(pss_stream):
                        #         model.pre_critical_process(all_nodes, all_nodes_ts, iteration_now // args.world_size, device)
                        #     pss_stream.synchronize()

                        # send_prepare_future = finetune_executor.submit(
                        #     prepare_send_worker, model, block_all_nodes[:update_length], block_all_nodes_ts[:update_length]
                        # )                
                        tmp_time = time.perf_counter()
                        model.pre_critical_process(block_all_nodes[:update_length], block_all_nodes_ts[:update_length], 
                                                   update_length, iteration_now, device, 
                                                   thread_pool=finetune_executor)
                        time_pre_critical_process += time.perf_counter() - tmp_time

                    # =============== Feature Fetch ===============
                    nvtx.range_push("fetch" + str(i))
                    feature_start_time = time.perf_counter()
                    # mfgs_to_cuda(mfgs, device)
                    # mfgs = cache.fetch_feature(
                    #     mfgs, eid)
                    fetchClient.event2.wait()
                    fetchClient.event2.clear()
                    fetch_stream = torch.cuda.Stream(device=fetchClient.device)
                    with torch.cuda.stream(fetch_stream):
                        nvtx.range_push("fetch_mfgs" + str(i))
                        mfgs = mfgs_to_cuda(mfgs, fetchClient.device)
                        nvtx.range_pop()
                        if fetchClient.dim_node != 0:
                            for b in mfgs[0]:
                                nodes = b.srcdata['ID']
                                b.srcdata['h'] = fetchClient.shm_node_feats[:nodes.shape[0]].to(fetchClient.device, non_blocking=True)
                        nvtx.range_push("fetch_edge_feats" + str(i))
                        if fetchClient.dim_edge != 0:
                            for mfg in mfgs:
                                for b in mfg:
                                    edges = b.edata['ID']
                                    if len(edges) == 0:
                                        continue
                            
                                    b.edata['f'] = fetchClient.shm_edge_feats[:edges.shape[0]].to(fetchClient.device, non_blocking=True)
                            fetchClient.cache.target_edge_features = fetchClient.shm_target_edge_feats[:len(eid)].to(fetchClient.device, non_blocking=True)
                        nvtx.range_pop()
                        # torch.cuda.synchronize() 

                        update_length = mfgs[-1][0].num_dst_nodes() * 2 // 3
                        nvtx.range_pop()
                    fetch_stream.synchronize()
                    total_feature_fetch_time += time.perf_counter() - feature_start_time
                    
                    # trigger_debugger(device)
                    # =============== Memory Update & Send & Recv ===============
                    nvtx.range_push("memory exchange" + str(i))
                    memory_update_start_time = time.perf_counter()
                    # context_id = None
                    # context = None
                
                    # if False:
                    direct_memory = None
                    pull_nodes = None
                    
                    memory_exchange_stream = torch.cuda.Stream(device=device)
                    with torch.cuda.stream(memory_exchange_stream):
                        nvtx.range_push("send thread join" + str(i))
                        tmp = time.perf_counter()
                        zytmp = time.perf_counter()
                        t1 = time.time()
                        if sends_thread1 != None:
                            sends_thread1.join()
                        ttt += time.perf_counter() - tmp
                        t2 = time.time()
                        nvtx.range_pop()
                        total_mu_send_time += time.perf_counter() - zytmp
                        if args.use_memory:
                            b = mfgs[0][0]
                            idx = chain_prev_rank
                            zytmp = time.perf_counter()
                            if args.critical_recv_optim:
                                mem, mail, recv_size, l_recv_time, l_cat_time, l_sort_time, = model.memory.recv_mem_reorder(
                                    iteration_now, chain_local_rank, chain_world_size, device, p2p_groups[idx], src=chain_prev_rank, event=transform_events[i]
                                )
                            else:
                                mem, mail, recv_size, l_recv_time, l_cat_time, l_sort_time, = model.memory.recv_mem(
                                    iteration_now, chain_local_rank, chain_world_size, device, p2p_groups[idx], src=chain_prev_rank, event=transform_events[i]
                                )
                            # print("Mem and mail shape:", mem.shape, mail.shape)
                            # mem, mail, recv_size, l_recv_time, l_cat_time, l_sort_time, lct1, lct2, lct3 = rpc_output.wait()
                            total_mu_recv_mem_recv_time += l_recv_time
                            total_mu_recv_mem_cat_time += l_cat_time
                            total_mu_recv_mem_sort_time += l_sort_time
                            total_recv_mem_size += recv_size
                            total_mu_recv_mem_time += time.perf_counter() - zytmp
                            # print(iteration_now)
                            t3 = time.time()
                            zytmp = time.perf_counter()
                            push_msg, send_msg = model.memory.push_msg[iteration_now], model.memory.send_msg[iteration_now]
                            if args.determinism_debug:
                                print(
                                    f"[DET] epoch={e} iter={iteration_now} rank={args.local_rank} "
                                    f"stage=memory_input eid_sum={int(np.asarray(eid).sum())} "
                                    f"mem_sum={tensor_sum(mem):.12f} "
                                    f"mail_sum={tensor_sum(mail):.12f}",
                                    flush=True,
                                )
                            total_mu_push_msg_time += time.perf_counter() - zytmp
                            # if iteration_now+1 == int(len(train_loader)):
                            #     push_msg, send_msg = None, None
                            idx = args.local_rank
                            zytmp = time.perf_counter()
                            # rpc.rpc_sync("finetune_worker", rpc_worker.print_rpc_model, args=())
                            
                            if args.transfer_finetune:
                                fm = model.finetune_module
                            else:
                                fm = None
                            
                            if args.critical_send_optim:
                                zytmp2 = time.perf_counter()
                                # concurrent.futures.wait([send_prepare_future])
                                total_send_optim_join_time += time.perf_counter() - zytmp2
                                updated_memory, overlap_nid, sends_thread1, send_prepare_time, new_sort_time, attract_time, updated_mem_time, assign_mem_time, other_time \
                                    = model.update_memory_and_send_optim(
                                        b, update_length, chain_local_rank, chain_world_size, 
                                        p2p_groups[idx], mem, mail, push_msg, send_msg, 
                                        edge_feats=cache.target_edge_features,
                                        event=transform_events[i],
                                        finetune_model=fm,
                                        iteration_now=iteration_now,
                                    )
                            else:
                                updated_memory, overlap_nid, sends_thread1, send_prepare_time, new_sort_time, attract_time, updated_mem_time, assign_mem_time, other_time \
                                    = model.update_memory_and_send(
                                        b, update_length, chain_local_rank, chain_world_size, 
                                        p2p_groups[idx], mem, mail, push_msg, send_msg, 
                                        edge_feats=cache.target_edge_features.to(device, non_blocking=True),
                                        event=transform_events[i],
                                        finetune_model=fm,
                                        iteration_now=iteration_now
                                    )
                            total_mu_update_time += time.perf_counter() - zytmp + time_pre_critical_process
                        
                            total_upd_mem_send_send_prepare_time += send_prepare_time
                            total_upd_mem_send_attract_time += attract_time
                            total_upd_mem_send_updated_mem_time += updated_mem_time + time_pre_critical_process
                            total_upd_mem_send_assign_mem_time += assign_mem_time
                            total_upd_mem_send_other_time += other_time
                            total_upd_mem_send_new_sort_time += new_sort_time
                            t4 = time.time()
                            # pass

                        t5 = time.time()
                        # print("--------------")
                        # print(t2-t1)
                        # print(t3-t2)
                        # print(t4-t3)
                        # print(t5-t4)
                        total_memory_update_time += time.perf_counter() - memory_update_start_time
                        # print("um::", updated_memory)
                        nvtx.range_pop()
                        
                        # if args.local_rank == 1:
                        #     while True:
                        #         pass
                    memory_exchange_stream.synchronize()
                    if args.determinism_debug:
                        print(
                            f"[DET] epoch={e} iter={iteration_now} rank={args.local_rank} "
                            f"stage=memory_updated updated_sum={tensor_sum(updated_memory):.12f}",
                            flush=True,
                        )
                    
                    if sends_thread2 is not None:
                        sends_thread2.join()
                        sends_thread2 = None
                    
                    # =============== Model Train ===============
                    nvtx.range_push("model train" + str(i))
                    train_stream = torch.cuda.Stream(device=device)
                    with torch.cuda.stream(train_stream):
                        model_train_start_time = time.perf_counter()
                        zy_start = time.perf_counter()
                        
                        if args.transfer_finetune:
                            fm = model.finetune_module
                        else:
                            fm = None
                        
                        # train_events[0].record()
                        if args.use_memory:
                            b = mfgs[0][0]
                            if args.critical_send_optim:
                                model.prepare_input_optim(b, updated_memory, overlap_nid, iteration_now=iteration_now, finetune_module=fm, 
                                                    rank=chain_local_rank, world_size=chain_world_size)    
                            else:
                                model.prepare_input(b, updated_memory, overlap_nid, iteration_now=iteration_now, finetune_module=fm)

                        if args.in_batch_finetune:
                            if ae_figure == "19":
                                train_events[8].record()
                            model.finetune_module(b, iteration_now, cache.target_edge_features)
                            if ae_figure == "19":
                                train_events[9].record()
                        if args.transfer_finetune:
                            model.finetune_module.finetune_neg(b, iteration_now, cache.target_edge_features)
                            

                        # torch.cuda.synchronize()
                        total_train_prepare_time += time.perf_counter() - zy_start
                        train_events[1].record()
                        train_events[6].record()
                    
                        # Train
                        zy_start = time.perf_counter()
                        

                        if args.thread_overlap_sample:
                            def sample_and_fetch(next_target_nodes, next_ts, next_eid):
                                if next_target_nodes is None:
                                    return
                                torch.cuda.set_device(device=device)
                                sample_fetch_stream = torch.cuda.Stream(device=device)
                                with torch.cuda.stream(sample_fetch_stream):
                                    sampling(next_target_nodes, next_ts, next_eid)
                                sample_fetch_stream.synchronize()
                                # q_input.put(next_data)
                                next_mfgs, next_eid = next_data
                                nodes, edges = next_mfgs[0][0].srcdata['ID'], next_mfgs[0][0].edata['ID']
                                if fetchClient.dim_node != 0:
                                    num_nodes = nodes.shape[0]
                                    fetchClient.shm_nodes[0] = num_nodes
                                    fetchClient.shm_nodes[1:num_nodes+1] = nodes[:]
                                if fetchClient.dim_edge != 0:
                                    num_edges = edges.shape[0]
                                    fetchClient.shm_edges[0] = num_edges
                                    num_target_edges = len(next_eid)
                                    fetchClient.shm_target_edges[0] = num_target_edges
                                    fetchClient.shm_edges[1:num_edges+1], fetchClient.shm_target_edges[1:num_target_edges+1] = edges[:], torch.tensor(next_eid)
                                fetchClient.event1.set()
 
                            # start next sampling thread
                            if has_next:
                                sampling_thread = finetune_executor.submit(sample_and_fetch, next_target_nodes, next_ts, next_eid)
                        else:
                            if has_next:
                                # q_input.put(next_data)
                                next_mfgs, next_eid = next_data
                                nodes, edges = next_mfgs[0][0].srcdata['ID'], next_mfgs[0][0].edata['ID']
                                if fetchClient.dim_node != 0:
                                    num_nodes = nodes.shape[0]
                                    fetchClient.shm_nodes[0] = num_nodes
                                    fetchClient.shm_nodes[1:num_nodes+1] = nodes[:]
                                if fetchClient.dim_edge != 0:
                                    num_edges = edges.shape[0]
                                    fetchClient.shm_edges[0] = num_edges
                                    num_target_edges = len(next_eid)
                                    fetchClient.shm_target_edges[0] = num_target_edges
                                    fetchClient.shm_edges[1:num_edges+1], fetchClient.shm_target_edges[1:num_target_edges+1] = edges[:], torch.tensor(next_eid)
                                fetchClient.event1.set()
                        optimizer.zero_grad()
                        # torch.cuda.synchronize()
                        total_train_shm_time += time.perf_counter() - zy_start
                        train_events[2].record()

                        zy_start = time.perf_counter()
                        embed = model(mfgs, return_embed=True)
                        # logging.info(f"Iter[{iteration_now}] Rank[{args.local_rank}] model embed{embed.sum()}")

                        # if args.check_embedding_stable:
                        #     model.memory.check_embedding_stable(mfgs[0][0], embed)
                        
                        # torch.cuda.synchronize()
                        total_train_embedding_time += time.perf_counter() - zy_start
                        
                        train_events[7].record()
                        zy_start = time.perf_counter()
                        # only a little time, not the backward bottleneck
                        # embed = embed.detach()
                        pred_pos, pred_neg = model.predict_edge(embed)
                        # logging.info(f"Iter[{iteration_now}] Rank[{args.local_rank}] predict {pred_pos.sum()}, {pred_neg.sum()}")
                        # input()
                        # trigger_debugger(device)
                        # pred_pos, pred_neg = model(mfgs)
                        # print("Forward over.")
                        # torch.cuda.synchronize()
                        total_train_model_time += time.perf_counter() - zy_start
                        train_events[3].record()
                
                        # exit(0)
                        zy_start = time.perf_counter()
                        # print("pos length {}, neg length {}".format(pred_pos.shape[0], pred_neg.shape[0]))
                        loss = criterion(pred_pos, torch.ones_like(pred_pos))
                        loss += criterion(pred_neg, torch.zeros_like(pred_neg))
                        iteration_loss = float(loss.detach())
                        if args.determinism_debug:
                            print(
                                f"[DET] epoch={e} iter={iteration_now} rank={args.local_rank} "
                                f"stage=forward loss={iteration_loss:.12f}",
                                flush=True,
                            )
                        # print("Iteration {}, Rank {}, Loss {:.10f}, Pos acc {}, Neg acc {}".format(
                        #     iteration_now, args.local_rank, iteration_loss,
                        #     (pred_pos>0.5).sum().item()/pred_pos.shape[0],
                        #     (pred_neg<0.5).sum().item()/pred_neg.shape[0]
                        # ))
                        total_loss += iteration_loss * num_target_nodes
                        
                        # torch.cuda.synchronize()
                        total_train_loss_time += time.perf_counter() - zy_start
                        train_events[4].record()
                        zy_start = time.perf_counter()

                        # zy_start = time.perf_counter()
                        # with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True) as prof:
                        # with torch.autograd.set_detect_anomaly(True):
                        loss.backward()
                        tmp_loss_time = time.perf_counter() - zy_start
                        train_events[5].record()
                        train_events[5].synchronize()
                        if ae_figure == "19" and args.in_batch_finetune:
                            refinement_seconds += train_events[8].elapsed_time(train_events[9]) / 1000.0
                        total_train_backward_time += train_events[4].elapsed_time(train_events[5]) / 1000.
                        total_train_backward_time_cpu += tmp_loss_time
                        
                    train_stream.synchronize()
                    total_model_train_time += time.perf_counter() - model_train_start_time

                    nvtx.range_pop()
                    # =============== Model Update ===============
                    nvtx.range_push("param update" + str(i))
                    model_update_start_time = time.perf_counter()
                    model_update_events = [torch.cuda.Event(enable_timing=True) for _ in range(5)]
                    model_update_events[0].record()
                    # sync parameters
                    sync_model(model, is_training=1, group=grad_group)
                    # transfer
                    # tmp = time.perf_counter()
                    # sub-batch boundaries
                    is_epoch_last = (iteration_now + 1) == int(len(train_loader))
                    if hasattr(train_loader.sampler, "get_window_position"):
                        is_subbatch_first, is_subbatch_last, sub_idx = train_loader.sampler.get_window_position(iteration_now)
                    else:
                        is_subbatch_first = (iteration_now % args.sync_round == 0)
                        is_subbatch_last = ((iteration_now + 1) % args.sync_round == 0) or is_epoch_last
                        sub_idx = iteration_now // args.sync_round
                    if is_epoch_last:
                        is_subbatch_last = True
                    
                    # A one-rank chain has no parameter P2P. For larger chains,
                    # every emitted window contains a whole number of chain
                    # rounds, so the final logical batch belongs to the last rank.
                    if chain_world_size == 1:
                        skip_recv = True
                        skip_send = True
                    else:
                        skip_recv = is_subbatch_first and chain_local_rank == 0
                        skip_send = is_subbatch_last and chain_local_rank == chain_world_size - 1

                    if param_send_task is not None:
                        param_send_task.wait()
                        param_send_task = None

                    if not skip_recv:
                        if chain_local_rank != 0 or flag:
                            src = chain_prev_rank
                            params = [param.data for param in model.parameters()]
                            # 使用 stream 来 overlap 通信和计算
                            nvtx.range_push("param recv" + str(i))
                            # model_update_stream = torch.cuda.Stream(device=device)
                            # # print(f"Params: Rank {args.rank} start to recv from {src} in iteration {iteration_now}")
                            # with torch.cuda.stream(model_update_stream):
                            #     recv(params, src, param_p2p_groups[src], device)
                            # model_update_stream.synchronize()
                            # recv_task = AsyncParamRecvTask(params, src, param_p2p_groups[src], device)
                            recv_task = AsyncParamRecvTask(params, local_rank_to_global(src), param_groups, device)
                            recv_task.wait()
                            nvtx.range_pop()
                        else:
                            pull_model(model, model_data)
                    else:
                        # sub-batch start/end: break ring for rank0
                        if not flag and chain_local_rank == 0:
                            pull_model(model, model_data)
                    flag = True
                    # ttt += time.perf_counter() - tmp
                    # torch.cuda.synchronize()
                    model_update_events[1].record()

                    # update the model
                    # optim_step_start_time = time.perf_counter()
                    # if args.speculate:
                    #     opt.step(context_id)
                    # else:
                    optimizer.step()
                
                    # total_optim_step_time += time.perf_counter() - optim_step_start_time
                    model_update_events[2].record()
                    # send_time = time.perf_counter()
                    if not skip_send:
                        dst = chain_next_rank
                        params = [param.detach().clone() for param in model.parameters()]
                        model_update_events[4].record()
                        # params = [param.data.clone() for param in model.memory_updater.updater.parameters()]
                        # flat_tensor = torch.cat([p.flatten() for p in params])
                        # dist.isend(flat_tensor, dst=dst, group=groups[idx])
                        # params = [torch.zeros(1, device=device)]
                        # sends_thread2 = threading.Thread(target=send, args=(params, dst, param_p2p_groups[args.rank], device))
                        # sends_thread2.start()
                        # param_send_task = AsyncParamSendTask(params, dst, param_p2p_groups[args.rank])
                        param_send_task = AsyncParamSendTask(params, local_rank_to_global(dst), param_groups)
                        # print(f"Params: Rank {args.rank} start send to {dst} in iteration {iteration_now}")
                        # send_sync(params, dst, param_p2p_groups[args.rank], device)
                    else:
                        # 最后一个步骤写回到 CPU Memory
                        push_model(model, model_data)
                        model_update_events[4].record()
                    # else:
                    #     model_update_events[4].record()  # sub-batch last: no send, but record event for timing
                    # torch.cuda.synchronize()
                    nvtx.range_pop()
                    # total_param_send_time += time.perf_counter() - send_time
                    model_update_events[3].record()
                    # total_model_update_time += time.perf_counter() - model_update_start_time
                    model_update_events[3].synchronize()

                    total_model_update_time += model_update_events[0].elapsed_time(model_update_events[3]) / 1000.0
                    total_param_recv_time += model_update_events[0].elapsed_time(model_update_events[1]) / 1000.0
                    total_optim_step_time += model_update_events[1].elapsed_time(model_update_events[2]) / 1000.0
                    total_param_clone_time += model_update_events[2].elapsed_time(model_update_events[4]) / 1000.0
                    total_param_send_time += model_update_events[4].elapsed_time(model_update_events[3]) / 1000.0

                    # Sub-batch sync: parameters + memory
                    
                    if args.sub_chain_num > 1 and is_subbatch_last:
                        if param_send_task is not None:
                            param_send_task.wait()
                            param_send_task = None
                        # ensure all chains reach sub-batch boundary before sync
                        if sends_thread1 is not None:
                            sends_thread1.join()
                        sends_thread1 = None
                        if sends_thread2 is not None:
                            sends_thread2.join()
                        sends_thread2 = None
                        dist.barrier()
                        print(f"Rank {args.rank} start to sync in iteration {iteration_now}")
                        # param average across chain leaders
                        if chain_local_rank == chain_world_size - 1:
                            for param in model.parameters():
                                dist.all_reduce(param.data, op=dist.ReduceOp.SUM, group=leader_group)
                                param.data /= float(args.sub_chain_num)
                        # broadcast to all ranks in chain
                        for param in model.parameters():
                            dist.broadcast(param.data, src=local_rank_to_global(chain_leader_rank), group=chain_group)
                        # Every chain tail wrote its pre-average parameters to the
                        # shared CPU cache above. Replace that racy value with the
                        # synchronized model before the next window can pull it.
                        if args.local_rank == 0:
                            push_model(model, model_data)
                        print(f"Rank {args.rank} parameter sync over in iteration {iteration_now}")
                        # memory sync for nodes in this sub-batch
                        if hasattr(model.memory, "subbatch_nodes"):
                            if sub_idx < len(model.memory.subbatch_nodes):
                                nodes = model.memory.subbatch_nodes[sub_idx]
                                model.memory.sync_memory_subbatch(
                                    nodes, device, args.memory_sync,
                                    leader_group, chain_group,
                                    local_rank_to_global(chain_leader_rank), chain_local_rank == (chain_world_size - 1),
                                    args.sub_chain_num
                                )
                        # Non-leaders share the leader's CPU memory. Do not let
                        # them enter the next window before leader writeback ends.
                        dist.barrier()
                        print(f"Rank {args.rank} sync over in iteration {iteration_now}")

                    if args.determinism_debug:
                        print(
                            f"[DET] epoch={e} iter={iteration_now} rank={args.local_rank} "
                            f"stage=optimizer_done model_sum={model_sum():.12f} "
                            f"optimizer_sum={optimizer_sum():.12f}",
                            flush=True,
                        )

                    iteration_now += 1
                    if not has_next:
                        break

                    cache_edge_ratio_sum += cache.cache_edge_ratio
                    cache_node_ratio_sum += cache.cache_node_ratio
                    total_samples += num_target_nodes
                    i += 1
        
        if param_send_task is not None:
            param_send_task.wait()
            param_send_task = None

        if args.determinism_debug:
            print(
                f"[DET] epoch={e} rank={args.local_rank} stage=epoch_end "
                f"model_sum={model_sum():.12f} "
                f"memory_sum={tensor_sum(model.memory.node_memory):.12f} "
                f"optimizer_sum={optimizer_sum():.12f}",
                flush=True,
            )

        train_time_start_end = time.perf_counter()
        model.stable_node = torch.empty(0, dtype=torch.long, device=device)
        memory_transform_size = model.send_memory_size
        model.send_memory_size = 0
        
        if args.local_rank == 0:
                print('Epoch {:d}/{:d} | Iter {:d}/{:d} | Throughput {:.2f} samples/s | Loss {:.4f} | Cache node ratio {:.4f} | Cache edge ratio {:.4f} | Total Sampling Time {:.2f}s | Total Feature Fetching Time {:.2f}s | Total Memory Update Time {:.2f}s | Total Model Train Time {:.2f}s | Total Model Update Time {:.2f}s | Total Time {:.2f}s'.format(e + 1, args.epoch, i + 1, int(len(
                    train_loader)/args.local_world_size), total_samples * args.local_world_size / (train_time_start_end - train_time_start), total_loss, cache_node_ratio_sum / (i + 1), cache_edge_ratio_sum / (i + 1), total_sampling_time, total_feature_fetch_time, total_memory_update_time, total_model_train_time, total_model_update_time, time.time() - start_time))
                print('Epoch {:d} memory transform size {:.2f} MB and model transform size {:.2f} MB'.format(e + 1, memory_transform_size, sum([param.numel()*param.element_size() for param in model.parameters()])*i/1000/1000))
                print('Epoch {:d} total send optim join time {:.2f}s'.format(e + 1, total_send_optim_join_time))
        print("Finished epoch {}, Rank {}. Total samples processed: {}".format(e+1, args.local_rank, total_sample_num))
        # input()
        # if record and not args.ncu_profiling:
        if False:
            # 获取 transform events的时间，并输出到 csv 中
            # 首先将 event 的时间记录到四个列表中
            transform_recv_start = []
            transform_recv_end = []
            transform_send_start = []
            transform_send_end = []

            for j in range(len(transform_events)):
                try:
                    transform_recv_start.append(args.standard_event.elapsed_time(transform_events[j]["memory_irecv_start"]) / 1000.0)
                except:
                    transform_recv_start.append(0.0)
                try:
                    transform_recv_end.append(args.standard_event.elapsed_time(transform_events[j]["memory_irecv_end"]) / 1000.0)
                except:
                    transform_recv_end.append(0.0)
                try:
                    transform_send_start.append(args.standard_event.elapsed_time(transform_events[j]["memory_isend_start"]) / 1000.0)
                except:
                    transform_send_start.append(0.0)
                try:
                    transform_send_end.append(args.standard_event.elapsed_time(transform_events[j]["memory_isend_end"]) / 1000.0)
                except:
                    transform_send_end.append(0.0)
            # 然后将这些时间写入到 csv 文件中，每行对应一个 batch
            with open('transform_events'+str(args.local_rank)+".csv", 'w') as f:
                writer = csv.writer(f)
                writer.writerow(['Epoch', 'Batch', 'Recv Start', 'Recv End', 'Send Start', 'Send End'])
                for j in range(len(transform_recv_start)):
                    writer.writerow([0, j, transform_recv_start[j], transform_recv_end[j], transform_send_start[j], transform_send_end[j]])
            record = False
        torch.cuda.synchronize()
        epoch_time = time.time() - start_time
        epoch_time_sum += epoch_time
        # Validation
        val_start = time.time()

        # rpc_memory_updater = None
        # model_memory = None
        # if args.speculate:
        #     rpc_memory_updater = remote_memory_updater_rref.to_here()
        #     model_memory = rpc.rpc_sync(
        #         "finetune_worker", rpc_worker.get_model_memory, args=()
        #     )
        val_ap, val_auc = evaluate(
            val_loader, sampler, model, criterion, cache, device, val_groups, is_speculate=False)

        val_res = torch.tensor([val_ap, val_auc]).to(device)
        torch.distributed.all_reduce(val_res)
        val_res /= args.local_world_size
        val_ap, val_auc = val_res[0].item(), val_res[1].item()

        val_end = time.time()
        val_time = val_end - val_start
        
        if args.local_rank == 0:
            print(f'Epoch {e + 1}/{args.epoch}, val_ap: {val_ap:.4f}, val_auc: {val_auc:.4f}')
            if hasattr(args, "reference_validation"):
                row = dict(method="PipeTGL", dataset=args.data, epoch=e + 1,
                           batch_size=args.batch_size, seed=args.seed, gpus=1,
                           train_seconds=epoch_time, native_train_loss=float(total_loss),
                           events=total_samples // 3,
                           events_per_second=total_samples / (3 * epoch_time),
                           **args.reference_validation)
                print("BENCHMARK_EPOCH " + json.dumps(row, allow_nan=False), flush=True)
        
        if args.check_support_node_stable:
            if args.local_rank == 0:
                # 将 model.node_cos 写入到文件中，每行对应一个节点的 list
                with open('cos_data/node_cos_rank'+str(args.local_rank)+str(iteration_now//args.world_size)+'.txt', 'w') as f:
                    # model.node_cos 是一个 dict
                    for key in model.node_cos:
                        f.write(f"{model.node_cos[key]}\n")
        
        # 重置 model.node_cos
        model.node_cos = dict()
        model.support_stable_node = torch.empty(0, dtype=torch.long)
        model.target_stable_node = torch.empty(0, dtype=torch.long)

        # metrics = torch.tensor([epoch_time, val_ap, val_auc, cache_edge_ratio_sum,
        #                         cache_node_ratio_sum, total_samples,
        #                         total_sampling_time, total_feature_fetch_time,
        #                         total_memory_update_time,
        #                         total_memory_write_back_time,
        #                         total_model_train_time,
        #                         total_model_update_time]).to(device)
        # torch.distributed.all_reduce(metrics)
        # metrics /= args.world_size
        # epoch_time, val_ap, val_auc, cache_edge_ratio_sum, cache_node_ratio_sum, \
        #     total_samples, total_sampling_time, total_feature_fetch_time, \
        #     total_memory_update_time, total_memory_write_back_time, \
        #     total_model_train_time, total_model_update_time = metrics.tolist()

        if args.local_rank == 0:
            logging.info("Epoch {:d}/{:d} | train loss {:.4f} | Validation ap {:.4f} | Validation auc {:.4f} | Train time {:.2f} s | Validation time {:.2f} s | Train Throughput {:.2f} samples/s | Cache node ratio {:.4f} | Cache edge ratio {:.4f} | Total Sampling Time {:.2f}s | Total Feature Fetching Time {:.2f}s | Total Memory Update Time {:.2f}s | Total Model Train Time {:.2f}s | Total Model Update Time {:.2f}s".format(
                e + 1, args.epoch, total_loss, val_ap, val_auc, epoch_time, val_time, total_samples * args.local_world_size / epoch_time, cache_node_ratio_sum / (i + 1), cache_edge_ratio_sum / (i + 1), total_sampling_time, total_feature_fetch_time, total_memory_update_time, total_model_train_time, total_model_update_time))
            logging.info("Total param recv time {:.2f}s".format(total_param_recv_time))
            logging.info("Total optim step time {:.2f}s".format(total_optim_step_time))
            logging.info("Total param send time {:.2f}s".format(total_param_send_time))
            
            logging.info("In memory update: send time {:.2f}s, recv_mem time {:.2f}s, push_msg time {:.2f}s, update time {:.2f}s, recv size: {:.2f}MB".format(total_mu_send_time, total_mu_recv_mem_time, total_mu_push_msg_time, total_mu_update_time, total_recv_mem_size * 4.0 / 1000.0 / 1000.0))
            logging.info("In memory update recv mem: recv time {:.2f}s, cat time {:.2f}s, sort time {:.2f}s".format(total_mu_recv_mem_recv_time, total_mu_recv_mem_cat_time, total_mu_recv_mem_sort_time))
            logging.info("In memory update recv mem cp: cp1 time {:.2f}s, cp2 time {:.2f}s, cp3 time {:.2f}s".format(total_mu_recv_mem_cp1_time, total_mu_recv_mem_cp2_time, total_mu_recv_mem_cp3_time))
            logging.info("In model train: prepare input time {:.2f}s, shm time {:.2f}s, model time {:.2f}s, loss time {:.2f}s, backward time {:.2f}s".format(total_train_prepare_time, total_train_shm_time, total_train_model_time, total_train_loss_time, total_train_backward_time))
            logging.info("In memory update update and send: send_prepare time {:.2f}s, new_sort time {:.2f}s, attract time {:.2f}s, updated_mem time {:.2f}s, assign_mem time {:.2f}s, other time {:.2f}s, send size: {:.2f}MB".format(total_upd_mem_send_send_prepare_time, total_upd_mem_send_new_sort_time, total_upd_mem_send_attract_time, total_upd_mem_send_updated_mem_time, total_upd_mem_send_assign_mem_time, total_upd_mem_send_other_time, total_send_mem_size * 4.0 / 1000.0 / 1000.0))
            logging.info("Total finetune join time {:.2f}s".format(total_finetune_join_time))
            # print(ttt)
            auc_list.append(val_auc)
            loss_list.append(total_loss)
            if len(tb_list) == 0:
                tb_list.append(epoch_time)
                train_list.append(train_time_start_end - train_time_start)
            else:
                tb_list.append(epoch_time+tb_list[-1])
            train_list.append(train_time_start_end - train_time_start + train_list[-1])
            
            # print("Total loss backward time {:.2f}s/{:.2f}s".format(total_train_backward_time_cpu, total_train_backward_time))

        # assign to timeline
        timeline.reset_time()
        timeline.all_time = train_time_start_end - train_time_start
        timeline.sample = total_sampling_time
        timeline.sample_join = total_sample_join
        timeline.sample_next = total_sample_next
        timeline.sample_sample = total_sample_sample
        timeline.fetch = total_feature_fetch_time
        timeline.memory_send_join = total_mu_send_time
        timeline.memory_recv = total_mu_recv_mem_recv_time
        timeline.memory_recv_post_processing = total_mu_recv_mem_cat_time + total_mu_recv_mem_sort_time
        timeline.memory_update = total_mu_push_msg_time + total_mu_update_time
        timeline.model_train = total_model_train_time
        timeline.refinement_seconds = refinement_seconds
        timeline.model_train_prepare = total_train_prepare_time
        timeline.model_train_shm = total_train_shm_time
        timeline.model_train_embedding = total_train_embedding_time
        timeline.model_train_model = total_train_model_time
        timeline.model_train_loss = total_train_loss_time
        timeline.model_train_backward = total_train_backward_time
        timeline.model_param_recv = total_param_recv_time
        timeline.model_param_step = total_optim_step_time
        timeline.model_param_send = total_param_send_time
        timeline.model_param_clone = total_param_clone_time
        timeline.rpc_wait = total_finetune_join_time
        
        if not args.ncu_profiling:
            timeline.distribute_write(args.local_rank)

        if args.local_rank == 0 and val_ap > best_ap:
            best_e = e + 1
            best_ap = val_ap
            logging.info(
                "Best val AP: {:.4f} & val AUC: {:.4f}".format(val_ap, val_auc))

    profile_filename = "profile_log" + str(args.local_rank) + ".txt"

    # torch.cuda.cudart().cudaProfilerStop()
    # with open(profile_filename, "w") as f:
    #     f.write(prof.key_averages().table(sort_by="cuda_time_total", row_limit=500))
    

    if args.local_rank == 0:
        logging.info('Avg epoch time: {}'.format(epoch_time_sum / args.epoch))
        print(f'auc_list={auc_list}')
        print(f'loss_list={loss_list}')
        print(f'tb_list={tb_list}')
        print(f'train_list={train_list}')
        
        # 将当前的 list 保存到一个 .log 文件中，文件名为 {args.data}-({args.sub_chain_num}, {args.world_size}, {args.sync_round}).log
        # 保存四行，每行一个 list
        # 文件名：{args.data}-({args.sub_chain_num}, {args.world_size}, {args.sync_round}).log
        # log_filename = f'{args.data}-{args.gnn_type}-{args.world_size}-{args.critical_recv_optim}-testall-bs{args.batch_size}.log'
        if args.log_name != "x.log":
            log_filename = args.log_name
        
            # 如果希望保存在指定目录，可改成例如 os.path.join("logs", log_filename)
            log_path = os.path.join("logs", log_filename)
            
            # 写入四行，每行一个 list
            with open(log_path, 'w', encoding='utf-8') as f:
                f.write(','.join(map(str, auc_list)) + '\n')
                f.write(','.join(map(str, loss_list)) + '\n')
                f.write(','.join(map(str, tb_list)) + '\n')
                f.write(','.join(map(str, train_list)) + '\n')
                f.write(','.join(map(str, rank_window_batch_counts)) + '\n')
            
            print(f'Saved log to {log_path}')
    
    # exit(0)


    # finetune_executor.shutdown()
    torch.distributed.barrier()

    return best_e

tb = 0

def push_model(model, model_data):
    i = 0
    for param in model.parameters():
        model_data[i][:] = param.data[:].to('cpu')
        i += 1

def pull_model(model, model_data):
    i = 0
    for param in model.parameters():
        param.data[:] = model_data[i][:].to(f'cuda:{args.local_rank}')
        i += 1

def _resolve_cuda_device(device, tensors=None):
    if device is not None:
        return torch.device(device)
    if tensors:
        return tensors[0].device
    return torch.device(f'cuda:{torch.cuda.current_device()}')


def _prepare_p2p_tensors(tensors, device):
    if tensors is None:
        return [torch.tensor([dist.get_rank()], device=device)]
    return [tensor.contiguous() for tensor in tensors]

def resolve_global_rank(rank: int) -> int:
    world_size = dist.get_world_size()
    if rank < 0 or rank >= world_size:
        raise ValueError(f"rank {rank} is out of range for world_size {world_size}")
    return rank

def send(tensors: list, target: int, group: object = None, device = None):
    cuda_device = _resolve_cuda_device(device, tensors)
    torch.cuda.set_device(device=cuda_device)
    target = resolve_global_rank(target)
    if target == dist.get_rank():
        return
    tensors = _prepare_p2p_tensors(tensors, cuda_device)
    ops = [dist.P2POp(dist.isend, tensor, target, group) for tensor in tensors]
    reqs = dist.batch_isend_irecv(ops)
    for req in reqs:
        req.wait()

def send_sync(tensors: list, target: int, group: object = None, device = None):
    cuda_device = _resolve_cuda_device(device, tensors)
    torch.cuda.set_device(device=cuda_device)
    target = resolve_global_rank(target)
    
    if tensors is None:
        tensor = torch.tensor([cuda_device.index], device=cuda_device)
        req = dist.isend(tensor, target, group)
        req.wait()
    else:
        tensors = _prepare_p2p_tensors(tensors, cuda_device)
        ops = [dist.P2POp(dist.isend, tensor, target, group) for tensor in tensors]
        reqs = dist.batch_isend_irecv(ops)
        for req in reqs:
            req.wait()


def recv(tensors: list, target: int, group: object = None, device = None):
    cuda_device = _resolve_cuda_device(device, tensors)
    torch.cuda.set_device(device=cuda_device)
    target = resolve_global_rank(target)
    if target == dist.get_rank():
        return
    use_signal = tensors is None
    recv_tensors = _prepare_p2p_tensors(tensors, cuda_device)
    ops = [dist.P2POp(dist.irecv, tensor, target, group) for tensor in recv_tensors]
    reqs = dist.batch_isend_irecv(ops)
    for req in reqs:
        req.wait()
    if use_signal:
        return recv_tensors[0].sum() == target


def send_cpu(tensors: list, target: int, group: object = None):
    target = resolve_global_rank(target)
    if target == dist.get_rank():
        return
    reqs = [dist.isend(tensor, target, group) for tensor in tensors]
    for req in reqs:
        req.wait()


def recv_cpu(tensors: list, target: int, group: object = None):
    target = resolve_global_rank(target)
    if target == dist.get_rank():
        return
    reqs = [dist.irecv(tensor, target, group) for tensor in tensors]
    for req in reqs:
        req.wait()


class AsyncParamSendTask:
    def __init__(self, tensors: list, target: int, group: object):
        self.tensors = [tensor.detach().to('cpu', copy=True) for tensor in tensors]
        self.target = target
        self.group = group
        self.error = None
        self.thread = threading.Thread(target=self._run)
        self.thread.start()

    def _run(self):
        try:
            send_cpu(self.tensors, self.target, self.group)
        except Exception as exc:
            self.error = exc

    def wait(self):
        self.thread.join()
        if self.error is not None:
            raise self.error


class AsyncParamRecvTask:
    def __init__(self, params: list, target: int, group: object, device):
        self.buffers = [torch.empty_like(param, device='cpu') for param in params]
        self.params = params
        self.target = target
        self.group = group
        self.device = device
        self.error = None
        self.thread = threading.Thread(target=self._run)
        self.thread.start()

    def _run(self):
        try:
            recv_cpu(self.buffers, self.target, self.group)
        except Exception as exc:
            self.error = exc

    def wait(self):
        self.thread.join()
        if self.error is not None:
            raise self.error
        for param, buffer in zip(self.params, self.buffers):
            param.copy_(buffer.to(self.device))

from torch.utils.cpp_extension import load
if __name__ == '__main__':
    # 设置随机数种子
    # setup_seed(20)
    # mydist = load(name="mydist", sources=["src/comm.cpp"], verbose=True)
    main()

    # powered by tyf
    # 🤔️ = 1
    # 😄 = 🤔️ + 📖
    # print(f"{😄+💧}")
