# 测试 shared_memory 是否可以传递梯度
import torch.distributed.autograd
import dgl
import torch
import threading
from torch.multiprocessing import Process, Queue
import torch.multiprocessing as mp
from dgl.utils.shared_mem import create_shared_mem_array, get_shared_mem_array
import os

from torch.distributed.autograd import backward as dist_backward
from torch.distributed.autograd import get_gradients
from torch.distributed.optim import DistributedOptimizer
import torch.distributed.rpc as rpc

class SharedMemoryGradientTest(torch.nn.Module):
    def __init__(self):
        super(SharedMemoryGradientTest, self).__init__()
        # In another process
        self.linear = torch.nn.Linear(10, 5)
    def forward(self, x):
        return self.linear(x)

model = None

def get_model():
    global model
    if model is None:
        model = SharedMemoryGradientTest()
        print(f"[{rpc.get_worker_info().name}] model initialized.")
    return model

def remote_forward():
    global model
    x = get_shared_mem_array('input_tensor', (10, ), torch.float32)
    return model(x)

# def get_remote_model_gradients():
#     global model

def get_model_param_rref():
    global model
    return [rpc.RRef(param) for param in model.parameters()]

def print_model_params():
    global model
    for name, param in model.named_parameters():
        print(f"[{rpc.get_worker_info().name}] {name}: {param}")

# main thread
def run_master():
    model_init = rpc.rpc_sync("worker", get_model)
    model_rref = rpc.remote("worker", get_model)
    params = rpc.rpc_sync("worker", get_model_param_rref, args=())
    optim = DistributedOptimizer(
        torch.optim.SGD,
        params,
        lr=0.01,
    )
    # x = torch.randn(10, requires_grad=True)
    # x 通过 shared memory 创建
    x = create_shared_mem_array('input_tensor', (10, ), torch.float32)
    torch.ones(10, out=x)
    # output_rref = rpc.rpc_sync("worker", remote_forward, args=(model_rref.to_here()))

    # print("[Master] Output:", output_rref)
    rpc.rpc_sync("worker", print_model_params, args=())
    print("==========================================================")
    with torch.distributed.autograd.context() as context_id:
        output_rref = rpc.rpc_sync("worker", remote_forward, args=())
        # output_rref = output_rref.local_value()
        print("[Master] Output:", output_rref)
        loss = (output_rref * 2).sum()
        dist_backward(context_id, [loss])
        
        # 获取远程模型的梯度
        grads = get_gradients(context_id)
        for p, g in grads.items():
            print(f"[Master] Gradient for {p}: {g}")
        
        # 梯度优化
        optim.step(context_id)
        
        
        rpc.rpc_sync("worker", print_model_params, args=())
        print(output_rref)

if __name__ == "__main__":
    mp.set_start_method('spawn', force=True)
    # 开启一个新的进程作为 worker
    rpc.init_rpc("worker", rank=0, world_size=1)
    print("[Master] RPC initialized.")
    run_master()
    rpc.shutdown()

# class Storage:
#     def __init__(self, local_rank):
#         self.tensor = torch.randn(10, requires_grad=True)

#         self.node_memory = create_shared_mem_array('node_memory', (10, ), torch.float32)
#         self.node_update = create_shared_mem_array('node_update', (5, ), torch.float32)
#         self.node_memory = self.tensor

# def worker(local_rank, event):
#     # 假装 storage 是 irecv 到的
#     storage = Storage(local_rank)
#     model = SharedMemoryGradientTest()
#     # 创建返回值共享内存
#     storage.node_update = model(storage.node_memory)
#     # 通知主进程可以读取结果
#     event.set()

# if __name__ == "__main__":
#     mp.set_start_method('forkserver', force=True)
#     local_rank = int(os.environ['LOCAL_RANK'])

#     event = mp.Event()
#     p = Process(target=worker, args=(1, event))
#     p.start()
#     event.wait()
#     event.clear()
    
#     # 主进程读取结果
#     ret = get_shared_mem_array('node_update', (5, ), torch.float32)
#     print("Main process received tensor:", ret)
#     # 读取梯度
#     print("ret's grad before backward:", ret.grad)
#     # 反向传播
#     ret.sum().backward()
#     p.join()
