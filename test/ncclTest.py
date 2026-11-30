import threading
import torch
import torch.distributed as dist
import os


def send(tensors, target, group):
    ops = []
    for tensor in tensors:
        ops.append(dist.P2POp(dist.isend, tensor, target, group))
    reqs = dist.batch_isend_irecv(ops)
    for req in reqs:
        req.wait()


def recv(tensors, source, group):
    ops = []
    for tensor in tensors:
        ops.append(dist.P2POp(dist.irecv, tensor, source, group))
    reqs = dist.batch_isend_irecv(ops)
    for req in reqs:
        req.wait()


# 简单的三层模型
class SimpleModel(torch.nn.Module):
    def __init__(self):
        super(SimpleModel, self).__init__()
        self.fc1 = torch.nn.Linear(1024, 512)
        self.fc2 = torch.nn.Linear(512, 256)
        self.fc3 = torch.nn.Linear(256, 10)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = self.fc3(x)
        return x


def main():
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    groups = []
    for i in range(2):
        g = dist.new_group([i, (i + 1) % 2])
        groups.append(g)
    for i in range(2):
        g = dist.new_group([i, (i + 1) % 2])
        groups.append(g)

    print("My rank is ", rank)
    world_size = dist.get_world_size()
    torch.cuda.set_device(rank)

    # 测试张量（确保在 GPU 上）
    tensor = torch.ones(1024, device=f"cuda:{rank}")
    target = (rank + 1) % world_size

    # 创建一个简单的三层模型
    model = SimpleModel().to(f"cuda:{rank}")

    if rank == 0: # Send
        params = [param.data.clone() for param in model.parameters()]
    else:
        params = [params.data for params in model.parameters()]

    if rank == 0:
        # 启动一个接收线程
        sends_thread2 = threading.Thread(target=send, args=(params, target, groups[1]))
        sends_thread2.start()
        sends_thread2.join()
    else:
        recv(params, (rank - 1 + world_size) % world_size, groups[1])

    print(f"Rank {rank} has tensor with sum: {tensor.sum().item()}")
    print("Finalized")

    # 结束 thread
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
