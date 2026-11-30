import os
import socket
import torch
import torch.distributed as dist


def main():
    dist.init_process_group(backend="nccl")

    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ["LOCAL_RANK"])
    local_world_size = int(os.environ["LOCAL_WORLD_SIZE"])
    group_rank = os.environ.get("GROUP_RANK", "NA")

    torch.cuda.set_device(local_rank)
    device = torch.device(f'cuda:{torch.cuda.current_device()}')

    print(
        f"host={socket.gethostname()} "
        f"rank={rank} "
        f"world_size={world_size} "
        f"local_rank={local_rank} "
        f"local_world_size={local_world_size} "
        f"group_rank={group_rank} "
        f"cuda_device={torch.cuda.current_device()}",
        f"cuda_device_id={device.index}",
        flush=True,
    )

    x = torch.tensor([rank], device="cuda")
    dist.all_reduce(x, op=dist.ReduceOp.SUM)

    print(f"rank={rank}, all_reduce_sum={x.item()}", flush=True)

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
