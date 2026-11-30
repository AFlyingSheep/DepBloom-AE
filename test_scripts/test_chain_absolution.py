import os
import subprocess
from itertools import product
import time

model_types = ['TGN', 'APAN', "JODIE"]
critical_recv_optim_list = [False]
# sync_round_list = [4, 8, 16, 32, 64]
sync_round_list = [16, -1]
sub_chain_num_list = [2]
# sub_chain_partition_list = ["metis", "sequential"]
sub_chain_partition_list = ["metis"]
# card_nums = [4, 8]
card_nums = [4]
# datas = ["WIKI_TALK"]
# datas = ["GDELT"]
datas = ["WIKI", "REDDIT", "WIKI_TALK"]

# batch_sizes = [600, 1600, 2400, 3200]
# batch_sizes = [1600, 2400]
# batch_sizes = [2400]
# batch_sizes = [1200]

# epochs = "40"
log_dir = "./logs"

idx = 0

for gnn_type, sync_round, sub_chain_num, sub_chain_partition, card_num, data in product(
    model_types,
    sync_round_list,
    sub_chain_num_list,
    sub_chain_partition_list,
    card_nums,
    datas,
):
    idx += 1
    print(f"Running {idx}/{len(model_types) * len(sync_round_list) * len(sub_chain_num_list) * len(sub_chain_partition_list) * len(card_nums) * len(datas)}: ")
    if data != "WIKI" and sync_round == 4:
        continue
    
    if data == "WIKI_TALK":
        epochs = "25"
        batch_size = 1200
    
    elif data == "REDDIT" or data == "WIKI":
        epochs = "50"
        batch_size = 1200

    elif data == "GDELT":
        epochs = "3"
        batch_size = 1200
    
    if sync_round == -1:
        sync_round = 10000000
    else:
        if data == "WIKI_TALK":
            sync_round = 32
        
        elif data == "REDDIT" or data == "WIKI":
            sync_round = 16

        elif data == "GDELT":
            sync_round = 32

    # 日志文件名格式：data-gnntype-card_num-critical_recv_optim.log
    log_name = f"new_chain_test/{data}-{gnn_type}-{card_num}-{sync_round}-{sub_chain_num}-{sub_chain_partition}-bs{batch_size}.log"
    log_path = os.path.join(log_dir, log_name)

    if os.path.exists(log_path):
        print(f"Skip: log already exists -> {log_path}")
        continue

    cmd = [
        "./scripts/run_single_mechine.sh",
        epochs,
        data,
        str(card_num),
        "--gnn-type", gnn_type,
        "--sub-chain-num", str(sub_chain_num),
        "--sync-round", str(sync_round),
        "--sub-chain-partition", sub_chain_partition,
        "--batch-size", str(batch_size),
        "--log-name", log_name
    ]

    env = os.environ.copy()
    env["PYTHON_GIL"] = "0"

    print("Running:", " ".join(["PYTHON_GIL=0"] + cmd))
    # 加入判断，如果程序没有正常结束（即返回码不为0），则再次运行
    try:
        subprocess.run(cmd, env=env, check=True)
    except subprocess.CalledProcessError as e:
        # 向 error.txt 中写入错误的指令
        print(f"Command failed with return code {e.returncode}")
        with open("error.txt", "a") as f:
            f.write(" ".join(["PYTHON_GIL=0"] + cmd) + "\n")
        time.sleep(10)
