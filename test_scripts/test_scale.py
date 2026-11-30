import os
import subprocess
from itertools import product
import time

model_types = ['TGN', 'APAN', "JODIE"]
critical_recv_optim_list = [True]
# sync_round_list = [4, 8, 16, 32, 64]
sync_round_list = [16]
sub_chain_num_list = [2]
# card_nums = [4, 8]
card_nums = [4, 8]
datas = ["REDDIT", "WIKI", "WIKI_TALK"]
# datas = ["REDDIT"]

# batch_sizes = [600, 1600, 2400, 3200]
batch_sizes = [2400]
# batch_sizes = [2400]
# batch_sizes = [1200]

# epochs = "40"
log_dir = "./logs"

for data, critical_recv_optim, gnn_type, sync_round, sub_chain_num, card_num, batch_size in product(
    datas,
    critical_recv_optim_list,
    model_types,
    sync_round_list,
    sub_chain_num_list,
    card_nums,
    batch_sizes
):
    if card_num == 2:
        sub_chain_num = 1
    
    if data == "WIKI":
        sync_round = 8
        batch_size = 2400
    
    if data == "REDDIT":
        sync_round = 16
        batch_size = 2400
    
    if data == "WIKI_TALK":
        sync_round = 32
        batch_size = 2800
    
    if data == "GDELT":
        sync_round = 64
        batch_size = 1200
    
    epochs = "3"
    # if data == "WIKI_TALK":
    #     sync_round = 32
    # if data == "GDELT":
    #     sync_round = 64

    # 日志文件名格式：data-gnntype-card_num-critical_recv_optim.log
    log_name = f"scale/{data}-{gnn_type}-{card_num}-{critical_recv_optim}-{sync_round}-{sub_chain_num}-scale-bs{batch_size}.log"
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
        "--batch-size", str(batch_size),
        "--log-name", log_name,
        "--transfer-finetune",
    ]

    if critical_recv_optim:
        cmd.append("--critical-recv-optim")
        cmd.append("--critical-send-optim")

    env = os.environ.copy()
    env["PYTHON_GIL"] = "0"

    print("Running:", " ".join(["PYTHON_GIL=0"] + cmd))
    # 加入判断，如果程序没有正常结束（即返回码不为0），则再次运行
    while True:
        try:
            subprocess.run(cmd, env=env, check=True)
            break  # 程序正常结束，跳出循环
        except subprocess.CalledProcessError as e:
            # print(f"Command failed with return code {e.returncode}. Retrying...")
            time.sleep(1)
