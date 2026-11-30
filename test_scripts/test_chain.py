import os
import subprocess
from itertools import product
import time

model_types = ['TGN', 'APAN', "JODIE"]
critical_recv_optim_list = [True]
# sync_round_list = [4, 8, 16, 32, 64]
sync_round_list = [8]
sub_chain_num_list = [2]
# card_nums = [4, 8]
card_nums = [4]
# datas = ["WIKI_TALK"]
# datas = ["GDELT"]
# datas = ["WIKI", "REDDIT", "WIKI_TALK"]
datas = ["WIKI"]

# batch_sizes = [600, 1600, 2400, 3200]
# batch_sizes = [1600, 2400]
# batch_sizes = [3200, 4800]
# batch_sizes = [1200]
batch_sizes = [600]

# epochs = "40"
log_dir = "./logs"

# 输入节点名称
test_node_name = input("输入测试节点名称: ")

for critical_recv_optim, gnn_type, sync_round, sub_chain_num, card_num, data, batch_size in product(
    critical_recv_optim_list,
    model_types,
    sync_round_list,
    sub_chain_num_list,
    card_nums,
    datas,
    batch_sizes
):
    if data != "WIKI" and sync_round == 4:
        continue
    
    if data == "WIKI_TALK":
        epochs = "50"
    elif data == "GDELT":
        epochs = "3"
    else:
        epochs = "100"
    
    if data == "WIKI_TALK":
        sync_round = 32
    if data == "GDELT":
        sync_round = 64

    # 日志文件名格式：data-gnntype-card_num-critical_recv_optim.log
    # 如果 {test_node_name} 文件夹不存在，则创建
    if not os.path.exists(os.path.join(log_dir, test_node_name)):
        os.makedirs(os.path.join(log_dir, test_node_name))
    log_name = f"{test_node_name}/{data}-{gnn_type}-{card_num}-{critical_recv_optim}-{sync_round}-{sub_chain_num}-ft8-bs{batch_size}.log"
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
        "--mini-batch-split", "8"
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
            print(f"Command failed with return code {e.returncode}. Retrying...")
            time.sleep(30)
