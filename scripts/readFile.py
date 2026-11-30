# 读取 ./data/WIKI-PEDIA/wikipedia.csv，统计边数以及节点数量
import os
import csv
import numpy as np
import torch
from collections import defaultdict
from tqdm import tqdm
import time
import random
import argparse
import sys
import pickle
import json
import math

def readFile():
    dataset = 'WIKI-TALK'
    path = './data/'
    inPath = path + f'/{dataset}/edges.csv'
    if os.path.exists(inPath):
        print('reading...')
        edge_count = 0
        node_set = set()
        with open(inPath, 'r') as file:
            reader = csv.reader(file)
            next(reader)  # 跳过表头
            for row in reader:
                if len(row) < 2:
                    continue
                src, dst = int(row[1]), int(row[2])
                node_set.add(src)
                node_set.add(dst)
                edge_count += 1
        node_count = len(node_set)
        print(f'节点数量: {node_count}')
        print(f'边数量: {edge_count}')
    else:
        print(f'File {inPath} does not exist.')

# 将 WIKI-TALK 的 txt 格式转换为 csv 格式
# 其中，txt 格式的每一行格式如下：
# src_node dst_node timestamp
# 并且，timestamp 是乱序的
# 转换后的 csv 格式如下：
# id,src_node,dst_node,timestamp,int_roll,ext_roll
# 其中，int_roll 随机生成 0, 1, 2 三个值
# ext_roll 为，前 80% 的边为 0，后 10% 的边为 1，最后 10% 的边为 2
def convertTxtToCsv():
    dataset = 'WIKI_TALK'
    path = './data/'
    inPath = path + f'/{dataset}/wiki-talk-temporal.txt'
    outPath = path + f'/{dataset}/edges.csv'
    if os.path.exists(inPath):
        print('converting...')
        edges = []
        with open(inPath, 'r') as file:
            for line in file:
                if line.startswith('#'):
                    continue
                parts = line.strip().split()
                if len(parts) < 3:
                    continue
                src, dst, timestamp = int(parts[0]), int(parts[1]), int(parts[2])
                edges.append((src, dst, timestamp))
        # 按照 timestamp 排序
        edges.sort(key=lambda x: x[2])
        total_edges = len(edges)
        with open(outPath, 'w', newline='') as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(['', 'src', 'dst', 'time', 'int_roll', 'ext_roll'])
            for i, (src, dst, timestamp) in enumerate(edges):
                int_roll = random.randint(0, 2)
                if i < total_edges * 0.8:
                    ext_roll = 0
                elif i < total_edges * 0.9:
                    ext_roll = 1
                else:
                    ext_roll = 2
                writer.writerow([i, src, dst, timestamp, int_roll, ext_roll])
        print(f'Converted {total_edges} edges and saved to {outPath}')
        
if __name__ == '__main__':
    convertTxtToCsv()
    # readFile()