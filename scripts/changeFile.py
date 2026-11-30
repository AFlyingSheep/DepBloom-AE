import torch
import numpy as np
import os
import csv

def change():
    print('change...')
    # 从.pt文件中加载PyTorch张量
    dataset = 'GDELT'
    path = './data/'
    # inPath = path + f'/{dataset}/node_features.pt'
    # outPath = path + f'/{dataset}/node_features.npy'
    # if os.path.exists(inPath):
    #     print('node...')
    #     tensor = torch.load(inPath)
    #     print(tensor.size())
    #     array = tensor.numpy()
    #     # 取前 7047 个
    #     # array = array[:7047]
    #     np.save(outPath, array)

    inPath = path + f'/{dataset}/edge_features.pt'
    outPath = path + f'/{dataset}/edge_features.npy'
    if os.path.exists(inPath): 
        print('edge...')
        tensor = torch.load(inPath)
        print(tensor.size())
        array = tensor.numpy()
        np.save(outPath, array)

def generate():
    print('generate...')
    dataset = 'LASTFM'
    path = './data/'
    inPath = path + f'/{dataset}/edges.csv'
    outPath = path + f'/{dataset}/edge_features.npy'
    if os.path.exists(outPath):
        print('already exist!')
    else:
        with open(inPath, 'r') as file:
            # 创建 CSV 读取器
            reader = csv.reader(file)
            num_lines = sum(1 for row in reader) - 1
        tensor = torch.randn((num_lines, 16))
        array = tensor.numpy()
        np.save(outPath, array)
        print('success!')
    

if __name__ == '__main__':
    # generate()
    change()