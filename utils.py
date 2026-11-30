import torch
from torch.profiler import profile, record_function, ProfilerActivity
import os
import time
import pandas as pd
import numpy as np


def load_feat(d, rand_de=0, rand_dn=0):
    node_feats = None
    if os.path.exists("data/{}/node_features.pt".format(d)):
        node_feats = torch.load("data/{}/node_features.pt".format(d))
        if node_feats.dtype == torch.bool:
            node_feats = node_feats.type(torch.float32)
    edge_feats = None
    if os.path.exists("data/{}/edge_features.pt".format(d)):
        edge_feats = torch.load("data/{}/edge_features.pt".format(d))
        if edge_feats.dtype == torch.bool:
            edge_feats = edge_feats.type(torch.float32)
    if rand_de > 0:
        if d == "WIKI-TALK":
            edge_feats = torch.randn(7833140, rand_de)
        edge_array = edge_feats.numpy()
        np.save("data/{}/edge_features.npy".format(d), edge_array)
    if rand_dn > 0:
        if d == "WIKI-TALK":
            node_feats = torch.randn(1140149, rand_dn)
        node_array = node_feats.numpy()
        np.save("data/{}/node_features.npy".format(d), node_array)
    
    return node_feats, edge_feats

if __name__ == "__main__":
    load_feat("WIKI-TALK", 1, 0)