import torch
from dgl.heterograph import DGLBlock

from gnnflow.models.modules.layers import TimeEncode
import math
import torch.nn.functional as F

class NoUpdater(torch.nn.Module):
    def __init__(self):
        super(NoUpdater, self).__init__()
        
    def forward(self, node_feat):
        return node_feat

class GRUMemeoryUpdater(torch.nn.Module):
    """
    GRU memory updater proposed by TGN
    """

    def __init__(self, dim_node: int, dim_edge: int, dim_time: int,
                 dim_embed: int, dim_memory: int):
        """
        Args:
            dim_node: dimension of node features/embeddings
            dim_edge: dimension of edge features
            dim_time: dimension of time features
            dim_embed: dimension of output embeddings
            dim_memory: dimension of memory
        """
        super(GRUMemeoryUpdater, self).__init__()
        self.dim_message = 2 * dim_memory + dim_edge
        self.dim_node = dim_node
        self.dim_time = dim_time
        self.dim_embed = dim_embed
        self.updater = torch.nn.GRUCell(
            self.dim_message + self.dim_time, dim_memory)

        self.use_time_enc = dim_time > 0
        if self.use_time_enc:
            self.time_enc = TimeEncode(dim_time)
        
        if dim_node > 0:
            if dim_node != dim_memory:
                self.node_feat_proj = torch.nn.Linear(dim_node, dim_memory)
            else:
                self.node_feat_proj = NoUpdater()

    def forward(self, mem: torch.tensor, mail: torch.tensor, mem_ts: torch.tensor, mail_ts: torch.tensor):
        if self.use_time_enc:
            # print("TS Shape: ", mail_ts, mem_ts)
            time_feat = self.time_enc(mail_ts-mem_ts)  # error!!!
            # print("Shape: ", mail.shape, time_feat.shape)
            mail = torch.cat([mail, time_feat], dim=1)
        return self.updater(mail, mem)

    

class RNNMemeoryUpdater(torch.nn.Module):
    """
    GRU memory updater proposed by TGN
    """

    def __init__(self, dim_node: int, dim_edge: int, dim_time: int,
                 dim_embed: int, dim_memory: int):
        """
        Args:
            dim_node: dimension of node features/embeddings
            dim_edge: dimension of edge features
            dim_time: dimension of time features
            dim_embed: dimension of output embeddings
            dim_memory: dimension of memory
        """
        super(RNNMemeoryUpdater, self).__init__()
        self.dim_message = 2 * dim_memory + dim_edge
        self.dim_node = dim_node
        self.dim_time = dim_time
        self.dim_embed = dim_embed
        self.updater = torch.nn.RNNCell(
            self.dim_message + self.dim_time, dim_memory)

        self.use_time_enc = dim_time > 0
        if self.use_time_enc:
            self.time_enc = TimeEncode(dim_time)

        if dim_node > 0:
            if dim_node != dim_memory:
                self.node_feat_proj = torch.nn.Linear(dim_node, dim_memory)
            else:
                self.node_feat_proj = NoUpdater()

    def forward(self, mem: torch.tensor, mail: torch.tensor, mem_ts: torch.tensor, mail_ts: torch.tensor):
        if self.use_time_enc:
            # print("TS Shape: ", mail_ts, mem_ts)
            time_feat = self.time_enc(mail_ts-mem_ts)  # error!!!
            # print("Shape: ", mail.shape, time_feat.shape)
            mail = torch.cat([mail, time_feat], dim=1)
        return self.updater(mail, mem)

class TransformerMemeoryUpdater(torch.nn.Module):
    """
    GRU memory updater proposed by TGN
    """

    def __init__(self, dim_node: int, dim_edge: int, dim_time: int,
                 dim_embed: int, dim_memory: int, head_num: int, drop_out_v: float, att_dropout_v: float):
        """
        Args:
            dim_node: dimension of node features/embeddings
            dim_edge: dimension of edge features
            dim_time: dimension of time features
            dim_embed: dimension of output embeddings
            dim_memory: dimension of memory
        """
        super(TransformerMemeoryUpdater, self).__init__()
        self.dim_message = 2 * dim_memory + dim_edge
        self.dim_node = dim_node
        self.dim_time = dim_time
        self.dim_embed = dim_embed
        
        self.dim_in = self.dim_message + self.dim_time
        self.dim_out = dim_memory
        
        self.w_q = torch.nn.Linear(self.dim_out, self.dim_out)
        self.w_k = torch.nn.Linear(self.dim_in, self.dim_out)
        self.w_v = torch.nn.Linear(self.dim_in, self.dim_out)
        self.num_head = head_num
        self.dropout = torch.nn.Dropout(drop_out_v)
        self.att_dropout = torch.nn.Dropout(att_dropout_v)
        self.att_act = torch.nn.LeakyReLU(0.2)
        self.layer_norm = torch.nn.LayerNorm(self.dim_out)
        self.mlp = torch.nn.Linear(self.dim_out, self.dim_out)

        self.updater = torch.nn.RNNCell(
            self.dim_message + self.dim_time, dim_memory)

        self.use_time_enc = dim_time > 0
        if self.use_time_enc:
            self.time_enc = TimeEncode(dim_time)

        if dim_node > 0:
            if dim_node != dim_memory:
                self.node_feat_proj = torch.nn.Linear(dim_node, dim_memory)
            else:
                self.node_feat_proj = NoUpdater()

    def forward(self, mem: torch.tensor, mail: torch.tensor, mem_ts: torch.tensor, mail_ts: torch.tensor):
        if self.use_time_enc:
            # print("TS Shape: ", mail_ts, mem_ts)
            time_feat = self.time_enc(mail_ts-mem_ts)  # error!!!
            # print("Shape: ", mail.shape, time_feat.shape)
            mail = torch.cat([mail, time_feat], dim=1)

        Q = self.w_q(mem)    # [N, D_out]
        K = self.w_k(mail)   # [N, D_out]
        V = self.w_v(mail)   # [N, D_out]

        # 要求 D_out 能整除 num_head
        N = Q.shape[0]
        Q = Q.view(N, self.num_head, -1)   # [N, H, Dh]
        K = K.view(N, self.num_head, -1)   # [N, H, Dh]
        V = V.view(N, self.num_head, -1)   # [N, H, Dh]

        head_dim = Q.size(-1)

        att_logits = (Q * K).sum(dim=-1) / math.sqrt(head_dim)   # [N, H]
        att = torch.sigmoid(att_logits)                          # [N, H]
        att = self.att_dropout(att)

        # [N, H, Dh] -> [N, D_out]
        rst = (att.unsqueeze(-1) * V).reshape(N, -1)

        mem_p_rst = rst + mem
        ln = self.layer_norm(mem_p_rst)
        mlp_rst = self.mlp(ln)
        dr_rst = self.dropout(mlp_rst)
        r_rst = F.relu(dr_rst)

        return r_rst
