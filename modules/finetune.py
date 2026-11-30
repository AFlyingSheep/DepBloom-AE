import torch
import torch.nn.functional as F
import dgl

# from memorys import *
from layers import *
import time
import torch.nn as nn
import torch.distributed as dist

def trigger_debugger(rank, error_rank):
    try:
        if rank == error_rank:
            hahafeawgwaegwae
        else:
            dist.barrier()
    except:
        import pdb

        pdb.set_trace()
        print("Exiting debugger...")
        dist.barrier()


class FineTuneMemory(torch.nn.Module):
    def __init__(
        self,
        batch_size,
        dim_in,
        dim_rnn_in,
        dim_out,
        dim_time=0,
        # edge_feature,
        mini_batch_split=4,
        delta_checker=None,
        device=None,
        config_args=None,
    ):
        super(FineTuneMemory, self).__init__()
        self.batch_size = batch_size
        self.mini_batch_split = mini_batch_split
        # self.edge_feature = edge_feature
        # self.src_last_edge_idx = torch.full((len(edge_feature),), -1, dtype=torch.long)
        # self.dst_last_edge_idx = torch.full((len(edge_feature),), -1, dtype=torch.long)
        # TODO: assert batch_num * batch_size == len(edge_feature)
        self.src_last_edge_idx = []
        self.dst_last_edge_idx = []
        self.ndst_last_edge_idx = []
        self.eval_src_last_edge_idx = []
        self.eval_dst_last_edge_idx = []
        self.eval_ndst_last_edge_idx = []
        self.src_delta_time = []
        self.dst_delta_time = []
        self.ndst_delta_time = []
        self.eval_src_delta_time = []
        self.eval_dst_delta_time = []
        self.eval_ndst_delta_time = []
        # self.mini_batch_size = batch_size // mini_batch_split
        # dim_in: memory_dim + edge_dim
        # dim_rnn_in: memory_dim * 2 + edge_dim
        # dim_out: memory_dim
        self.dim_time = dim_time
        self.use_time_enc = dim_time > 0
        if self.use_time_enc:
            self.time_enc = TimeEncode(dim_time)

        self.finetune_layer = torch.nn.Linear(dim_in + dim_time, dim_out)
        self.rnn_finetune_layer = torch.nn.GRUCell(dim_rnn_in + dim_time, dim_out)
        # self.rnn_finetune_layer = torch.nn.RNNCell(dim_rnn_in + dim_time, dim_out)
        self.delta_checker = delta_checker
        self.gama = torch.tensor(0.4, requires_grad=True)
        # self.raw_gama = nn.Parameter(torch.rand(1))
        self.device = device
        self.last_updated_memory = None
        self.last_updated_mask = None
        self.last_full_memory = None
        self.last_finetune = False
        self.args = config_args

    # length: batch_size
    def generate_strategy(self, data_loader, is_eval=False, rank=-1):
        # 生成当前 batch 里面的 mini-batch 需要依赖的微调事件
        counter = 0
        mini_batch_split = self.args.mini_batch_split

        for all_nodes, ts, _ in data_loader:
            # if len(all_nodes) != length * 3:
            #     trigger_debugger(rank, rank)
            length = all_nodes.shape[0] // 3
            mini_length = length // mini_batch_split

            src_nodes_id = all_nodes[:length]
            dst_nodes_id = all_nodes[length : 2 * length]
            ndst_nodes_id = all_nodes[2 * length :]
            event_ts = torch.as_tensor(ts, dtype=torch.float32).reshape(-1).cpu()[:length]

            # 寻找 src_nodes_id 中，每个节点在当前 batch 中的最后一次出现位置
            src_last_pos = torch.zeros_like(torch.from_numpy(src_nodes_id))
            dst_last_pos = torch.zeros_like(torch.from_numpy(dst_nodes_id))
            ndst_last_pos = torch.zeros_like(torch.from_numpy(ndst_nodes_id))

            for i, nid in enumerate(src_nodes_id):
                batch_end = (i // mini_length) * mini_length
                if nid in src_nodes_id[:batch_end]:
                    src_last_pos[i] = torch.where(
                        torch.from_numpy(src_nodes_id[:batch_end]) == nid
                    )[0][-1]
                else:
                    src_last_pos[i] = -1

            for i, nid in enumerate(dst_nodes_id):
                batch_end = (i // mini_length) * mini_length
                if nid in dst_nodes_id[:batch_end]:
                    dst_last_pos[i] = torch.where(
                        torch.from_numpy(dst_nodes_id[:batch_end]) == nid
                    )[0][-1]
                else:
                    dst_last_pos[i] = -1
            for i, nid in enumerate(ndst_nodes_id):
                batch_end = (i // mini_length) * mini_length
                if nid in dst_nodes_id[:batch_end]:
                    ndst_last_pos[i] = torch.where(
                        torch.from_numpy(dst_nodes_id[:batch_end]) == nid
                    )[0][-1]
                else:
                    ndst_last_pos[i] = -1

            src_safe_pos = torch.where(
                src_last_pos != -1, src_last_pos, torch.zeros_like(src_last_pos)
            )
            dst_safe_pos = torch.where(
                dst_last_pos != -1, dst_last_pos, torch.zeros_like(dst_last_pos)
            )
            ndst_safe_pos = torch.where(
                ndst_last_pos != -1, ndst_last_pos, torch.zeros_like(ndst_last_pos)
            )

            src_delta_time = torch.where(
                src_last_pos != -1,
                event_ts - event_ts[src_safe_pos],
                torch.zeros_like(event_ts),
            )
            dst_delta_time = torch.where(
                dst_last_pos != -1,
                event_ts - event_ts[dst_safe_pos],
                torch.zeros_like(event_ts),
            )
            ndst_delta_time = torch.where(
                ndst_last_pos != -1,
                event_ts - event_ts[ndst_safe_pos],
                torch.zeros_like(event_ts),
            )

            if is_eval:
                self.eval_src_last_edge_idx.append(src_last_pos.to(self.device))
                self.eval_dst_last_edge_idx.append(dst_last_pos.to(self.device))
                self.eval_ndst_last_edge_idx.append(ndst_last_pos.to(self.device))
                self.eval_src_delta_time.append(src_delta_time.to(self.device))
                self.eval_dst_delta_time.append(dst_delta_time.to(self.device))
                self.eval_ndst_delta_time.append(ndst_delta_time.to(self.device))
            else:
                self.src_last_edge_idx.append(src_last_pos.to(self.device))
                self.dst_last_edge_idx.append(dst_last_pos.to(self.device))
                self.ndst_last_edge_idx.append(ndst_last_pos.to(self.device))
                self.src_delta_time.append(src_delta_time.to(self.device))
                self.dst_delta_time.append(dst_delta_time.to(self.device))
                self.ndst_delta_time.append(ndst_delta_time.to(self.device))

            counter += 1

        # trigger_debugger(rank, 0)
        # trigger_debugger(rank, 1)
        # trigger_debugger(rank, 2)
        # trigger_debugger(rank, 3)

    def finetune(self, b, iter, edges=None, val=False):
        if val:
            src_last_edge_idx = self.eval_src_last_edge_idx[iter]
            dst_last_edge_idx = self.eval_dst_last_edge_idx[iter]
            ndst_last_edge_idx = self.eval_ndst_last_edge_idx[iter]
            src_delta_time = self.eval_src_delta_time[iter]
            dst_delta_time = self.eval_dst_delta_time[iter]
            ndst_delta_time = self.eval_ndst_delta_time[iter]
        else:
            src_last_edge_idx = self.src_last_edge_idx[iter]
            dst_last_edge_idx = self.dst_last_edge_idx[iter]
            ndst_last_edge_idx = self.ndst_last_edge_idx[iter]
            src_delta_time = self.src_delta_time[iter]
            dst_delta_time = self.dst_delta_time[iter]
            ndst_delta_time = self.ndst_delta_time[iter]

        length = src_last_edge_idx.shape[0]

        src_mask = src_last_edge_idx != -1
        dst_mask = dst_last_edge_idx != -1
        ndst_mask = ndst_last_edge_idx != -1

        # 将 src_last_edge_idx 和 dst_last_edge_idx 中的 -1 替换为 0，避免索引错误
        src_last_edge_idx = torch.where(
            src_mask, src_last_edge_idx, torch.zeros_like(src_last_edge_idx)
        )
        dst_last_edge_idx = torch.where(
            dst_mask, dst_last_edge_idx, torch.zeros_like(dst_last_edge_idx)
        )
        ndst_last_edge_idx = torch.where(
            ndst_mask, ndst_last_edge_idx, torch.zeros_like(ndst_last_edge_idx)
        )

        if edges is None:
            edges = b.edata["f"]

        device = b.srcdata["h"].device

        edges = edges.to(device)
        selected_src_edge = edges[src_last_edge_idx]
        selected_dst_edge = edges[dst_last_edge_idx]
        selected_ndst_edge = edges[ndst_last_edge_idx]

        with torch.no_grad():
            src_mail = torch.cat(
                [b.srcdata["h"][:length], b.srcdata["h"][length : 2 * length], selected_src_edge],
                dim=1,
            )
            dst_mail = torch.cat(
                [b.srcdata["h"][length : 2 * length], b.srcdata["h"][:length], selected_dst_edge],
                dim=1,
            )
            ndst_mail = torch.cat(
                [b.srcdata["h"][2 * length : 3 * length], b.srcdata["h"][:length], selected_ndst_edge],
                dim=1,
            )
    
            # zipped_src_mem = torch.cat(
            #     [b.srcdata["h"][:length], selected_src_edge],
            #     dim=1,
            # )

            # zipped_dst_mem = torch.cat(
            #     [b.srcdata["h"][length : 2 * length], selected_dst_edge],
            #     dim=1,
            # )

            # zipped_ndst_mem = torch.cat(
            #     [b.srcdata["h"][2 * length : 3 * length], selected_ndst_edge],
            #     dim=1,
            # )

        if self.use_time_enc:
            src_time_feat = self.time_enc(src_delta_time.to(device))
            dst_time_feat = self.time_enc(dst_delta_time.to(device))
            ndst_time_feat = self.time_enc(ndst_delta_time.to(device))
            src_mail = torch.cat([src_mail, src_time_feat], dim=1)
            dst_mail = torch.cat([dst_mail, dst_time_feat], dim=1)
            ndst_mail = torch.cat([ndst_mail, ndst_time_feat], dim=1)

        # if self.device.index == 0:
        #     hahahah
        # else:
        #     while True:
        #         pass

        # Residual finetune: small alpha * delta to keep direction similar
        # b.srcdata["h"][:length][src_mask] += self.gama * self.finetune_layer(
        #     zipped_src_mem[src_mask]
        # )
        # b.srcdata["h"][length : 2 * length][
        #     dst_mask
        # ] += self.gama * self.finetune_layer(zipped_dst_mem[dst_mask])
        # b.srcdata["h"][2 * length : 3 * length][
        #     ndst_mask
        # ] += self.gama * self.finetune_layer(zipped_ndst_mem[ndst_mask])
        b.srcdata["h"][:length][src_mask] = self.rnn_finetune_layer(
            src_mail[src_mask], b.srcdata["h"][:length][src_mask]
        )
        b.srcdata["h"][length : 2 * length][dst_mask] = \
            self.rnn_finetune_layer(dst_mail[dst_mask], b.srcdata["h"][length : 2 * length][dst_mask])
        b.srcdata["h"][2 * length : 3 * length][ndst_mask] = \
            self.rnn_finetune_layer(ndst_mail[ndst_mask], b.srcdata["h"][2 * length : 3 * length][ndst_mask])

    def finetune_not_writeback(self, b, iter, edges=None, val=False, mem=None):
        if val:
            src_last_edge_idx = self.eval_src_last_edge_idx[iter]
            dst_last_edge_idx = self.eval_dst_last_edge_idx[iter]
            ndst_last_edge_idx = self.eval_ndst_last_edge_idx[iter]
            src_delta_time = self.eval_src_delta_time[iter]
            dst_delta_time = self.eval_dst_delta_time[iter]
        else:
            src_last_edge_idx = self.src_last_edge_idx[iter]
            dst_last_edge_idx = self.dst_last_edge_idx[iter]
            ndst_last_edge_idx = self.ndst_last_edge_idx[iter]
            src_delta_time = self.src_delta_time[iter]
            dst_delta_time = self.dst_delta_time[iter]

        length = src_last_edge_idx.shape[0]

        src_mask = src_last_edge_idx != -1
        dst_mask = dst_last_edge_idx != -1

        # 将 src_last_edge_idx 和 dst_last_edge_idx 中的 -1 替换为 0，避免索引错误
        src_last_edge_idx = torch.where(
            src_mask, src_last_edge_idx, torch.zeros_like(src_last_edge_idx)
        )
        dst_last_edge_idx = torch.where(
            dst_mask, dst_last_edge_idx, torch.zeros_like(dst_last_edge_idx)
        )

        if edges is None:
            edges = b.edata["f"]

        device = self.args.device

        edges = edges.to(device)
        selected_src_edge = edges[src_last_edge_idx]
        selected_dst_edge = edges[dst_last_edge_idx]

        # 加入 mail, 供微调使用，其中 mail 的格式为：src_mail: [mem_src, mem_dst, edge_feats], dst_mail: [mem_dst, mem_src, edge_feats]
        src_mail = torch.cat(
            [mem[:length], mem[length : 2 * length], selected_src_edge],
            dim=1,
        )
        dst_mail = torch.cat(
            [mem[length : 2 * length], mem[:length], selected_dst_edge],
            dim=1,
        )
        if self.use_time_enc:
            src_time_feat = self.time_enc(src_delta_time.to(device))
            dst_time_feat = self.time_enc(dst_delta_time.to(device))
            src_mail = torch.cat([src_mail, src_time_feat], dim=1)
            dst_mail = torch.cat([dst_mail, dst_time_feat], dim=1)
        select_src_mail = src_mail[src_mask]
        select_dst_mail = dst_mail[dst_mask]

        # if self.device.index == 0:
        #     hahahah
        # else:
        #     while True:
        #         pass
        

        # rst = torch.cat([zipped_src_mem[src_mask], zipped_dst_mem[dst_mask]], dim=0)
        # delta = self.finetune_layer(rst)
        # # Residual finetune: mem + alpha * delta
        # base = mem[: 2 * length][torch.cat([src_mask, dst_mask], dim=0)]
        # rst = base + self.gama * delta
        rst = self.rnn_finetune_layer(
            torch.cat([select_src_mail, select_dst_mail], dim=0),
            torch.cat([mem[: length][src_mask], mem[length : 2 * length][dst_mask]], dim=0),
        )

        # rst = self.gama * self.finetune_layer(
        #     torch.cat([zipped_src_mem[src_mask], zipped_dst_mem[dst_mask]], dim=0)
        # )

        # diag_every = getattr(self.args, "finetune_diag_every", 0)
        # if diag_every and (iter % diag_every == 0):
        #     with torch.no_grad():
        #         eps = 1e-8
        #         cos = F.cosine_similarity(base, rst, dim=1)
        #         ratio = delta.norm(dim=1) / (base.norm(dim=1) + eps)
        #         print(
        #             f"[finetune diag] iter={iter} n={base.shape[0]} "
        #             f"cos(mean={cos.mean().item():.4f}, std={cos.std().item():.4f}, "
        #             f"min={cos.min().item():.4f}, max={cos.max().item():.4f}) "
        #             f"ratio(mean={ratio.mean().item():.4f}, std={ratio.std().item():.4f})"
        #         )
        mask = torch.cat([src_mask, dst_mask], dim=0)

        # self.last_updated_memory = rst
        # self.last_updated_mask = mask
        return rst, mask

    def finetune_neg(self, b, iter, edges=None, val=False):
        if val:
            ndst_last_edge_idx = self.eval_ndst_last_edge_idx[iter]
            ndst_delta_time = self.eval_ndst_delta_time[iter]
        else:
            ndst_last_edge_idx = self.ndst_last_edge_idx[iter]
            ndst_delta_time = self.ndst_delta_time[iter]

        length = ndst_last_edge_idx.shape[0]
        ndst_mask = ndst_last_edge_idx != -1
        ndst_last_edge_idx = torch.where(
            ndst_mask, ndst_last_edge_idx, torch.zeros_like(ndst_last_edge_idx)
        )

        if edges is None:
            edges = b.edata["f"]

        device = b.srcdata["h"].device

        edges = edges.to(device)
        selected_ndst_edge = edges[ndst_last_edge_idx]

        with torch.no_grad():
            ndst_mail = torch.cat(
                [b.srcdata["h"][2 * length : 3 * length], b.srcdata["h"][:length], selected_ndst_edge],
                dim=1,
            )
            # zipped_ndst_mem = torch.cat(
            #     [b.srcdata["h"][2 * length : 3 * length], selected_ndst_edge],
            #     dim=1,
            # )

        if self.use_time_enc:
            ndst_time_feat = self.time_enc(ndst_delta_time.to(device))
            ndst_mail = torch.cat([ndst_mail, ndst_time_feat], dim=1)

        # b.srcdata["h"][2 * length : 3 * length][
        #     ndst_mask
        # ] += self.gama * self.finetune_layer(zipped_ndst_mem[ndst_mask])
        b.srcdata["h"][2 * length : 3 * length][ndst_mask] = \
            self.rnn_finetune_layer(ndst_mail[ndst_mask], b.srcdata["h"][2 * length : 3 * length][ndst_mask])

    def forward(self, b, iter, edges, writeback=True, val=False, mem=None):
        # 获取到，每一个 batch 里面的 mini-batch 需要依赖的微调事件
        # print("Generating finetune strategy...")
        if writeback:
            self.finetune(b, iter, edges, val=val)
        else:
            return self.finetune_not_writeback(b, iter, edges, val=val, mem=mem)
