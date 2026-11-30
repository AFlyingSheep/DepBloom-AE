"""Measurements enabled only for the figure-specific diagnostic runs."""
import numpy as np
import torch


def report_partition(sampler, sources):
    """Count retained events whose source occurs in multiple chains of its window."""
    order = np.asarray(sampler._cached_events)
    offset = cross = total = 0
    for size in sampler.window_event_counts:
        by_chain = sources[order[offset:offset + size]].reshape(sampler.sub_chain_num, -1)
        identities = np.concatenate([np.unique(chain) for chain in by_chain])
        nodes, chains = np.unique(identities, return_counts=True)
        cross += int(np.isin(by_chain, nodes[chains > 1]).sum())
        total += size
        offset += size
    print(f"AE_PARTITION cross={cross} total={total} windows={len(sampler.window_event_counts)}", flush=True)


def profile_urgency(updater, node_ids, send_ids, mem, mail, mem_ts, mail_ts):
    """Measure the two row subsets separately in the Figure 7 diagnostic."""
    hot = torch.zeros_like(node_ids, dtype=torch.bool)
    if send_ids is not None:
        hot = torch.isin(node_ids, send_ids.to(node_ids.device))
    result = torch.empty_like(mem)
    for name, mask in (("hot", hot), ("cold", ~hot)):
        idx = mask.nonzero(as_tuple=True)[0].to(mem.device)
        if idx.numel():
            with torch.cuda.nvtx.range(f"AE urgency {name} nodes={idx.numel()}"):
                result[idx] = updater(mem[idx], mail[idx], mem_ts[idx], mail_ts[idx])
    return result
