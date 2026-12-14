import gc

import comfy_aimdo.control as aimdo
import torch


M = 1024 * 1024
ATTENTION = (2 << 8) | 1
MLP = (2 << 8) | 2
ADALN = (2 << 8) | 3

assert aimdo.init("cuda")
assert torch.cuda.get_allocator_backend() == "cudaMallocAsync"
assert aimdo.init_device(torch.cuda.current_device())
torch.empty(1, device="cuda")

graph = aimdo.record(torch.cuda.current_stream())
for replay in (False, True):
    if replay:
        graph.push()
    assert graph.profile_begin()
    with graph.profile_scope(ATTENTION):
        small = torch.empty(M, dtype=torch.uint8, device="cuda")
    with graph.profile_scope(ADALN):
        del small
    with graph.profile_scope(ATTENTION):
        attention = torch.empty(5 * M, dtype=torch.uint8, device="cuda")
    with graph.profile_scope(MLP):
        mlp = torch.empty(9 * M, dtype=torch.uint8, device="cuda")
    with graph.profile_scope(ADALN):
        del attention
        del mlp
    graph.pop()

    stats = graph.profile_end()
    assert stats.forward_index == 1 + replay
    assert stats.peak.aligned_bytes == 24 * M
    assert stats.peak.requested_bytes == 14 * M
    assert stats.peak_scope == MLP
    assert stats.groups[1].aligned_bytes == 8 * M
    assert stats.groups[2].aligned_bytes == 16 * M
    assert stats.groups[3].aligned_bytes == 0
    assert stats.allocations == stats.frees == 3
    assert stats.replay_allocations == (3 if replay else 0)
    assert stats.live_at_end.allocations == stats.missed_events == stats.escaped_allocations == 0

torch.cuda.synchronize()
del graph
gc.collect()
aimdo.deinit()
print("CUDA malloc graph allocation attribution passed")
