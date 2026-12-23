"""Single-arm MATH64 adapter. Model weights remain pinned in their original V3 layout."""
import os
from pathlib import Path
from time import perf_counter

import torch
from safetensors import safe_open
from vmini.cpu_experts import CPUExperts, pack_experts


def setup(model, handler):
    # The calling thread is pinned to the last CPU worker. Put only the
    # background reference hasher on a separate core on the same NUMA node.
    import capture, functools
    first = int(os.environ.get('V4_CPU_FIRST', '48'))
    helper = 80 if first == 48 else 63
    capture.ThreadPoolExecutor=functools.partial(capture.ThreadPoolExecutor,
        initializer=os.sched_setaffinity,initargs=(0,{helper}))
    print('SHA helper affinity',helper,flush=True)
    path = Path(os.environ['MODEL']) / 'model.safetensors'
    sibling = int(os.environ.get('V4_SMT_OFFSET', '96'))
    assert model is handler.model and model.ctrl is handler and handler.track
    assert len(model.layers) == 48 and handler.miss.shape[1] == 48
    started = perf_counter()
    with safe_open(path, framework='pt', device='cpu') as weights:
        handler.cpu_packed = [pack_experts(weights.get_tensor, layer) for layer in range(48)]
    handler.cpu_pack_seconds = perf_counter() - started
    handler.cpu_pack_bytes = sum(x.nbytes for x in handler.cpu_packed)
    handler.cpu_allow = torch.ones(128, device=model.device, dtype=torch.int32)
    handler.cpu_counters = torch.zeros(13, device=model.device, dtype=torch.int32)
    handler.cpu_stats = torch.empty(4, dtype=torch.float32, device='cpu')
    handler.cpu_team = CPUExperts(first, sibling)
    handler.cpu_team.__enter__()
    handler.cpu_active = True
    print('CPU READY', first, sibling, handler.cpu_pack_bytes, handler.cpu_pack_seconds, flush=True)


def begin(handler):
    # Called before each of the two warmups and again before the measured run.
    # Some drivers finish a team after each warmup, others retain it.
    # Re-open outside the timed region, before publishing any routed work.
    if not handler.cpu_active:
        handler.cpu_team.__enter__()
        handler.cpu_active = True
    handler.cpu_counters.zero_()


def finish(handler):
    # The frozen runner submits two warmups of at most two forwards.
    if handler.step <= 2:
        return
    if handler.cpu_active:
        handler.cpu_team.__exit__(None, None, None)
        handler.cpu_active = False


def extra(handler):
    routes, experts, attempted, split, bypass, fused, active, single, multi, repeated, repeated_rows, peak, dynamic = handler.cpu_counters.tolist()
    misses = int(handler.miss[:handler.step].sum().item())
    assert 0 <= experts <= routes and experts <= misses and 0 <= split <= attempted
    assert single+multi==bypass and active>=misses
    return dict(logical_activations=active, expert_hits=active-misses, bypass_single=single, bypass_multi=multi,
                cpu_routes=routes, cpu_experts=experts, refills=misses-experts-bypass, bypass=bypass, fused=fused, explicit=misses-experts-bypass-fused,
                cpu_eligible_calls=attempted, cpu_split_calls=split,
                cpu_pack_bytes=handler.cpu_pack_bytes, cpu_pack_seconds=handler.cpu_pack_seconds,
                cpu_first=handler.cpu_team.first_cpu, cpu_smt_offset=handler.cpu_team.sibling_offset,
                cpu_multi_experts=repeated,cpu_multi_routes=repeated_rows,cpu_peak_routes=peak,
                cpu_dynamic_calls=dynamic,cpu_route_limit=24, cpu_pinned_mailbox_bytes=1049632,
                cpu_aux_device_bytes=handler.cpu_allow.nbytes + handler.cpu_counters.nbytes)
