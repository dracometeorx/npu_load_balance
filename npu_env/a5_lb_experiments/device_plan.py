"""One AIV program builds a fixed-capacity Q permutation and dK/dV CSR table."""
from dataclasses import dataclass
from types import FunctionType

import torch
import triton
import triton.language as tl

import onchip
from mojo_opset.backends.ttx.kernels.npu.a5 import flex_attention as base


@triton.jit
def build_plan(QPartial, QFull, KVPartial, KVFull, QOrder, Items, Offsets, Hot,
               NB: tl.constexpr, HQ: tl.constexpr, HK: tl.constexpr, CORES: tl.constexpr,
               HOT_CAP: tl.constexpr, QPAD: tl.constexpr, PAD: tl.constexpr, TEMPLATE: tl.constexpr):
    col = tl.arange(0, NB)
    w = tl.load(QPartial + col) + tl.load(QFull + col)
    # Rank only the shared column template, then expand across heads.
    rank = tl.sum(((w[None, :] > w[:, None]) |
                  ((w[None, :] == w[:, None]) & (col[None, :] < col[:, None]))).to(tl.int32), 1)
    ordered_col = tl.sum(tl.where(rank[None, :] == col[:, None], col[None, :], 0), 1)
    hot = (rank < HOT_CAP) & (w >= 4) & (4 * NB * w > 5 * tl.sum(w, 0))
    hot_count = tl.sum(hot.to(tl.int32), 0)
    tl.store(Hot + rank, tl.where(hot, col, -1), mask=rank < HOT_CAP)

    per_head: tl.constexpr = NB + 3 * HOT_CAP
    t = tl.arange(0, TEMPLATE)
    extra_rank = tl.maximum(0, (t-NB)//3) % NB
    extra_col = tl.gather(ordered_col.to(tl.float32), extra_rank, 0).to(tl.int32)
    tc = tl.where(t < NB, t, extra_col)
    tr = tl.gather(rank.to(tl.float32), tc, 0).to(tl.int32)
    tw = tl.gather(w.to(tl.float32), tc, 0).to(tl.int32)
    sub = tl.where(t < NB, 0, (t-NB)%3+1)
    is_hot = tr < hot_count
    active = (t < per_head) & ((sub == 0) | is_hot)
    size = tl.where(is_hot, (sub+1)*tw//4 - sub*tw//4, tw)
    key = tl.where(active, (size+1)*TEMPLATE + TEMPLATE-1-t, -1)
    task_rank = tl.sum((key[None,:] > key[:,None]).to(tl.int32), 1)

    i = tl.arange(0, PAD)
    h = i // per_head
    tix = i % per_head
    lane = tl.gather(task_rank.to(tl.float32), tix, 0).to(tl.int32)*HK+h
    kv = tl.gather(tc.to(tl.float32), tix, 0).to(tl.int32)
    r = tl.gather(rank.to(tl.float32),kv,0).to(tl.int32)
    size = tl.gather(w.to(tl.float32),kv,0).to(tl.int32)
    sub = tl.where(tix < NB, 0, (tix-NB)%3+1)
    is_hot = r < hot_count
    valid = (h < HK) & ((sub == 0) | is_hot)
    beg = tl.where(is_hot, sub*size//4, 0)
    end = tl.where(is_hot, (sub+1)*size//4, size)
    slot = tl.where(is_hot, (h*HOT_CAP+r)*4+sub, -1)
    count = HK*(NB+3*hot_count)
    wave = lane // CORES
    j = lane % CORES
    wave_width = tl.minimum(CORES, count - wave*CORES)
    core = tl.where(wave % 2 == 0, j, wave_width-1-j)
    offset = core * (count//CORES) + tl.minimum(core, count%CORES)
    dest = (offset+wave)*5
    tl.store(Items+dest, h, mask=valid)
    tl.store(Items+dest+1, kv, mask=valid)
    tl.store(Items+dest+2, beg, mask=valid)
    tl.store(Items+dest+3, end, mask=valid)
    tl.store(Items+dest+4, slot, mask=valid)
    c = tl.arange(0, 32)
    tl.store(Offsets+c, c*(count//CORES)+tl.minimum(c,count%CORES), mask=c<=CORES)

    q = tl.arange(0, QPAD)
    weight = tl.load(KVPartial+col) + tl.load(KVFull+col)
    qr = tl.sum(((weight[None,:]>weight[:,None]) |
                ((weight[None,:]==weight[:,None]) & (col[None,:]<col[:,None]))).to(tl.int32),1)
    position = tl.gather(qr.to(tl.float32), q%NB, 0).to(tl.int32)*HQ+q//NB
    wave = position//CORES
    j = position%CORES
    width = tl.minimum(CORES, HQ*NB-wave*CORES)
    qslot = wave*CORES + tl.where(wave%2 == 0, j, width-1-j)
    tl.store(QOrder+qslot, q, mask=q < HQ*NB)


@triton.jit
def reduce_hot(PK, PV, DK, DV, Hot, NB: tl.constexpr, CAP: tl.constexpr, WIDTH: tl.constexpr):
    group = tl.program_id(0)
    blk = tl.load(Hot + group % CAP)
    if blk >= 0:
        ix = tl.program_id(1) * WIDTH + tl.arange(0, WIDTH)
        base_addr = group * 4 * 16384 + ix
        dk = tl.full((WIDTH,), 0, tl.float32)
        dv = tl.full((WIDTH,), 0, tl.float32)
        for s in tl.static_range(4):
            dk += tl.load(PK + base_addr + s*16384)
            dv += tl.load(PV + base_addr + s*16384)
        dest = (group // CAP * NB + blk)*16384 + ix
        tl.store(DK+dest, dk.to(DK.dtype.element_ty))
        tl.store(DV+dest, dv.to(DV.dtype.element_ty))


@dataclass
class DevicePlan:
    q_task_ids: torch.Tensor
    dkdv_work_items: torch.Tensor
    dkdv_task_offsets: torch.Tensor
    hot_columns: torch.Tensor
    use_q_task_list: bool = True
    use_dkdv_task_list: bool = True


def get_plan(mask, bm, z, hq, hk, nq, nk, qm, km, device, build_dkdv):
    cores = base._get_num_aicore()
    if not (z == qm == km == 1 and nq == nk and nk in (8, 32) and cores == 28):
        raise ValueError("Expected 28 cores and a supported square 128-tile geometry")
    key = base._make_load_balance_plan_cache_key(mask,z,hq,hk,nq,nk,qm,km,cores,device,build_dkdv)
    if getattr(mask, "_a5_device_key", None) == key:
        return mask._a5_device_plan
    cap = max(1, nk//16)
    def ints(shape):
        return torch.empty(shape, dtype=torch.int32, device=device)
    plan = DevicePlan(ints(hq*nq), ints((hk*(nk+3*cap),5)), ints(cores+1), ints(cap))
    build_plan[(1,)](bm["q_num_blks"], bm["full_q_num_blks"], bm["kv_num_blks"],
                     bm["full_kv_num_blks"], plan.q_task_ids, plan.dkdv_work_items,
                     plan.dkdv_task_offsets, plan.hot_columns, nk, hq, hk, cores, cap,
                     triton.next_power_of_2(hq*nq), triton.next_power_of_2(hk*(nk+3*cap)),
                     triton.next_power_of_2(nk+3*cap))
    mask._a5_device_key, mask._a5_device_plan = key, plan
    return plan


def with_device_schedule(fn):
    # The captured namespace is private to this variant; both original Mojo
    # implementations can run in the same process for paired comparisons.
    ns = dict(fn.__globals__, _get_or_build_load_balance_plan=get_plan)
    return FunctionType(fn.__code__, ns, fn.__name__, fn.__defaults__, fn.__closure__)


flex_attention_fwd_impl = with_device_schedule(base.flex_attention_fwd_impl)
flex_attention_bwd_impl = with_device_schedule(onchip.flex_attention_bwd_impl)
