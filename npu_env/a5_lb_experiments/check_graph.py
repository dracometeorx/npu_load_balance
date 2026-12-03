"""Capture the device planner once and change on-device sparse counts for replay."""
import os
from matrix import OUT, Case, base, fresh, torch, write
from device_plan import get_plan


def snapshot(plan):
    q = plan.q_task_ids.cpu()
    offsets = plan.dkdv_task_offsets.cpu()
    items = plan.dkdv_work_items[:int(offsets[-1])].cpu()
    return (q, offsets, items, plan.hot_columns.cpu())


def main():
    result = []
    for length in (1024,4096):
        cases = [Case(length,mask,length//4) for mask in ("window_sink","window")]
        masks = [c.build() for c in cases]
        n = length//128
        q,k,_ = cases[0].inputs
        args = (1,q.shape[1],k.shape[1],n,n,1,1,q.device,True)
        attrs = [base._prepare_block_mask_attrs(m,q,n,128,128) for m in masks]
        keys = ("q_num_blks","full_q_num_blks","kv_num_blks","full_kv_num_blks")
        fixed = {key:attrs[0][key].clone() for key in keys}
        expected = [snapshot(get_plan(fresh(m),a,*args)) for m,a in zip(masks,attrs)]
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            actual = get_plan(fresh(masks[0]),fixed,*args)
        ptrs = [x.data_ptr() for x in (actual.q_task_ids, actual.dkdv_work_items,
                                      actual.dkdv_task_offsets,actual.hot_columns)]
        for i in (0,1,0):
            for key in keys:
                fixed[key].copy_(attrs[i][key])
            graph.replay()
            observed = snapshot(actual)
            assert all(torch.equal(a,b) for a,b in zip(observed,expected[i]))
            result.append(dict(length=length,mask=cases[i].mask,output_storage=ptrs,
                               active_items=len(observed[2]),hot=observed[-1].tolist()))
        assert not torch.equal(expected[0][2],expected[1][2])
    write(OUT/"graph.json",dict(physical_card=int(os.environ["NPU_PREFLIGHT_DEVICE"]),replays=result))
    print("graph replay verified",len(result),flush=True)


if __name__=="__main__":
    main()
