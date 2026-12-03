"""Post11 adapter for the original study; one guarded case per process."""
import hashlib
import importlib.metadata as md
import json
import os
from pathlib import Path
import sys
import time
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'flex_study'))
import worker
from audit_ub_retest import callsite_evidence


if __name__ == '__main__':
    args = worker.arguments()
    assert args.backend == 'inductor'
    assert not args.output.exists(), args.output
    result = dict(status='running', case=vars(args), started_unix=time.time(),
                  adapter_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  worker_sha256=hashlib.sha256(Path(worker.__file__).read_bytes()).hexdigest())
    try:
        assert os.environ.get('NPU_PREFLIGHT_DEVICE') is not None
        assert os.environ['ASCEND_RT_VISIBLE_DEVICES'] == os.environ['NPU_PREFLIGHT_DEVICE']
        assert md.version('torch-npu') == '2.7.1.post11'
        assert md.version('torch').split('+')[0] == '2.7.1'
        assert Path('/usr/local/Ascend/cann').resolve() == Path('/usr/local/Ascend/cann-9.1.0')
        import torch_npu._inductor
        from torch_npu._inductor import config
        config.flex_attention.flexattention_mask_out = True
        result.update(mask_out=True, cann_path=str(Path('/usr/local/Ascend/cann').resolve()),
                      reference_note='Independent FP32 analytic gradients: CPU at L<=1024, chunked NPU at larger lengths, HF32 disabled.',
                      scope_note='Original study protocol: metadata staging excluded; fresh block-mask builder and all forward/backward auxiliaries included. Reuse times normalized per attention call. No Mojo workload.')
        worker.main(args, result)
        evidence = callsite_evidence(Path(os.environ['TORCHINDUCTOR_CACHE_DIR']))
        assert {x['phase'] for x in evidence} == {'forward', 'dq', 'dkdv'}, evidence
        assert all(x['reads_precomputed_mask'] for x in evidence)
        for row in evidence:
            assert all(args.kernel_options[k] == v for k, v in row['constants'].items()), row
        result['generated_calls'] = evidence
    except Exception as exc:
        result.update(status='failed', error_type=type(exc).__name__, error=str(exc), traceback=traceback.format_exc())
        traceback.print_exc()
    result['finished_unix'] = time.time()
    worker.save(args.output, result)
    print(json.dumps(dict(status=result['status'], output=str(args.output))), flush=True)
    sys.exit(0 if result['status'] == 'passed' else 1)
