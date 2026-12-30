"""Execution-only qualification; scientific geometry/mesh/CFD identity stays fixed."""
import hashlib
import json
from pathlib import Path


def resolve_execution_policy(campaign, requested_cores, operating_point):
    campaign=Path(campaign)
    path=campaign/'performance_policy.json'
    result=dict(validated=False,cpu_cores=requested_cores,gpgpus=0,selected_mode='cpu',policy_sha256=None)
    if not path.exists():return result
    raw=path.read_bytes();policy=json.loads(raw.decode('utf-8'))
    if policy.get('validated') is not True:raise ValueError('Execution policy is not qualified')
    cores=policy.get('cpu_cores');gpus=policy.get('gpgpus',0)
    if cores not in (1,2,4) or isinstance(cores,bool) or gpus not in (0,1) or isinstance(gpus,bool):
        raise ValueError('Invalid execution policy core/GPU count')
    mode='gpu_amg' if gpus else 'cpu'
    if policy.get('selected_mode')!=mode:raise ValueError('Execution mode disagrees with GPU count')
    evidence=Path(policy['benchmark_evidence_path'])
    evidence_raw=evidence.read_bytes()
    if hashlib.sha256(evidence_raw).hexdigest()!=policy.get('benchmark_evidence_sha256'):
        raise ValueError('Performance qualification evidence SHA differs')
    benchmark=json.loads(evidence_raw.decode('utf-8'))
    candidate=next((r for r in benchmark.get('profiles',[]) if r.get('cores')==cores
                    and r.get('gpgpus',0)==gpus and r.get('state')=='completed'),None)
    if candidate is None or (gpus and candidate.get('gpu_activity_verified') is not True):
        raise ValueError('Execution configuration has no completed qualification profile')
    manifest=json.loads((campaign/'manifest.json').read_text(encoding='utf-8'))
    recipe=manifest.get('mesh_selection',{})
    if (policy.get('mesh_protocol_sha256')!=recipe.get('protocol_sha256') or
        policy.get('mesh_selection_policy_sha256')!=recipe.get('selection_policy_sha256') or
        policy.get('maximum_mesh_size_m')!=recipe.get('maximum_size_m')):
        raise ValueError('Execution qualification mesh protocol differs')
    if policy.get('operating_point')!=operating_point:
        raise ValueError('Execution qualification operating point differs')
    effective=min(requested_cores,cores)
    gpu_count=gpus if effective==cores else 0
    return dict(validated=True,cpu_cores=effective,gpgpus=gpu_count,
                selected_mode='gpu_amg' if gpu_count else 'cpu',policy_sha256=hashlib.sha256(raw).hexdigest(),
                benchmark_evidence_path=str(evidence),qualified_cpu_cores=cores)
