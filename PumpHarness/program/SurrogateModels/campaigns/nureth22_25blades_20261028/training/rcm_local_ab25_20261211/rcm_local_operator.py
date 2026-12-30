"""Compatibility binding for native NeuralOperators RCM classes.

Model definitions live in NeuralOperators.py. This adapter supplies the existing
experiment install/count API without replacing the legacy HFCFNOBlock symbol.
"""
from __future__ import annotations
from copy import deepcopy
from contextlib import contextmanager
from typing import Mapping
import torch
from torch import nn
import NeuralOperators as original

SCHEMA=original.RCM_OPERATOR_SCHEMA
_ORIGINAL_BLOCK=original.HFCFNOBlock
_ORIGINAL_CORE=original._RCM_LEGACY_HF_CFNO2d_small
_INSTALLED_SPEC=None

validated_spec=original.RCM_validated_spec
box_mean=original.RCM_box_mean
LocalChannelMixer=original.RCMLocalChannelMixer
DilatedFluctuationBranch=original.RCMDilatedFluctuationBranch
BoxDifferenceBranch=original.RCMBoxDifferenceBranch
MixedFluctuationBranch=original.RCMMixedFluctuationBranch
MiddleStripSpectralConv2d=original.RCMMiddleStripSpectralConv2d
RCMLocalCFNOBlock=original.RCMLocalCFNOBlock


def install_operator(spec: Mapping) -> dict:
    global _INSTALLED_SPEC
    cfg=validated_spec(spec)
    classes={'A':original.RCM_CFNO_A2d_small,
             'B':original.RCM_CFNO_B2d_small,
             'AB':original.RCM_CFNO_AB2d_small}
    selected=classes[cfg['variant']]
    def bound_native_core(*args,**kwargs):
        if 'rcm_spec' in kwargs and kwargs['rcm_spec']!=cfg:
            raise ValueError('Native RCM spec differs from the installed experiment')
        kwargs['rcm_spec']=deepcopy(cfg)
        return selected(*args,**kwargs)
    bound_native_core.__name__='BoundNativeRCM_CFNO2d_small'
    original.HF_CFNO2d_small=bound_native_core
    _INSTALLED_SPEC=deepcopy(cfg)
    return deepcopy(cfg)


def uninstall_operator():
    global _INSTALLED_SPEC
    original.HF_CFNO2d_small=_ORIGINAL_CORE
    _INSTALLED_SPEC=None


@contextmanager
def installed_operator(spec):
    previous=deepcopy(_INSTALLED_SPEC)
    install_operator(spec)
    try:
        yield
    finally:
        install_operator(previous) if previous is not None else uninstall_operator()


def parameter_count(model: nn.Module) -> dict:
    groups = {key: 0 for key in ('low_spectral', 'middle_spectral', 'local', 'fusion_and_other')}
    elements = 0
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        elements += p.numel()
        amount = p.numel() * (2 if p.is_complex() else 1)
        key = ('low_spectral' if '.low_cfno.' in '.'+name else
               'middle_spectral' if '.mid_spectral.' in '.'+name else
               'local' if '.local.' in '.'+name else 'fusion_and_other')
        groups[key] += amount
    return {'parameter_tensor_elements': elements,
            'real_parameter_equivalent': sum(groups.values()),
            'groups': groups}



def analytic_parameter_count(*, width=56, depth=8, modes=10, mid_modes=2,
        variant='A', local_hidden_channels=496, local_mixer_depth=3,
        input_features=15, output_features=5, fourier_bands=4,
        non_core_parameters=0) -> dict:
    """Exact count for the unchanged host HF_CFNO2d_small plus this block.

    The published reference counts the model/core only. The trainer's separate
    IBM controller can be supplied via `non_core_parameters` for an additional
    all-trainable total. Complex tensors count as two real parameters.
    """
    c, m, q = int(width), int(modes), int(mid_modes)
    hs = ([local_hidden_channels] * depth if isinstance(local_hidden_channels, int)
          else list(local_hidden_channels))
    if len(hs) != depth:
        raise ValueError('Hidden schedule must have one entry per block')
    def mixer(h, multiplier):
        return (local_mixer_depth - 1) * h * h + (multiplier + 1) * c * h
    locals_ = []
    for h in hs:
        a = 18*c + 2 + mixer(h, 2)
        b = 2 + mixer(h, 1)
        locals_.append(a if variant == 'A' else b if variant == 'B' else a+b+2)
    # CFNO: Fourier complex, Chebyshev real, alpha and two-path 1x1 fusion.
    low = depth * ((3*m*m + 2)*c*c + c + 1)
    mid = depth * (8*c*m*q+c*c) if q else 0
    hidden_out = max(64, 2*c)
    others = (depth*(3*c*c+c+1) + depth*(c*c+c) +
              (input_features+4*fourier_bands)*c+c + c*hidden_out+hidden_out +
              hidden_out*output_features+output_features+non_core_parameters)
    groups = {'low_spectral': low, 'middle_spectral': mid,
              'local': sum(locals_), 'fusion_and_other': others}
    return {'real_parameter_equivalent': sum(groups.values()), 'groups': groups,
            'non_core_parameters': non_core_parameters}



def match_architecture(target=16_212_288, *, width=56, depth=8, modes=10,
        mid_modes=2, variants=('A','B','AB'), local_mixer_depth=3,
        hidden_min=32, hidden_max=768, non_core_parameters=0) -> dict:
    """Use one bounded local width per block; greedy 1-channel refinements."""
    results = {}
    for variant in variants:
        def count(hs):
            return analytic_parameter_count(width=width,depth=depth,modes=modes,
                mid_modes=mid_modes,variant=variant,local_hidden_channels=hs,
                local_mixer_depth=local_mixer_depth,non_core_parameters=non_core_parameters)
        best = min(range(hidden_min, hidden_max+1),
            key=lambda h:abs(count(h)['real_parameter_equivalent']-target))
        schedule = [best]*depth
        for _ in range(depth*2):
            baseline=abs(count(schedule)['real_parameter_equivalent']-target)
            choices=[]
            for index in range(depth):
                for delta in (-1,1):
                    candidate=schedule.copy();candidate[index]+=delta
                    if hidden_min<=candidate[index]<=hidden_max:
                        choices.append((abs(count(candidate)['real_parameter_equivalent']-target),index,delta,candidate))
            if not choices:break
            candidate=min(choices,key=lambda x:(x[0],x[1],x[2]))
            if candidate[0]>=baseline:break
            schedule=candidate[-1]
        counts=count(schedule)
        spec=validated_spec({'variant':variant,'mid_modes':mid_modes,
            'local_hidden_channels':schedule,'local_mixer_depth':local_mixer_depth})
        results[variant]={'operator_spec':spec,
            'trainer_parameters':{'operator_variant':'hf_cfno','width':width,'depth':depth,
                                  'modes':modes,'high_modes':mid_modes},
            'parameter_count':counts,'target_real_parameter_equivalent':target,
            'target_relative_error':(counts['real_parameter_equivalent']-target)/target}
    return results

