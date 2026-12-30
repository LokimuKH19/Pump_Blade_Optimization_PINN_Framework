"""Execution-only RCM optimization; parameter names, operators and dtype stay fixed."""
from types import MethodType

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def pointwise_mlp(self, x):
    """The same bias-free 1x1 kernels, executed as per-point matrix products."""
    x = x.permute(0, 2, 3, 1).contiguous()
    for layer in self.net:
        if isinstance(layer, torch.nn.Conv2d):
            if layer.kernel_size != (1, 1) or layer.groups != 1:
                raise ValueError('The runtime accepts pointwise dense kernels only')
            x = F.linear(x, layer.weight[:, :, 0, 0], layer.bias)
        else:
            x = layer(x)
    return x.permute(0, 3, 1, 2)


def staged_core(self, x):
    """Keep one recomputation boundary per residual block instead of nested cores."""
    x = self.feature_grid(x)
    x = self.fc0(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
    for block, pointwise in zip(self.blocks, self.wconvs):
        def step(value, block=block, pointwise=pointwise):
            return F.gelu(block(value) + pointwise(value))
        if self.training and torch.is_grad_enabled():
            x = checkpoint(step, x, use_reentrant=False)
        else:
            x = step(x)
    x = F.gelu(self.fc1(x.permute(0, 2, 3, 1)))
    return self.fc2(x).permute(0, 3, 1, 2)


def apply_core(core):
    import NeuralOperators as ops
    if not isinstance(core, ops.RCM_CFNO2d_small):
        raise ValueError('Runtime is restricted to native RCM A/B/AB cores')
    signature = [(name, tuple(p.shape), p.dtype) for name, p in core.named_parameters()]
    count = 0
    for module in core.modules():
        if isinstance(module, ops.RCMLocalChannelMixer):
            module.forward = MethodType(pointwise_mlp, module)
            count += 1
    core.forward = MethodType(staged_core, core)
    if signature != [(name, tuple(p.shape), p.dtype) for name, p in core.named_parameters()]:
        raise ValueError('Execution optimization changed the parameter signature')
    return count


def apply_trainer(trainer, *, slice_batch_size=4):
    count = apply_core(trainer.model.core)
    trainer.model.use_activation_checkpointing = False
    trainer.model.slice_batch_size = int(slice_batch_size)
    trainer.model._runtime_slice_batch_size = int(slice_batch_size)
    return {'local_mlp_count': count, 'checkpoint_scope': 'residual_block',
            'pointwise_implementation': 'float32_linear', 'slice_batch_size': int(slice_batch_size),
            'parameter_names_shapes_dtype_unchanged': True, 'mixed_precision_added': False}
