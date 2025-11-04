# -*- coding:utf-8 -*-
"""
Author:
Date:
Description:
Version:
"""
# -*- coding: utf-8 -*-
"""
ResNet-20 for CIFAR-10/100
基于论文: "Deep Residual Learning for Image Recognition" (He et al., 2016)
CIFAR 版本使用更小的输入尺寸 (32x32) 和特殊的网络结构
"""

import logging

from dnnweaver2 import get_tensor
from dnnweaver2.graph import Graph, get_default_graph
from bitfusion.src.benchmarks.utils import (
    conv, fc, add, INT8, FP32
)
from dnnweaver2.tensorOps.cnn import flatten
from dnnweaver2.tensorOps.cnn import globalAvgPool
from dnnweaver2.tensorOps.cnn import leakyReLU, batch_norm


# def _resnet20_block(tensor_in, filters, stride=(1,1,1,1),
#                     c_dtype=None, w_dtype=None, scope='block'):
#     with get_default_graph().name_scope(scope):
#         x = conv(tensor_in, filters=filters, kernel_size=3,
#                  stride=stride, pad='SAME',
#                  c_dtype=c_dtype, w_dtype=w_dtype, act='linear')
#         # x = batch_norm(x)     # 建议启用
#         x = leakyReLU(x)
#
#         x = conv(x, filters=filters, kernel_size=3,
#                  stride=(1,1,1,1), pad='SAME',
#                  c_dtype=c_dtype, w_dtype=w_dtype, act='linear')
#         # x = batch_norm(x)     # 建议启用
#
#         in_channels = tensor_in.shape[-1]
#         if stride != (1,1,1,1) or in_channels != filters:
#             shortcut = conv(tensor_in, filters=filters, kernel_size=1,
#                             stride=stride, pad='SAME',
#                             c_dtype=c_dtype, w_dtype=w_dtype, act='linear')
#             # shortcut = batch_norm(shortcut)  # 让投影分布匹配
#         else:
#             shortcut = tensor_in
#
#         out = add((shortcut, x))
#         out =leakyReLU(out)
#         return out
#
#
# def _build_resnet20_cifar(dataset='CIFAR-10', c_dtype=None, w_dtype=None):
#     """
#     构建 ResNet-20 网络（CIFAR 版本）
#
#     网络结构:
#       - Input: 32x32x3
#       - Conv1: 3x3, 16, stride=1
#       - Stage1: 3 blocks, 16 filters, stride=1
#       - Stage2: 3 blocks, 32 filters, stride=2 (first block)
#       - Stage3: 3 blocks, 64 filters, stride=2 (first block)
#       - Global Average Pooling
#       - FC: 10/100 classes
#
#     Args:
#         dataset: 'CIFAR-10' 或 'CIFAR-100'
#         c_dtype: 计算数据类型
#         w_dtype: 权重数据类型
#
#     Returns:
#         Graph: 网络计算图
#     """
#     # 确定输出类别数
#     num_classes = 10 if dataset == 'CIFAR-10' else 100
#
#     # 模型名称
#     dtype_name = 'FP32' if c_dtype == FP32 else 'INT8'
#     model_name = f'ResNet-20-{dataset}-{dtype_name}'
#
#     g = Graph(model_name, dataset=dataset, log_level=logging.INFO)
#     batch_size = 1
#
#     with g.as_default():
#         # ===== 输入层 =====
#         with g.name_scope('inputs'):
#             x = get_tensor(
#                 shape=(batch_size, 32, 32, 3),
#                 name='data',
#                 dtype=c_dtype,
#                 trainable=False
#             )
#
#         # ===== Initial Conv =====
#         with g.name_scope('conv1'):
#             x = conv(x, filters=16, kernel_size=3,
#                      stride=(1, 1, 1, 1), pad='SAME',
#                      c_dtype=c_dtype, w_dtype=w_dtype, act='linear')
#
#         # ===== Stage 1: 16 filters =====
#         with g.name_scope('stage1'):
#             for i in range(3):
#                 x = _resnet20_block(
#                     x, filters=16,
#                     stride=(1, 1, 1, 1),
#                     c_dtype=c_dtype, w_dtype=w_dtype,
#                     scope=f'block{i + 1}'
#                 )
#
#         # ===== Stage 2: 32 filters =====
#         with g.name_scope('stage2'):
#             for i in range(3):
#                 stride = (1, 2, 2, 1) if i == 0 else (1, 1, 1, 1)
#                 x = _resnet20_block(
#                     x, filters=32,
#                     stride=stride,
#                     c_dtype=c_dtype, w_dtype=w_dtype,
#                     scope=f'block{i + 1}'
#                 )
#
#         # ===== Stage 3: 64 filters =====
#         with g.name_scope('stage3'):
#             for i in range(3):
#                 stride = (1, 2, 2, 1) if i == 0 else (1, 1, 1, 1)
#                 x = _resnet20_block(
#                     x, filters=64,
#                     stride=stride,
#                     c_dtype=c_dtype, w_dtype=w_dtype,
#                     scope=f'block{i + 1}'
#                 )
#
#         # ===== Global Average Pooling =====
#         with g.name_scope('global_avg_pool'):
#             # CIFAR: 32x32 -> 8x8 after 2 stride-2 stages
#             # 使用 8x8 平均池化等效于 Global Average Pooling
#             x = globalAvgPool(x, name = None, dtype=None)  # 形状 [N, C]
#             # 输出形状: [batch, 1, 1, 64]
#
#         # ===== Flatten =====
#         with g.name_scope('flatten'):
#             x = flatten(x)  # [batch, 64]
#
#         # ===== Fully Connected =====
#         with g.name_scope('fc'):
#             x = fc(x, output_channels=num_classes,
#                    f_dtype=c_dtype, w_dtype=w_dtype, act='linear')
#
#     return g
#
#
# # ========== CIFAR-10 ==========
#
# def get_resnet20_cifar10_fp32():
#     """
#     ResNet-20 for CIFAR-10 (FP32)
#
#     - Input: 32x32x3
#     - Parameters: ~0.27M
#     - FLOPs: ~40M
#     - Accuracy: ~91-92% on CIFAR-10
#
#     Returns:
#         Graph: ResNet-20 CIFAR-10 FP32 计算图
#     """
#     return _build_resnet20_cifar(dataset='CIFAR-10', c_dtype=FP32, w_dtype=FP32)
#
#
# def get_resnet20_cifar10_int8():
#     """
#     ResNet-20 for CIFAR-10 (INT8)
#
#     - Input: 32x32x3
#     - Parameters: ~0.27M
#     - Quantization: 8-bit weights and activations
#     - Typical accuracy drop: <1% compared to FP32
#
#     Returns:
#         Graph: ResNet-20 CIFAR-10 INT8 计算图
#     """
#     return _build_resnet20_cifar(dataset='CIFAR-10', c_dtype=INT8, w_dtype=INT8)
#
#
# # ========== CIFAR-100 ==========
#
# def get_resnet20_cifar100_fp32():
#     """
#     ResNet-20 for CIFAR-100 (FP32)
#
#     - Input: 32x32x3
#     - Parameters: ~0.28M (slightly more due to 100-class FC)
#     - FLOPs: ~40M
#     - Accuracy: ~67-68% on CIFAR-100
#
#     Returns:
#         Graph: ResNet-20 CIFAR-100 FP32 计算图
#     """
#     return _build_resnet20_cifar(dataset='CIFAR-100', c_dtype=FP32, w_dtype=FP32)
#
#
# def get_resnet20_cifar100_int8():
#     """
#     ResNet-20 for CIFAR-100 (INT8)
#
#     - Input: 32x32x3
#     - Parameters: ~0.28M
#     - Quantization: 8-bit weights and activations
#     - Typical accuracy drop: <1% compared to FP32
#
#     Returns:
#         Graph: ResNet-20 CIFAR-100 INT8 计算图
#     """
#     return _build_resnet20_cifar(dataset='CIFAR-100', c_dtype=INT8, w_dtype=INT8)
#
#
# # ========== 模型信息 ==========
#
# MODEL_CONFIGS = {
#     'CIFAR10-RESNET20_FP32': {
#         'function': get_resnet20_cifar10_fp32,
#         'dataset': 'CIFAR-10',
#         'dtype': 'FP32',
#         'input_shape': (32, 32, 3),
#         'num_classes': 10,
#         'params': '~0.27M',
#         'flops': '~40M',
#         'description': 'ResNet-20 for CIFAR-10 with FP32 precision'
#     },
#     'CIFAR10-RESNET20_INT8': {
#         'function': get_resnet20_cifar10_int8,
#         'dataset': 'CIFAR-10',
#         'dtype': 'INT8',
#         'input_shape': (32, 32, 3),
#         'num_classes': 10,
#         'params': '~0.27M',
#         'flops': '~40M',
#         'description': 'ResNet-20 for CIFAR-10 with INT8 quantization'
#     },
#     'CIFAR100-RESNET20_FP32': {
#         'function': get_resnet20_cifar100_fp32,
#         'dataset': 'CIFAR-100',
#         'dtype': 'FP32',
#         'input_shape': (32, 32, 3),
#         'num_classes': 100,
#         'params': '~0.28M',
#         'flops': '~40M',
#         'description': 'ResNet-20 for CIFAR-100 with FP32 precision'
#     },
#     'CIFAR100-RESNET20_INT8': {
#         'function': get_resnet20_cifar100_int8,
#         'dataset': 'CIFAR-100',
#         'dtype': 'INT8',
#         'input_shape': (32, 32, 3),
#         'num_classes': 100,
#         'params': '~0.28M',
#         'flops': '~40M',
#         'description': 'ResNet-20 for CIFAR-100 with INT8 quantization'
#     }
# }
#
#
# def get_model_info(model_name):
#     """
#     获取模型配置信息
#
#     Args:
#         model_name: 模型名称
#
#     Returns:
#         dict: 模型配置字典
#     """
#     return MODEL_CONFIGS.get(model_name, None)
#
#
# # ========== 测试代码 ==========
# if __name__ == '__main__':
#     # 测试所有模型是否可以正常构建
#     print("Testing ResNet-20 CIFAR models...")
#     print("=" * 60)
#
#     models = [
#         ('CIFAR10-RESNET20_FP32', get_resnet20_cifar10_fp32),
#         ('CIFAR10-RESNET20_INT8', get_resnet20_cifar10_int8),
#         ('CIFAR100-RESNET20_FP32', get_resnet20_cifar100_fp32),
#         ('CIFAR100-RESNET20_INT8', get_resnet20_cifar100_int8),
#     ]
#
#     for name, func in models:
#         try:
#             graph = func()
#             info = MODEL_CONFIGS[name]
#             print(f"\n✓ {name}")
#             print(f"  Dataset      : {info['dataset']}")
#             print(f"  Dtype        : {info['dtype']}")
#             print(f"  Input Shape  : {info['input_shape']}")
#             print(f"  Num Classes  : {info['num_classes']}")
#             print(f"  Parameters   : {info['params']}")
#             print(f"  FLOPs        : {info['flops']}")
#             print(f"  Total Ops    : {len(graph.op_registry)}")
#         except Exception as e:
#             print(f"\n✗ {name}")
#             print(f"  Error: {e}")
#
#     print("\n" + "=" * 60)
#     print("All tests completed!")


# -*- coding: utf-8 -*-
"""
ResNet-20 for CIFAR-10/100 (FP32, no BN; ReLU only)
- Uses dnnweaver2 FQDtype.FP32 to avoid dtype isinstance errors
- Keeps unique name scopes per conv to avoid weight name collision
- Post-activation style without BN: Conv -> ReLU; second Conv linear; Add -> ReLU
"""

import logging

from dnnweaver2 import get_tensor
from dnnweaver2.graph import Graph, get_default_graph
# NOTE: Avoid FQDtype usage to bypass isinstance issues in some builds
from dnnweaver2.tensorOps.cnn import globalAvgPool, flatten, leakyReLU

# Use conv/fc/add from bitfusion utils (assumes they honor dnnweaver2 dtypes)
from bitfusion.src.benchmarks.utils import conv, fc, add


def _resnet20_block(tensor_in, filters, stride=(1, 1, 1, 1),
                    c_dtype=None, w_dtype=None, scope='block'):
    """Basic residual block for CIFAR ResNet-20 (no BN, ReLU only).

    Structure (post-activation, no BN):
      x -> Conv3x3(stride) -> ReLU -> Conv3x3 -> (+ shortcut) -> ReLU
    If stride != 1 or channels mismatch, use 1x1 projection for shortcut.
    """
    with get_default_graph().name_scope(scope):
        # Conv 1: 3x3, then ReLU
        with get_default_graph().name_scope('conv1'):
            x = conv(tensor_in, filters=filters, kernel_size=3,
                     stride=stride, pad='SAME',
                     act='linear')
            x = leakyReLU(x)

        # Conv 2: 3x3, linear (no activation here)
        with get_default_graph().name_scope('conv2'):
            x = conv(x, filters=filters, kernel_size=3,
                     stride=(1, 1, 1, 1), pad='SAME',
                     act='linear')

        # Shortcut
        in_channels = tensor_in.shape[-1]
        if stride != (1, 1, 1, 1) or in_channels != filters:
            with get_default_graph().name_scope('projection'):
                shortcut = conv(tensor_in, filters=filters, kernel_size=1,
                                stride=stride, pad='SAME',
                                act='linear')
        else:
            shortcut = tensor_in

        # Add and final ReLU
        with get_default_graph().name_scope('add'):
            out = add((shortcut, x))
        out = leakyReLU(out)
        return out


def _build_resnet20_cifar(dataset='CIFAR-10', c_dtype=None, w_dtype=None):
    """Build ResNet-20 graph for CIFAR-10/100 using *module style*:
    each stage is a single `with g.name_scope('stageX'):` that *loops 3 blocks* inside.
    No BN; ReLU after first conv in a block and after Add (post-activation, no BN).
    """
    num_classes = 10 if dataset == 'CIFAR-10' else 100
    dtype_name = 'FP32' if c_dtype is not None and str(c_dtype).upper().find('FP32') != -1 else 'INT8'
    model_name = f'ResNet-20-{dataset}-{dtype_name}-module'

    g = Graph(model_name, dataset=dataset, log_level=logging.INFO)
    batch_size = 1

    with g.as_default():
        # Inputs
        with g.name_scope('inputs'):
            x = get_tensor(
                shape=(batch_size, 32, 32, 3),
                name='data',
                dtype=c_dtype if c_dtype is not None else float,
                trainable=False,
            )

        # Stem: Conv3x3(16) -> ReLU
        with g.name_scope('stem'):
            x = conv(x, filters=16, kernel_size=3,
                     stride=(1, 1, 1, 1), pad='SAME',
                     c_dtype=c_dtype, w_dtype=w_dtype, act='linear')
            x = leakyReLU(x)

        # ---- Stage 1: 3 blocks, filters=16 ----
        with g.name_scope('stage1'):
            for b in range(1, 4):
                with g.name_scope(f'block{b}'):
                    # conv1 (3x3) + ReLU
                    with g.name_scope('conv1'):
                        y = conv(x, filters=16, kernel_size=3,
                                 stride=(1, 1, 1, 1), pad='SAME',
                                 c_dtype=c_dtype, w_dtype=w_dtype, act='linear')
                        y = leakyReLU(y)
                    # conv2 (3x3) linear
                    with g.name_scope('conv2'):
                        y = conv(y, filters=16, kernel_size=3,
                                 stride=(1, 1, 1, 1), pad='SAME',
                                 c_dtype=c_dtype, w_dtype=w_dtype, act='linear')
                    # shortcut (identity)
                    shortcut = x
                    # add + ReLU
                    with g.name_scope('add'):
                        x = add((shortcut, y))
                    x = leakyReLU(x)

        # ---- Stage 2: 3 blocks, filters=32 (first block stride=2) ----
        with g.name_scope('stage2'):
            for b in range(1, 4):
                stride = (1, 2, 2, 1) if b == 1 else (1, 1, 1, 1)
                with g.name_scope(f'block{b}'):
                    # conv1 (3x3, maybe downsample) + ReLU
                    with g.name_scope('conv1'):
                        y = conv(x, filters=32, kernel_size=3,
                                 stride=stride, pad='SAME',
                                 c_dtype=c_dtype, w_dtype=w_dtype, act='linear')
                        y = leakyReLU(y)
                    # conv2 (3x3) linear
                    with g.name_scope('conv2'):
                        y = conv(y, filters=32, kernel_size=3,
                                 stride=(1, 1, 1, 1), pad='SAME',
                                 c_dtype=c_dtype, w_dtype=w_dtype, act='linear')
                    # shortcut (projection if needed)
                    in_ch = x.shape[-1]
                    if stride != (1, 1, 1, 1) or in_ch != 32:
                        with g.name_scope('projection'):
                            shortcut = conv(x, filters=32, kernel_size=1,
                                            stride=stride, pad='SAME',
                                            c_dtype=c_dtype, w_dtype=w_dtype, act='linear')
                    else:
                        shortcut = x
                    # add + ReLU
                    with g.name_scope('add'):
                        x = add((shortcut, y))
                    x = leakyReLU(x)

        # ---- Stage 3: 3 blocks, filters=64 (first block stride=2) ----
        with g.name_scope('stage3'):
            for b in range(1, 4):
                stride = (1, 2, 2, 1) if b == 1 else (1, 1, 1, 1)
                with g.name_scope(f'block{b}'):
                    # conv1 (3x3, maybe downsample) + ReLU
                    with g.name_scope('conv1'):
                        y = conv(x, filters=64, kernel_size=3,
                                 stride=stride, pad='SAME',
                                 c_dtype=c_dtype, w_dtype=w_dtype, act='linear')
                        y = leakyReLU(y)
                    # conv2 (3x3) linear
                    with g.name_scope('conv2'):
                        y = conv(y, filters=64, kernel_size=3,
                                 stride=(1, 1, 1, 1), pad='SAME',
                                 c_dtype=c_dtype, w_dtype=w_dtype, act='linear')
                    # shortcut (projection if needed)
                    in_ch = x.shape[-1]
                    if stride != (1, 1, 1, 1) or in_ch != 64:
                        with g.name_scope('projection'):
                            shortcut = conv(x, filters=64, kernel_size=1,
                                            stride=stride, pad='SAME',
                                            c_dtype=c_dtype, w_dtype=w_dtype, act='linear')
                    else:
                        shortcut = x
                    # add + ReLU
                    with g.name_scope('add'):
                        x = add((shortcut, y))
                    x = leakyReLU(x)

        # Head: GAP -> Flatten -> FC
        with g.name_scope('head'):
            x = globalAvgPool(x, name=None, dtype=None)
            x = flatten(x)
            x = fc(x, output_channels=num_classes,
                   f_dtype=c_dtype, w_dtype=w_dtype, act='linear')

    return g


def get_resnet20_cifar10_fp32_noBN():
    return _build_resnet20_cifar(dataset='CIFAR-10')


def get_resnet20_cifar100_fp32_noBN():
    return _build_resnet20_cifar(dataset='CIFAR-100')


if __name__ == '__main__':
    print('Testing FP32 (no BN) ResNet-20 for CIFAR...')
    for name, fn in [
        ('CIFAR10-FP32-noBN', get_resnet20_cifar10_fp32_noBN),
        ('CIFAR100-FP32-noBN', get_resnet20_cifar100_fp32_noBN),
    ]:
        try:
            g = fn()
            print(f'✓ Built: {name} | ops={len(g.op_registry)}')
        except Exception as e:
            print(f'✗ Failed: {name} | {e}')





