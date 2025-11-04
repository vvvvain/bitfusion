# -*- coding:utf-8 -*-
"""
Author:
Date:
Description:
Version:
"""

# -*- coding: utf-8 -*-
"""
Benchmark Utilities
提供所有模型共用的层定义、数据类型、工具函数
"""

from dnnweaver2 import get_tensor
from dnnweaver2.graph import get_default_graph
from dnnweaver2.scalar.dtypes import FixedPoint, FQDtype
from dnnweaver2.tensorOps.cnn import (
    conv2D,
    matmul,
    maxPool,
    globalAvgPool,
    add,
    flatten,
    leakyReLU
)

# ========== 数据类型定义 ==========
INT8 = FixedPoint(8, 0)
INT4 = FixedPoint(4, 0)
FP32 = FQDtype.FP32


# ========== 基础层定义 ==========

def conv(tensor_in, filters=32, stride=None, kernel_size=3, pad='SAME',
         c_dtype=None, w_dtype=None, act='linear', group=1):
    """
    通用卷积层

    Args:
        tensor_in: 输入张量
        filters: 输出通道数
        stride: 步长，默认 (1,1,1,1)
        kernel_size: 卷积核大小
        pad: 填充方式 'SAME' 或 'VALID'
        c_dtype: 计算/输出数据类型
        w_dtype: 权重数据类型
        act: 激活函数类型 ('linear', 'leakyReLU')
        group: 分组卷积数，默认1（普通卷积）

    Returns:
        卷积输出张量
    """
    if stride is None:
        stride = (1, 1, 1, 1)

    input_channels = tensor_in.shape[-1]

    # 权重形状: (Cout, Kh, Kw, Cin)
    weights = get_tensor(
        shape=(filters, kernel_size, kernel_size, input_channels),
        name='weights',
        dtype=w_dtype
    )

    # 偏置: 纯整型时使用 FixedPoint(32, 0)
    biases = get_tensor(
        shape=(filters,),
        name='biases',
        dtype=FixedPoint(32, 0)
    )

    # 执行卷积
    _conv = conv2D(tensor_in, weights, biases, stride=stride, pad=pad,
                   dtype=c_dtype, group=group)

    # 激活函数
    if act == 'leakyReLU':
        _conv = leakyReLU(_conv, dtype=_conv.dtype)
    elif act != 'linear':
        raise ValueError(f'Unknown activation type: {act}')

    return _conv


def fc(tensor_in, output_channels=1024, f_dtype=None, w_dtype=None, act='linear'):
    """
    全连接层

    Args:
        tensor_in: 输入张量
        output_channels: 输出通道数
        f_dtype: 输出数据类型
        w_dtype: 权重数据类型
        act: 激活函数类型

    Returns:
        全连接输出张量
    """
    input_channels = tensor_in.shape[-1]

    weights = get_tensor(
        shape=(output_channels, input_channels),
        name='weights',
        dtype=w_dtype
    )

    # 纯整型: frac_bits=0 => bias 也用 32,0
    biases = get_tensor(
        shape=(output_channels,),
        name='biases',
        dtype=FixedPoint(32, 0)
    )

    _fc = matmul(tensor_in, weights, biases, dtype=f_dtype)

    return _fc if act == 'linear' else _fc


# ========== MobileNet 专用层 ==========

def conv_pw(tensor_in, out_ch, c_dtype=None, w_dtype=None, act='linear', scope='pw_1x1'):
    """
    Pointwise 1x1 卷积（用于 MobileNet 的投影/扩展）

    Args:
        tensor_in: 输入张量
        out_ch: 输出通道数
        c_dtype: 计算数据类型
        w_dtype: 权重数据类型
        act: 激活函数
        scope: 命名空间

    Returns:
        1x1 卷积输出
    """
    with get_default_graph().name_scope(scope):
        return conv(tensor_in, filters=out_ch, kernel_size=1, pad='SAME',
                    stride=(1, 1, 1, 1), c_dtype=c_dtype, w_dtype=w_dtype,
                    act=act, group=1)


def conv_dw_approx(tensor_in, kernel_size=3, stride=(1, 1, 1, 1), pad='SAME',
                   c_dtype=None, w_dtype=None, act='linear', scope='dw_3x3'):
    """
    Depthwise 卷积 - 近似版本
    使用常规 3x3 卷积 + filters=in_ch 做近似（BitFusion 统计可直接跑）

    Args:
        tensor_in: 输入张量
        kernel_size: 卷积核大小
        stride: 步长
        pad: 填充方式
        c_dtype: 计算数据类型
        w_dtype: 权重数据类型
        act: 激活函数
        scope: 命名空间

    Returns:
        Depthwise 卷积输出
    """
    in_ch = tensor_in.shape[-1]
    with get_default_graph().name_scope(scope):
        return conv(tensor_in, filters=in_ch, kernel_size=kernel_size, pad=pad,
                    stride=stride, c_dtype=c_dtype, w_dtype=w_dtype,
                    act=act, group=1)


def conv_dw_strict(tensor_in, kernel_size=3, stride=(1, 1, 1, 1), pad='SAME',
                   c_dtype=None, w_dtype=None, act='linear', scope='dw_3x3_strict'):
    """
    Depthwise 卷积 - 严格版本
    使用 group=in_channels 实现真正的 depthwise 卷积

    Args:
        tensor_in: 输入张量
        kernel_size: 卷积核大小
        stride: 步长
        pad: 填充方式
        c_dtype: 计算数据类型
        w_dtype: 权重数据类型
        act: 激活函数
        scope: 命名空间

    Returns:
        Depthwise 卷积输出
    """
    in_ch = tensor_in.shape[-1]
    with get_default_graph().name_scope(scope):
        weights = get_tensor(
            shape=(in_ch, kernel_size, kernel_size, in_ch),
            name='weights',
            dtype=w_dtype
        )
        biases = get_tensor(
            shape=(in_ch,),
            name='biases',
            dtype=FixedPoint(32, 0)
        )

        y = conv2D(tensor_in, weights, biases, stride=stride, pad=pad,
                   dtype=c_dtype, group=in_ch)

        if act == 'leakyReLU':
            y = leakyReLU(y, dtype=y.dtype)
        elif act != 'linear':
            raise ValueError(f'Unknown activation type: {act}')

        return y


def conv_sep_strict(tensor_in, out_ch, kernel_size=3, stride=(1, 1, 1, 1), pad='SAME',
                    c_dtype=None, w_dtype=None, act='linear', scope='sep_dw_pw_strict'):
    """
    Separable 卷积 = strict depthwise (groups=Cin) + pointwise 1x1

    Args:
        tensor_in: 输入张量
        out_ch: 输出通道数
        kernel_size: Depthwise 卷积核大小
        stride: 步长
        pad: 填充方式
        c_dtype: 计算数据类型
        w_dtype: 权重数据类型
        act: 激活函数
        scope: 命名空间

    Returns:
        Separable 卷积输出
    """
    with get_default_graph().name_scope(scope):
        y = conv_dw_strict(tensor_in, kernel_size=kernel_size, stride=stride, pad=pad,
                           c_dtype=c_dtype, w_dtype=w_dtype, act='linear',
                           scope=f'{scope}_dw')
        y = conv_pw(y, out_ch, c_dtype=c_dtype, w_dtype=w_dtype,
                    act=act, scope=f'{scope}_pw')
        return y


# ========== MobileNetV2 专用模块 ==========

def mbv2_inverted_residual(tensor_in, in_ch, out_ch, expand_ratio=6,
                           stride=(1, 1, 1, 1), c_dtype=None, w_dtype=None,
                           use_residual=True, use_strict_dw=True, scope='IR'):
    """
    MobileNetV2 Inverted Residual Block

    结构: x -> 1x1(expand t*in) -> 3x3 DW(s) -> 1x1(project out) -> (+x, 条件满足)

    Args:
        tensor_in: 输入张量
        in_ch: 输入通道数
        out_ch: 输出通道数
        expand_ratio: 扩展比例
        stride: 步长
        c_dtype: 计算数据类型
        w_dtype: 权重数据类型
        use_residual: 是否使用残差连接
        use_strict_dw: 是否使用严格 depthwise (group=in_ch)
        scope: 命名空间

    Returns:
        IR block 输出
    """
    mid = in_ch * expand_ratio

    with get_default_graph().name_scope(scope):
        # 1) Expand 1x1
        y = conv_pw(tensor_in, mid, c_dtype=c_dtype, w_dtype=w_dtype,
                    act='linear', scope=f'{scope}_expand_1x1')

        # 2) Depthwise 3x3
        if use_strict_dw:
            y = conv_dw_strict(y, kernel_size=3, stride=stride, pad='SAME',
                               c_dtype=c_dtype, w_dtype=w_dtype, act='linear',
                               scope=f'{scope}_dw_3x3')
        else:
            y = conv_dw_approx(y, kernel_size=3, stride=stride, pad='SAME',
                               c_dtype=c_dtype, w_dtype=w_dtype, act='linear',
                               scope=f'{scope}_dw_3x3')

        # 3) Project 1x1
        y = conv_pw(y, out_ch, c_dtype=c_dtype, w_dtype=w_dtype,
                    act='linear', scope=f'{scope}_project_1x1')

        # 4) Residual connection
        if use_residual and stride == (1, 1, 1, 1) and in_ch == out_ch:
            with get_default_graph().name_scope(f'{scope}_add'):
                y = add((tensor_in, y))

        return y


def dtype_bridge(tensor_in, target_dtype, scope='dtype_bridge'):
    """
    数据类型转换桥接层（用于混合精度模型）
    使用 1x1 卷积将张量转换到目标数据类型

    Args:
        tensor_in: 输入张量
        target_dtype: 目标数据类型
        scope: 命名空间

    Returns:
        转换后的张量
    """
    with get_default_graph().name_scope(scope):
        in_ch = tensor_in.shape[-1]
        w = get_tensor(
            shape=(in_ch, 1, 1, in_ch),
            name='weights',
            dtype=target_dtype
        )
        b = get_tensor(
            shape=(in_ch,),
            name='biases',
            dtype=FixedPoint(32, 0)
        )
        return conv2D(tensor_in, w, b, stride=(1, 1, 1, 1), pad='SAME',
                      dtype=target_dtype, group=1)


# ========== 统计工具函数 ==========

def get_bench_numbers(graph, sim_obj, batch_size=1):
    """
    统计网络中每个操作的性能指标

    Args:
        graph: 网络图对象
        sim_obj: 模拟器对象
        batch_size: 批大小

    Returns:
        dict: {op_name: stats} 每个操作的统计信息
    """
    stats = {}
    for opname, op in graph.op_registry.items():
        out = sim_obj.get_cycles(op, batch_size)
        if out is not None:
            s, l = out
            stats[opname] = s
    return stats


# ========== 常用配置 ==========

# MobileNetV2 标准配置 (t, c, n, s)
MOBILENETV2_CONFIG = [
    (1, 16, 1, 1),  # stage 1
    (6, 24, 2, 2),  # stage 2
    (6, 32, 3, 2),  # stage 3
    (6, 64, 4, 2),  # stage 4
    (6, 96, 3, 1),  # stage 5
    (6, 160, 3, 2),  # stage 6
    (6, 320, 1, 1),  # stage 7
]