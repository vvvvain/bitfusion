import argparse
import logging

from bitfusion.src.simulator.simulator import Simulator
from dnnweaver2.graph import Graph
from dnnweaver2.scalar.dtypes import FQDtype
from dnnweaver2.tensorOps.cnn import globalAvgPool  # 本文件顶部未显式导入，这里局部导入
from dnnweaver2.tensorOps.cnn import maxPool, matmul


# ========= 公共层封装（保持与原文件一致的风格） =========
def fc(tensor_in, output_channels=1024, f_dtype=None, w_dtype=None, act='linear'):
    input_channels = tensor_in.shape[-1]
    weights = get_tensor(shape=(output_channels, input_channels),
                         name='weights', dtype=w_dtype)
    # 纯整型：frac_bits=0 => bias 也用 32,0
    biases = get_tensor(shape=(output_channels,),
                        name='biases',
                        dtype=FixedPoint(32, 0))                # dtype=FixedPoint(32, w_dtype.frac_bits + tensor_in.dtype.frac_bits)
    _fc = matmul(tensor_in, weights, biases, dtype=f_dtype)
    return _fc if act == 'linear' else _fc  # 保持最简：不做激活

def conv(tensor_in, filters=32, stride=None, kernel_size=3, pad='SAME',
         c_dtype=None, w_dtype=None, act='linear'):
    if stride is None:
        stride = (1, 1, 1, 1)
    input_channels = tensor_in.shape[-1]
    weights = get_tensor(shape=(filters, kernel_size, kernel_size, input_channels),
                         name='weights', dtype=w_dtype)
    biases = get_tensor(shape=(filters,),
                        name='biases',
                        dtype=FixedPoint(32, 0))
    _conv = conv2D(tensor_in, weights, biases, stride=stride, pad=pad, dtype=c_dtype)
    return _conv if act == 'linear' else _conv  # 保持线性


# ======== MobileNet 通用积木（复用你现有 conv 的风格） ========
from dnnweaver2.tensorOps.cnn import add, flatten


def conv_pw(tensor_in, out_ch,
            c_dtype=None, w_dtype=None,
            act='linear', scope='pw_1x1'):
    """Pointwise 1x1 卷积：用于 MobileNet 的投影/扩张"""
    with get_default_graph().name_scope(scope):
        return conv(tensor_in, filters=out_ch, kernel_size=1, pad='SAME',
                    stride=(1,1,1,1),
                    c_dtype=c_dtype, w_dtype=w_dtype, act=act)

def conv_dw(tensor_in, kernel_size=3, stride=(1,1,1,1), pad='SAME',
            c_dtype=None, w_dtype=None,
            act='linear', scope='dw_3x3', exact_dw=False):
    """
    Depthwise 卷积：
    - exact_dw=False（默认）：用常规 3×3 卷积 + filters=in_ch 做近似（BitFusion 统计可直接跑）。
    - exact_dw=True：预留严格实现接口（需通道 slice/concat + 单通道 conv 支持）。
    """
    in_ch = tensor_in.shape[-1]
    with get_default_graph().name_scope(scope):
        if not exact_dw:
            return conv(tensor_in, filters=in_ch, kernel_size=kernel_size, pad=pad,
                        stride=stride, c_dtype=c_dtype, w_dtype=w_dtype, act=act)
        else:
            raise NotImplementedError("严格 depthwise 需要底层 slice/concat + 单通道 conv 支持。")

def conv_sep(tensor_in, out_ch,
             kernel_size=3, stride=(1,1,1,1), pad='SAME',
             c_dtype=None, w_dtype=None,
             act='linear', scope='sep_dw_pw', exact_dw=False):
    """Separable Conv = depthwise 3×3 + pointwise 1×1"""
    with get_default_graph().name_scope(scope):
        y = conv_dw(tensor_in, kernel_size=kernel_size, stride=stride, pad=pad,
                    c_dtype=c_dtype, w_dtype=w_dtype, act='linear',
                    exact_dw=exact_dw, scope=f'{scope}_dw')
        y = conv_pw(y, out_ch, c_dtype=c_dtype, w_dtype=w_dtype, act=act, scope=f'{scope}_pw')
        return y

def mbv2_ir(tensor_in, in_ch, out_ch, expand_ratio=6,
            stride=(1,1,1,1),
            c_dtype=None, w_dtype=None,
            use_residual=True, scope='IR'):
    """
    MobileNetV2 Inverted Residual:
      x -> 1x1(expand t*in) -> 3x3 DW(s) -> 1x1(project out) -> (+x, 条件满足)
    """
    mid = in_ch * expand_ratio
    with get_default_graph().name_scope(scope):
        y = conv_pw(tensor_in, mid, c_dtype=c_dtype, w_dtype=w_dtype, act='linear', scope=f'{scope}_expand_1x1')
        y = conv_dw(y, kernel_size=3, stride=stride, pad='SAME',
                    c_dtype=c_dtype, w_dtype=w_dtype, act='linear', scope=f'{scope}_dw_3x3', exact_dw=False)
        y = conv_pw(y, out_ch, c_dtype=c_dtype, w_dtype=w_dtype, act='linear', scope=f'{scope}_project_1x1')
        if use_residual and stride == (1,1,1,1) and in_ch == out_ch:
            with get_default_graph().name_scope(f'{scope}_add'):
                y = add((tensor_in, y))
        return y

# ======== Strict depthwise for MobileNet (uses group=in_channels) ========
from dnnweaver2.graph import get_default_graph
from dnnweaver2 import get_tensor
from dnnweaver2.tensorOps.cnn import conv2D, leakyReLU
from dnnweaver2.scalar.dtypes import FixedPoint

def conv_dw_strict(tensor_in, kernel_size=3, stride=(1,1,1,1), pad='SAME',
                   c_dtype=None, w_dtype=None, act='linear', scope='dw_3x3_strict'):
    """
    论文严格版 depthwise：groups = in_channels
    权重张量仍按 dnnweaver 约定 shape=(Cout, Kh, Kw, Cin)
    这里令 Cout = Cin，group = Cin，即每个通道自己卷自己（DW）。
    """
    in_ch = tensor_in.shape[-1]
    with get_default_graph().name_scope(scope):
        weights = get_tensor(shape=(in_ch, kernel_size, kernel_size, in_ch),
                             name='weights', dtype=w_dtype)
        biases  = get_tensor(shape=(in_ch,), name='biases',
                             dtype=FixedPoint(32, 0))
        y = conv2D(tensor_in, weights, biases, stride=stride, pad=pad, dtype=c_dtype, group=in_ch)

        if act == 'leakyReLU':
            y = leakyReLU(y, dtype=y.dtype)
        elif act != 'linear':
            raise ValueError('Unknown activation type {}'.format(act))
        return y

def conv_pw(tensor_in, out_ch, c_dtype=None, w_dtype=None, act='linear', scope='pw_1x1'):
    """Pointwise 1x1（保持你已有 conv 的风格）"""
    with get_default_graph().name_scope(scope):
        return conv(tensor_in, filters=out_ch, kernel_size=1, pad='SAME',
                    stride=(1,1,1,1), c_dtype=c_dtype, w_dtype=w_dtype, act=act)

def conv_sep_strict(tensor_in, out_ch, kernel_size=3, stride=(1,1,1,1), pad='SAME',
                    c_dtype=None, w_dtype=None, act='linear', scope='sep_dw_pw_strict'):
    """Separable = strict depthwise (groups=Cin) + pointwise 1x1"""
    with get_default_graph().name_scope(scope):
        y = conv_dw_strict(tensor_in, kernel_size=kernel_size, stride=stride, pad=pad,
                           c_dtype=c_dtype, w_dtype=w_dtype, act='linear', scope=f'{scope}_dw')
        y = conv_pw(y, out_ch, c_dtype=c_dtype, w_dtype=w_dtype, act=act, scope=f'{scope}_pw')
        return y


# ======== INT8 纯整型 dtype ========
INT8 = FixedPoint(8, 0)

# ======== MobileNet-V1（INT8 纯整型，严格DW + 严格Head） ========
def get_mobilenet_v1_int8():
    """
    MobileNetV1 (Howard'17) ImageNet 224x224，整网 INT8（FixedPoint(8,0)）
    严格实现：
      - DW: groups = in_channels 的 3x3 depthwise
      - PW: 1x1 pointwise
      - Head: GlobalAvgPool -> FC(1000)  （与 GAP->1x1 等价；dnnweaver 上更稳）
    """
    g = Graph('MobileNet-V1-INT8', dataset='ImageNet', log_level=logging.INFO)
    batch_size = 1
    INT8 = FixedPoint(8, 0)

    def dw_pw_strict(x, out_ch, stride, scope):
        """严格版 DW+PW（DW: group=Cin, PW: 1x1）"""
        with g.name_scope(scope):
            in_ch = x.shape[-1]
            # --- strict depthwise 3x3 ---
            with g.name_scope('dw3x3'):
                w_dw = get_tensor(shape=(in_ch, 3, 3, in_ch), name='weights', dtype=INT8)
                b_dw = get_tensor(shape=(in_ch,), name='biases',
                                  dtype=FixedPoint(32, 0))
                y = conv2D(x, w_dw, b_dw, stride=stride, pad='SAME', dtype=INT8, group=in_ch)
            # --- pointwise 1x1 ---
            with g.name_scope('pw1x1'):
                w_pw = get_tensor(shape=(out_ch, 1, 1, in_ch), name='weights', dtype=INT8)
                b_pw = get_tensor(shape=(out_ch,), name='biases',
                                  dtype=FixedPoint(32, 0))
                y = conv2D(y, w_pw, b_pw, stride=(1,1,1,1), pad='SAME', dtype=INT8, group=1)
            return y

    with g.as_default():
        with g.name_scope('inputs'):
            x = get_tensor(shape=(batch_size,224,224,3), name='data', dtype=INT8, trainable=False)

        # stem conv 3x3 s2, 32（常规卷积即可）
        with g.name_scope('stem'):
            x = conv(x, filters=32, kernel_size=3, pad='SAME',
                     stride=(1,2,2,1), c_dtype=INT8, w_dtype=INT8, act='linear')

        # 按 V1 顺序堆叠（每次都是 DW3x3 + PW1x1）
        x = dw_pw_strict(x,  64, (1,1,1,1), 'ds_064_s1')
        x = dw_pw_strict(x, 128, (1,2,2,1), 'ds_128_s2')
        x = dw_pw_strict(x, 128, (1,1,1,1), 'ds_128_s1')
        x = dw_pw_strict(x, 256, (1,2,2,1), 'ds_256_s2')
        x = dw_pw_strict(x, 256, (1,1,1,1), 'ds_256_s1')
        x = dw_pw_strict(x, 512, (1,2,2,1), 'ds_512_s2')
        for k in range(5):
            x = dw_pw_strict(x, 512, (1,1,1,1), f'ds_512_s1_{k+1}')
        x = dw_pw_strict(x, 1024, (1,2,2,1), 'ds_1024_s2')
        x = dw_pw_strict(x, 1024, (1,1,1,1), 'ds_1024_s1')

        # 论文严格Head：GAP -> FC(1000)（与 GAP->1x1 完全等价）
        with g.name_scope('global_avg_pool'):
            x = globalAvgPool(x, dtype=INT8)  # 形状 [N, C]
        with g.name_scope('fc_logits'):
            x = fc(x, output_channels=1000, w_dtype=INT8, f_dtype=INT8, act='linear')

    return g


# ======== MobileNet-V2（INT8 纯整型，严格DW + 严格Head） ========
def get_mobilenet_v2_int8():
    """
    MobileNetV2 (Sandler'18) ImageNet 224x224，INT8（FixedPoint(8,0)）
    配置 (t,c,n,s):
      (1,  16,1,1)
      (6,  24,2,2)
      (6,  32,3,2)
      (6,  64,4,2)
      (6,  96,3,1)
      (6, 160,3,2)
      (6, 320,1,1)
      -> 1x1(1280) -> GAP -> FC(1000)
    """
    g = Graph('MobileNet-V2-INT8', dataset='ImageNet', log_level=logging.INFO)
    batch_size = 1
    INT8 = FixedPoint(8, 0)

    def pw_1x1(x, out_ch, scope):
        with g.name_scope(scope):
            in_ch = x.shape[-1]
            w = get_tensor(shape=(out_ch, 1, 1, in_ch), name='weights', dtype=INT8)
            b = get_tensor(shape=(out_ch,), name='biases',
                           dtype=FixedPoint(32, 0))
            return conv2D(x, w, b, stride=(1,1,1,1), pad='SAME', dtype=INT8, group=1)

    def dw_3x3_strict(x, stride, scope):
        with g.name_scope(scope):
            in_ch = x.shape[-1]
            w = get_tensor(shape=(in_ch, 3, 3, in_ch), name='weights', dtype=INT8)
            b = get_tensor(shape=(in_ch,), name='biases',
                           dtype=FixedPoint(32, 0))
            return conv2D(x, w, b, stride=stride, pad='SAME', dtype=INT8, group=in_ch)

    def ir_block(x, in_ch, out_ch, t, stride, scope):
        """Inverted Residual：PW-expand -> strict DW -> PW-project (+ residual)"""
        with g.name_scope(scope):
            y = pw_1x1(x, in_ch * t, 'expand_1x1')
            y = dw_3x3_strict(y, stride, 'dw_3x3')
            y = pw_1x1(y, out_ch, 'project_1x1')
            if stride == (1,1,1,1) and in_ch == out_ch:
                with g.name_scope('add'):
                    y = add((x, y))
            return y

    with g.as_default():
        with g.name_scope('inputs'):
            x = get_tensor(shape=(batch_size,224,224,3), name='data', dtype=INT8, trainable=False)

        # stem 3x3 s2, 32
        with g.name_scope('stem'):
            x = conv(x, filters=32, kernel_size=3, pad='SAME',
                     stride=(1,2,2,1), c_dtype=INT8, w_dtype=INT8, act='linear')

        # 配置表 (t, c, n, s)
        settings = [
            (1,  16, 1, 1),
            (6,  24, 2, 2),
            (6,  32, 3, 2),
            (6,  64, 4, 2),
            (6,  96, 3, 1),
            (6, 160, 3, 2),
            (6, 320, 1, 1),
        ]

        in_ch = 32
        blk = 0
        for (t, c, n, s) in settings:
            for i in range(n):
                blk += 1
                stride = (1, s, s, 1) if i == 0 else (1,1,1,1)
                x = ir_block(x, in_ch, c, t, stride, f'ir_{blk}')
                in_ch = c

        # 最后 1x1 到 1280
        with g.name_scope('conv_last_1x1'):
            x = pw_1x1(x, 1280, 'last_1x1')

        # 论文严格Head：GAP -> FC(1000)
        with g.name_scope('global_avg_pool'):
            x = globalAvgPool(x, dtype=INT8)  # [N, C]
        with g.name_scope('fc_logits'):
            x = fc(x, output_channels=1000, w_dtype=INT8, f_dtype=INT8, act='linear')

    return g

def get_mobilenet_v2_int4():
    """
    MobileNetV2 (Sandler'18) ImageNet 224x224，INT4（FixedPoint(4,0)）
    配置 (t,c,n,s):
      (1,  16,1,1)
      (6,  24,2,2)
      (6,  32,3,2)
      (6,  64,4,2)
      (6,  96,3,1)
      (6, 160,3,2)
      (6, 320,1,1)
      -> 1x1(1280) -> GAP -> FC(1000)
    """
    g = Graph('MobileNet-V2-INT4', dataset='ImageNet', log_level=logging.INFO)
    batch_size = 1
    INT4 = FixedPoint(4, 0)

    def pw_1x1(x, out_ch, scope):
        with g.name_scope(scope):
            in_ch = x.shape[-1]
            w = get_tensor(shape=(out_ch, 1, 1, in_ch), name='weights', dtype=INT4)
            b = get_tensor(shape=(out_ch,), name='biases',
                           dtype=FixedPoint(32, 0))
            return conv2D(x, w, b, stride=(1,1,1,1), pad='SAME', dtype=INT4, group=1)

    def dw_3x3_strict(x, stride, scope):
        with g.name_scope(scope):
            in_ch = x.shape[-1]
            w = get_tensor(shape=(in_ch, 3, 3, in_ch), name='weights', dtype=INT4)
            b = get_tensor(shape=(in_ch,), name='biases',
                           dtype=FixedPoint(32, 0))
            return conv2D(x, w, b, stride=stride, pad='SAME', dtype=INT4, group=in_ch)

    def ir_block(x, in_ch, out_ch, t, stride, scope):
        """Inverted Residual：PW-expand -> strict DW -> PW-project (+ residual)"""
        with g.name_scope(scope):
            y = pw_1x1(x, in_ch * t, 'expand_1x1')
            y = dw_3x3_strict(y, stride, 'dw_3x3')
            y = pw_1x1(y, out_ch, 'project_1x1')
            if stride == (1,1,1,1) and in_ch == out_ch:
                with g.name_scope('add'):
                    y = add((x, y))
            return y

    with g.as_default():
        with g.name_scope('inputs'):
            x = get_tensor(shape=(batch_size,224,224,3), name='data', dtype=INT4, trainable=False)

        # stem 3x3 s2, 32
        with g.name_scope('stem'):
            x = conv(x, filters=32, kernel_size=3, pad='SAME',
                     stride=(1,2,2,1), c_dtype=INT4, w_dtype=INT4, act='linear')

        # 配置表 (t, c, n, s)
        settings = [
            (1,  16, 1, 1),
            (6,  24, 2, 2),
            (6,  32, 3, 2),
            (6,  64, 4, 2),
            (6,  96, 3, 1),
            (6, 160, 3, 2),
            (6, 320, 1, 1),
        ]

        in_ch = 32
        blk = 0
        for (t, c, n, s) in settings:
            for i in range(n):
                blk += 1
                stride = (1, s, s, 1) if i == 0 else (1,1,1,1)
                x = ir_block(x, in_ch, c, t, stride, f'ir_{blk}')
                in_ch = c

        # 最后 1x1 到 1280
        with g.name_scope('conv_last_1x1'):
            x = pw_1x1(x, 1280, 'last_1x1')

        # 论文严格Head：GAP -> FC(1000)
        with g.name_scope('global_avg_pool'):
            x = globalAvgPool(x, dtype=INT4)  # [N, C]
        with g.name_scope('fc_logits'):
            x = fc(x, output_channels=1000, w_dtype=INT4, f_dtype=INT4, act='linear')

    return g

def get_mobilenet_v2_int2():
    """
    MobileNetV2 (Sandler'18) ImageNet 224x224，INT2（FixedPoint(2,0)）
    配置 (t,c,n,s):
      (1,  16,1,1)
      (6,  24,2,2)
      (6,  32,3,2)
      (6,  64,4,2)
      (6,  96,3,1)
      (6, 160,3,2)
      (6, 320,1,1)
      -> 1x1(1280) -> GAP -> FC(1000)
    """
    g = Graph('MobileNet-V2-INT2', dataset='ImageNet', log_level=logging.INFO)
    batch_size = 1
    INT2 = FixedPoint(2, 0)

    def pw_1x1(x, out_ch, scope):
        with g.name_scope(scope):
            in_ch = x.shape[-1]
            w = get_tensor(shape=(out_ch, 1, 1, in_ch), name='weights', dtype=INT2)
            b = get_tensor(shape=(out_ch,), name='biases',
                           dtype=FixedPoint(32, 0))
            return conv2D(x, w, b, stride=(1,1,1,1), pad='SAME', dtype=INT2, group=1)

    def dw_3x3_strict(x, stride, scope):
        with g.name_scope(scope):
            in_ch = x.shape[-1]
            w = get_tensor(shape=(in_ch, 3, 3, in_ch), name='weights', dtype=INT2)
            b = get_tensor(shape=(in_ch,), name='biases',
                           dtype=FixedPoint(32, 0))
            return conv2D(x, w, b, stride=stride, pad='SAME', dtype=INT2, group=in_ch)

    def ir_block(x, in_ch, out_ch, t, stride, scope):
        """Inverted Residual：PW-expand -> strict DW -> PW-project (+ residual)"""
        with g.name_scope(scope):
            y = pw_1x1(x, in_ch * t, 'expand_1x1')
            y = dw_3x3_strict(y, stride, 'dw_3x3')
            y = pw_1x1(y, out_ch, 'project_1x1')
            if stride == (1,1,1,1) and in_ch == out_ch:
                with g.name_scope('add'):
                    y = add((x, y))
            return y

    with g.as_default():
        with g.name_scope('inputs'):
            x = get_tensor(shape=(batch_size,224,224,3), name='data', dtype=INT2, trainable=False)

        # stem 3x3 s2, 32
        with g.name_scope('stem'):
            x = conv(x, filters=32, kernel_size=3, pad='SAME',
                     stride=(1,2,2,1), c_dtype=INT2, w_dtype=INT2, act='linear')

        # 配置表 (t, c, n, s)
        settings = [
            (1,  16, 1, 1),
            (6,  24, 2, 2),
            (6,  32, 3, 2),
            (6,  64, 4, 2),
            (6,  96, 3, 1),
            (6, 160, 3, 2),
            (6, 320, 1, 1),
        ]

        in_ch = 32
        blk = 0
        for (t, c, n, s) in settings:
            for i in range(n):
                blk += 1
                stride = (1, s, s, 1) if i == 0 else (1,1,1,1)
                x = ir_block(x, in_ch, c, t, stride, f'ir_{blk}')
                in_ch = c

        # 最后 1x1 到 1280
        with g.name_scope('conv_last_1x1'):
            x = pw_1x1(x, 1280, 'last_1x1')

        # 论文严格Head：GAP -> FC(1000)
        with g.name_scope('global_avg_pool'):
            x = globalAvgPool(x, dtype=INT2)  # [N, C]
        with g.name_scope('fc_logits'):
            x = fc(x, output_channels=1000, w_dtype=INT2, f_dtype=INT2, act='linear')

    return g


# ======== MobileNet-V2（INT8/INT4 交替，纯整型，严格DW + 严格Head） ========
def get_mobilenet_v2_int8_int4_alt():
    """
    MobileNetV2 (Sandler'18) ImageNet 224x224
    位宽策略：按阶段交替 INT8 / INT4，保证同一阶段内残差 add 前后 c_dtype 一致；
    - stem 用 INT8
    - stages 按 [INT4, INT8, INT4, INT8, INT4, INT8, INT4] 交替
    - 最后 1x1(1280)、GAP、FC(1000) 用 INT8
    配置 (t,c,n,s):
      (1,  16,1,1)
      (6,  24,2,2)
      (6,  32,3,2)
      (6,  64,4,2)
      (6,  96,3,1)
      (6, 160,3,2)
      (6, 320,1,1)
    """
    g = Graph('MobileNet-V2-INT8-INT4-ALT', dataset='ImageNet', log_level=logging.INFO)
    batch_size = 1
    INT8 = FixedPoint(8, 0)
    INT4 = FixedPoint(4, 0)

    # —— 基础算子（带权重/计算 dtype 显式参数）——
    def pw_1x1(x, out_ch, w_dt, c_dt, scope):
        with g.name_scope(scope):
            in_ch = x.shape[-1]
            w = get_tensor(shape=(out_ch, 1, 1, in_ch), name='weights', dtype=w_dt)
            b = get_tensor(shape=(out_ch,), name='biases', dtype=FixedPoint(32, 0))
            return conv2D(x, w, b, stride=(1,1,1,1), pad='SAME', dtype=c_dt, group=1)

    def dw_3x3_strict(x, stride, w_dt, c_dt, scope):
        with g.name_scope(scope):
            in_ch = x.shape[-1]
            w = get_tensor(shape=(in_ch, 3, 3, in_ch), name='weights', dtype=w_dt)
            b = get_tensor(shape=(in_ch,), name='biases', dtype=FixedPoint(32, 0))
            # 严格DW：group = in_ch
            return conv2D(x, w, b, stride=stride, pad='SAME', dtype=c_dt, group=in_ch)

    def ir_block(x, in_ch, out_ch, t, stride, w_dt, c_dt, scope):
        """Inverted Residual：PW-expand -> strict DW -> PW-project (+ residual)"""
        with g.name_scope(scope):
            y = pw_1x1(x, in_ch * t, w_dt, c_dt, 'expand_1x1')
            y = dw_3x3_strict(y, stride, w_dt, c_dt, 'dw_3x3')
            y = pw_1x1(y, out_ch, w_dt, c_dt, 'project_1x1')
            if stride == (1,1,1,1) and in_ch == out_ch:
                with g.name_scope('add'):
                    # x 与 y 的 dtype 保持一致（按“阶段”统一 c_dt）
                    y = add((x, y))
            return y

    with g.as_default():
        # 输入
        with g.name_scope('inputs'):
            x = get_tensor(shape=(batch_size,224,224,3), name='data', dtype=INT8, trainable=False)

        # stem 3x3 s2, 32 —— 指定 INT8
        with g.name_scope('stem'):
            x = conv(x, filters=32, kernel_size=3, pad='SAME',
                     stride=(1,2,2,1), c_dtype=INT8, w_dtype=INT8, act='linear')

        # 配置表 (t, c, n, s)
        settings = [
            (1,  16, 1, 1),  # stage 1
            (6,  24, 2, 2),  # stage 2
            (6,  32, 3, 2),  # stage 3
            (6,  64, 4, 2),  # stage 4
            (6,  96, 3, 1),  # stage 5
            (6, 160, 3, 2),  # stage 6
            (6, 320, 1, 1),  # stage 7
        ]

        # 按阶段交替 dtype：从 INT4 开始（因为 stem 已用 INT8）
        stage_dtypes = [INT4, INT8, INT4, INT8, INT4, INT8, INT4]

        in_ch = 32
        blk = 0
        for (stage_idx, (t, c, n, s)) in enumerate(settings):
            wdt = stage_dtypes[stage_idx]
            cdt = stage_dtypes[stage_idx]

            for i in range(n):
                blk += 1
                stride = (1, s, s, 1) if i == 0 else (1,1,1,1)
                x = ir_block(x, in_ch, c, t, stride, wdt, cdt, f'ir_{blk}')
                in_ch = c

        # Head：1x1 到 1280 —— 切回 INT8（末层 INT8）
        with g.name_scope('conv_last_1x1'):
            x = pw_1x1(x, 1280, INT8, INT8, 'last_1x1')

        # GAP + FC(1000) —— INT8
        with g.name_scope('global_avg_pool'):
            x = globalAvgPool(x, dtype=INT8)  # [N, C]
        with g.name_scope('fc_logits'):
            x = fc(x, output_channels=1000, w_dtype=INT8, f_dtype=INT8, act='linear')

    return g

def get_mobilenet_v2_FP32():
    """
    MobileNetV2 (Sandler'18) ImageNet 224x224，FP32）
    配置 (t,c,n,s):
      (1,  16,1,1)
      (6,  24,2,2)
      (6,  32,3,2)
      (6,  64,4,2)
      (6,  96,3,1)
      (6, 160,3,2)
      (6, 320,1,1)
      -> 1x1(1280) -> GAP -> FC(1000)
    """
    g = Graph('MobileNet-V2-FP32', dataset='ImageNet', log_level=logging.INFO)
    batch_size = 1

    def pw_1x1(x, out_ch, scope):
        with g.name_scope(scope):
            in_ch = x.shape[-1]
            w = get_tensor(shape=(out_ch, 1, 1, in_ch), name='weights', dtype=FQDtype.FP32)
            b = get_tensor(shape=(out_ch,), name='biases',
                           dtype=FQDtype.FP32)
            return conv2D(x, w, b, stride=(1,1,1,1), pad='SAME', dtype=FQDtype.FP32, group=1)

    def dw_3x3_strict(x, stride, scope):
        with g.name_scope(scope):
            in_ch = x.shape[-1]
            w = get_tensor(shape=(in_ch, 3, 3, in_ch), name='weights', dtype=FQDtype.FP32)
            b = get_tensor(shape=(in_ch,), name='biases',
                           dtype=FQDtype.FP32)
            return conv2D(x, w, b, stride=stride, pad='SAME', dtype=FQDtype.FP32, group=in_ch)

    def ir_block(x, in_ch, out_ch, t, stride, scope):
        """Inverted Residual：PW-expand -> strict DW -> PW-project (+ residual)"""
        with g.name_scope(scope):
            y = pw_1x1(x, in_ch * t, 'expand_1x1')
            y = dw_3x3_strict(y, stride, 'dw_3x3')
            y = pw_1x1(y, out_ch, 'project_1x1')
            if stride == (1,1,1,1) and in_ch == out_ch:
                with g.name_scope('add'):
                    y = add((x, y))
            return y

    with g.as_default():
        with g.name_scope('inputs'):
            x = get_tensor(shape=(batch_size,224,224,3), name='data', dtype=FQDtype.FP32, trainable=False)

        # stem 3x3 s2, 32
        with g.name_scope('stem'):
            x = conv(x, filters=32, kernel_size=3, pad='SAME',
                     stride=(1,2,2,1), c_dtype=FQDtype.FP32, w_dtype=FQDtype.FP32, act='linear')

        # 配置表 (t, c, n, s)
        settings = [
            (1,  16, 1, 1),
            (6,  24, 2, 2),
            (6,  32, 3, 2),
            (6,  64, 4, 2),
            (6,  96, 3, 1),
            (6, 160, 3, 2),
            (6, 320, 1, 1),
        ]

        in_ch = 32
        blk = 0
        for (t, c, n, s) in settings:
            for i in range(n):
                blk += 1
                stride = (1, s, s, 1) if i == 0 else (1,1,1,1)
                x = ir_block(x, in_ch, c, t, stride, f'ir_{blk}')
                in_ch = c

        # 最后 1x1 到 1280
        with g.name_scope('conv_last_1x1'):
            x = pw_1x1(x, 1280, 'last_1x1')

        # 论文严格Head：GAP -> FC(1000)
        with g.name_scope('global_avg_pool'):
            x = globalAvgPool(x, dtype=FQDtype.FP32)  # [N, C]
        with g.name_scope('fc_logits'):
            x = fc(x, output_channels=1000, w_dtype=INT8, f_dtype=FQDtype.FP32, act='linear')

    return g

def get_mobilenet_v2_84mixed():
    """
    MobileNetV2 (Sandler'18) ImageNet 224x224
    规则：同一阶段内相邻块交替 INT8 / INT4；首层与末层均为 INT8；严格 DW 与 Head；纯整型（frac_bits=0）
    配置 (t,c,n,s):
      (1,  16,1,1)
      (6,  24,2,2)
      (6,  32,3,2)
      (6,  64,4,2)
      (6,  96,3,1)
      (6, 160,3,2)
      (6, 320,1,1)
      -> 1x1(1280) -> GAP -> FC(1000)
    """
    g = Graph('MobileNet-V2-84Mixed', dataset='ImageNet', log_level=logging.INFO)
    batch_size = 1
    INT8 = FixedPoint(8, 0)
    INT4 = FixedPoint(4, 0)

    # —— 基础算子（显式指定 w/c dtype）——
    def pw_1x1(x, out_ch, w_dt, c_dt, scope):
        with g.name_scope(scope):
            in_ch = x.shape[-1]
            w = get_tensor(shape=(out_ch, 1, 1, in_ch), name='weights', dtype=w_dt)
            b = get_tensor(shape=(out_ch,), name='biases', dtype=FixedPoint(32, 0))
            return conv2D(x, w, b, stride=(1,1,1,1), pad='SAME', dtype=c_dt, group=1)

    def dw_3x3_strict(x, stride, w_dt, c_dt, scope):
        with g.name_scope(scope):
            in_ch = x.shape[-1]
            w = get_tensor(shape=(in_ch, 3, 3, in_ch), name='weights', dtype=w_dt)
            b = get_tensor(shape=(in_ch,), name='biases', dtype=FixedPoint(32, 0))
            return conv2D(x, w, b, stride=stride, pad='SAME', dtype=c_dt, group=in_ch)

    # dtype-bridge：将 skip 分支对齐到当前块 c_dtype
    def dtype_bridge(x, target_dt, scope):
        with g.name_scope(scope):
            in_ch = x.shape[-1]
            w = get_tensor(shape=(in_ch, 1, 1, in_ch), name='weights', dtype=target_dt)
            b = get_tensor(shape=(in_ch,), name='biases', dtype=FixedPoint(32, 0))
            return conv2D(x, w, b, stride=(1,1,1,1), pad='SAME', dtype=target_dt, group=1)

    def ir_block_mixed(x, in_ch, out_ch, t, stride, w_dt, c_dt, scope):
        """Inverted Residual：PW-expand -> strict DW -> PW-project (+ residual with dtype align)"""
        with g.name_scope(scope):
            y = pw_1x1(x, in_ch * t, w_dt, c_dt, 'expand_1x1')
            y = dw_3x3_strict(y, stride, w_dt, c_dt, 'dw_3x3')
            y = pw_1x1(y, out_ch, w_dt, c_dt, 'project_1x1')

            if stride == (1,1,1,1) and in_ch == out_ch:
                # 残差：若 x 的 dtype 与当前块 c_dt 不同，则做一次对齐
                if getattr(x, 'dtype', None) != c_dt:
                    x_aligned = dtype_bridge(x, c_dt, 'skip_align_1x1')
                else:
                    x_aligned = x
                with g.name_scope('add'):
                    y = add((x_aligned, y))
            return y

    # —— 主体网络 —— #
    with g.as_default():
        # 输入
        with g.name_scope('inputs'):
            x = get_tensor(shape=(batch_size,224,224,3), name='data', dtype=INT8, trainable=False)

        # stem：3x3 s2, 32 —— INT8
        with g.name_scope('stem'):
            x = conv(x, filters=32, kernel_size=3, pad='SAME',
                     stride=(1,2,2,1), c_dtype=INT8, w_dtype=INT8, act='linear')

        # 配置表 (t, c, n, s)
        settings = [
            (1,  16, 1, 1),  # stage 1
            (6,  24, 2, 2),  # stage 2
            (6,  32, 3, 2),  # stage 3
            (6,  64, 4, 2),  # stage 4
            (6,  96, 3, 1),  # stage 5
            (6, 160, 3, 2),  # stage 6
            (6, 320, 1, 1),  # stage 7
        ]

        in_ch = 32
        blk = 0
        for (t, c, n, s) in settings:
            for i in range(n):
                blk += 1
                # 同一阶段内交替：第 i 个块（从 0 开始）INT8 / INT4 交替
                use_int8 = (i % 2 == 0)
                wdt = INT8 if use_int8 else INT4
                cdt = INT8 if use_int8 else INT4

                stride_t = (1, s, s, 1) if i == 0 else (1,1,1,1)
                x = ir_block_mixed(x, in_ch, c, t, stride_t, wdt, cdt, f'ir_{blk}')
                in_ch = c

        # Head：1x1 到 1280 —— INT8
        with g.name_scope('conv_last_1x1'):
            x = pw_1x1(x, 1280, INT8, INT8, 'last_1x1')

        # GAP + FC(1000) —— INT8
        with g.name_scope('global_avg_pool'):
            x = globalAvgPool(x, dtype=INT8)  # [N, C]
        with g.name_scope('fc_logits'):
            x = fc(x, output_channels=1000, w_dtype=INT8, f_dtype=INT8, act='linear')

    return g


def get_mobilenet_v2_842mixed_int2heavy():
    """
    MobileNetV2 84/2 Mixed（INT2 多撒版）
    规则：
      - stem、Head（1x1→1280、GAP、FC）均为 INT8；
      - 同一 stage 内：按 block 索引 i（从 0 起）
          i % 3 == 0 → INT8
          i % 3 == 1 → INT4
          i % 3 == 2 → INT2   # 新增更激进的 INT2 撒法
      - 残差前用 dtype_bridge 对齐 skip 分支 dtype
    """
    g = Graph('MobileNet-V2-842Mixed-INT2Heavy', dataset='ImageNet', log_level=logging.INFO)
    batch_size = 1
    INT8 = FixedPoint(8, 0)
    INT4 = FixedPoint(4, 0)
    INT2 = FixedPoint(2, 0)

    def pw_1x1(x, out_ch, w_dt, c_dt, scope):
        with g.name_scope(scope):
            in_ch = x.shape[-1]
            w = get_tensor(shape=(out_ch, 1, 1, in_ch), name='weights', dtype=w_dt)
            b = get_tensor(shape=(out_ch,), name='biases', dtype=FixedPoint(32, 0))
            return conv2D(x, w, b, stride=(1,1,1,1), pad='SAME', dtype=c_dt, group=1)

    def dw_3x3_strict(x, stride, w_dt, c_dt, scope):
        with g.name_scope(scope):
            in_ch = x.shape[-1]
            w = get_tensor(shape=(in_ch, 3, 3, in_ch), name='weights', dtype=w_dt)
            b = get_tensor(shape=(in_ch,), name='biases', dtype=FixedPoint(32, 0))
            return conv2D(x, w, b, stride=stride, pad='SAME', dtype=c_dt, group=in_ch)

    def dtype_bridge(x, target_dt, scope):
        with g.name_scope(scope):
            in_ch = x.shape[-1]
            w = get_tensor(shape=(in_ch, 1, 1, in_ch), name='weights', dtype=target_dt)
            b = get_tensor(shape=(in_ch,), name='biases', dtype=FixedPoint(32, 0))
            return conv2D(x, w, b, stride=(1,1,1,1), pad='SAME', dtype=target_dt, group=1)

    def ir_block_mixed(x, in_ch, out_ch, t, stride, w_dt, c_dt, scope):
        with g.name_scope(scope):
            y = pw_1x1(x, in_ch * t, w_dt, c_dt, 'expand_1x1')
            y = dw_3x3_strict(y, stride, w_dt, c_dt, 'dw_3x3')
            y = pw_1x1(y, out_ch, w_dt, c_dt, 'project_1x1')

            if stride == (1,1,1,1) and in_ch == out_ch:
                x_aligned = x if getattr(x, 'dtype', None) == c_dt else dtype_bridge(x, c_dt, 'skip_align_1x1')
                with g.name_scope('add'):
                    y = add((x_aligned, y))
            return y

    with g.as_default():
        with g.name_scope('inputs'):
            x = get_tensor(shape=(batch_size,224,224,3), name='data', dtype=INT8, trainable=False)

        with g.name_scope('stem'):
            x = conv(x, filters=32, kernel_size=3, pad='SAME',
                     stride=(1,2,2,1), c_dtype=INT8, w_dtype=INT8, act='linear')

        settings = [
            (1,  16, 1, 1),  # stage 1
            (6,  24, 2, 2),  # stage 2
            (6,  32, 3, 2),  # stage 3
            (6,  64, 4, 2),  # stage 4
            (6,  96, 3, 1),  # stage 5
            (6, 160, 3, 2),  # stage 6
            (6, 320, 1, 1),  # stage 7
        ]

        in_ch = 32
        blk = 0
        for (t, c, n, s) in settings:
            for i in range(n):
                blk += 1
                # i%3: 0→INT8, 1→INT4, 2→INT2（更激进）
                if i % 3 == 0:
                    wdt = cdt = INT8
                elif i % 3 == 1:
                    wdt = cdt = INT4
                else:
                    # 建议如需更稳，可改为 W2/A4：wdt=INT2, cdt=INT4
                    wdt = cdt = INT2

                stride_t = (1, s, s, 1) if i == 0 else (1,1,1,1)
                x = ir_block_mixed(x, in_ch, c, t, stride_t, wdt, cdt, f'ir_{blk}')
                in_ch = c

        with g.name_scope('conv_last_1x1'):
            x = pw_1x1(x, 1280, INT8, INT8, 'last_1x1')

        with g.name_scope('global_avg_pool'):
            x = globalAvgPool(x, dtype=INT8)
        with g.name_scope('fc_logits'):
            x = fc(x, output_channels=1000, w_dtype=INT8, f_dtype=INT8, act='linear')

    return g



# ========= 基准网络清单（仅保留 RESNET-18 + 新增 MOBILENET-V2） =========
benchlist = ['cifar-10-resnet20_INT8',
    'RESNET-18', 'MOBILENET-V1', 'MOBILENET-V2','RESNET-18_INT8', 'MOBILENET-V2-LayerMixed']

def get_bench_nn(bench_name):
    if bench_name == 'RESNET-18':
        return get_resnet_18_twn()            # get_resnet_18_twn
    elif bench_name == 'MOBILENET-V1':
        return get_mobilenet_v1_int8()
    elif bench_name == 'MOBILENET-V2_INT8':
        return get_mobilenet_v2_int8()
    elif bench_name == 'MOBILENET-V2_INT4':
        return get_mobilenet_v2_int4()
    elif bench_name == 'MOBILENET-V2_INT2':
        return get_mobilenet_v2_int2()
    elif bench_name == 'RESNET-18_INT8':   # <- 新增分支
        return get_resnet_18_int8()
    elif bench_name == 'RESNET-18_INT4':   # <- 新增分支
        return get_resnet_18_int4()
    elif bench_name == 'RESNET-18_INT2':   # <- 新增分支
        return get_resnet_18_int2()
    elif bench_name == 'MOBILENET-V2-BlockMixed':   # <- 新增分支
        return get_mobilenet_v2_int8_int4_alt()
    elif bench_name == 'MOBILENET-V2-LayerMixed':   # <- 新增分支    MOBILENET-V2-LayerMixed
        return get_mobilenet_v2_84mixed()
    elif bench_name == 'MOBILENET-V2-842Mixed':   # <- 新增分支    MOBILENET-V2-LayerMixed
        return get_mobilenet_v2_842mixed_int2heavy()
    elif bench_name == 'RESNET-18-84Mixed':   # <- 新增分支
        return get_resnet_18_int8_int4_alt()
    elif bench_name == 'RESNET-18-42Mixed':   # <- 新增分支    MOBILENET-V2-LayerMixed
        return get_resnet_18_int4_int2_alt()
    elif bench_name == 'RESNET-18-842Mixed':   # <- 新增分支    MOBILENET-V2-LayerMixed
        return get_resnet_18_int8_int4_int2_alt()
    elif bench_name in ('cifar-10-resnet20_INT8', 'CIFAR10-RESNET20_INT8'):
        return get_cifar10_resnet20_INT8()
    elif bench_name in ('cifar-100-resnet20_INT8', 'CIFAR100-RESNET20_INT8'):
        return get_cifar100_resnet20_INT8()

    else:
        raise ValueError(f'Unknown bench: {bench_name}')

# ========= ResNet-20 =========


def get_cifar10_resnet20_INT8():
    """
    ResNet-20_INT8 (CIFAR-10)
    - 输入: 32x32x3
    - 结构: 3 stages × 3 basic blocks（每块2个3x3 conv）
    - 下采样: 每个新 stage 的第1块 stride=2，并用1x1投影做shortcut
    - 权重/激活: INT8；bias: FixedPoint(32,0)
    """
    g = Graph('ResNet-20-CIFAR10-INT8', dataset='CIFAR10', log_level=logging.INFO)
    batch_size = 1

    with g.as_default():
        # inputs
        with g.name_scope('inputs'):
            x = get_tensor(shape=(batch_size, 32, 32, 3), name='data', dtype=INT8, trainable=False)

        # stem
        with g.name_scope('stem'):
            with g.name_scope('conv'):
                x = conv(x, filters=16, kernel_size=3, pad='SAME', stride=(1,1,1,1), c_dtype=INT8, w_dtype=INT8)

        # -------- Stage 1: C=16, stride=1 --------
        C = 16
        with g.name_scope('stage1'):
            for b in range(1, 4):
                with g.name_scope(f'block{b}'):
                    identity = x
                    with g.name_scope('conv_a'):
                        y = conv(x, filters=C, kernel_size=3, pad='SAME', stride=(1,1,1,1), c_dtype=INT8, w_dtype=INT8)
                    with g.name_scope('conv_b'):
                        y = conv(y, filters=C, kernel_size=3, pad='SAME', stride=(1,1,1,1), c_dtype=INT8, w_dtype=INT8)
                    with g.name_scope('add'):
                        x = add((identity, y))

        # -------- Stage 2: C=32, first block stride=2 --------
        C = 32
        with g.name_scope('stage2'):
            for b in range(1, 4):
                with g.name_scope(f'block{b}'):
                    stride = (1,2,2,1) if b == 1 else (1,1,1,1)
                    with g.name_scope('conv_a'):
                        y = conv(x, filters=C, kernel_size=3, pad='SAME', stride=stride, c_dtype=INT8, w_dtype=INT8)
                    with g.name_scope('conv_b'):
                        y = conv(y, filters=C, kernel_size=3, pad='SAME', stride=(1,1,1,1), c_dtype=INT8, w_dtype=INT8)
                    if b == 1:
                        with g.name_scope('proj'):
                            identity = conv(x, filters=C, kernel_size=1, pad='SAME', stride=stride, c_dtype=INT8, w_dtype=INT8)
                    else:
                        identity = x
                    with g.name_scope('add'):
                        x = add((identity, y))

        # -------- Stage 3: C=64, first block stride=2 --------
        C = 64
        with g.name_scope('stage3'):
            for b in range(1, 4):
                with g.name_scope(f'block{b}'):
                    stride = (1,2,2,1) if b == 1 else (1,1,1,1)
                    with g.name_scope('conv_a'):
                        y = conv(x, filters=C, kernel_size=3, pad='SAME', stride=stride, c_dtype=INT8, w_dtype=INT8)
                    with g.name_scope('conv_b'):
                        y = conv(y, filters=C, kernel_size=3, pad='SAME', stride=(1,1,1,1), c_dtype=INT8, w_dtype=INT8)
                    if b == 1:
                        with g.name_scope('proj'):
                            identity = conv(x, filters=C, kernel_size=1, pad='SAME', stride=stride, c_dtype=INT8, w_dtype=INT8)
                    else:
                        identity = x
                    with g.name_scope('add'):
                        x = add((identity, y))

        # 分类头
        with g.name_scope('head'):
            gap = globalAvgPool(x, dtype=INT8)
            logits = x = fc(x, output_channels=10, w_dtype=INT8, f_dtype=INT8, act='linear')

    return g


def get_cifar100_resnet20_INT8():
    """
    ResNet-20_INT8 (CIFAR-100)
    - 输入: 32x32x3
    - 结构: 3 stages × 3 basic blocks（每块2个3x3 conv）
    - 下采样: 每个新 stage 的第1块 stride=2，并用1x1投影做shortcut
    - 权重/激活: INT8；bias: FixedPoint(32,0)（视框架实现）
    """
    g = Graph('ResNet-20-CIFAR100-INT8', dataset='CIFAR100', log_level=logging.INFO)
    batch_size = 1

    with g.as_default():
        # inputs
        with g.name_scope('inputs'):
            x = get_tensor(shape=(batch_size, 32, 32, 3), name='data', dtype=INT8, trainable=False)

        # stem
        with g.name_scope('stem'):
            with g.name_scope('conv'):
                x = conv(x, filters=16, kernel_size=3, pad='SAME',
                         stride=(1,1,1,1), c_dtype=INT8, w_dtype=INT8)

        # -------- Stage 1: C=16, stride=1 --------
        C = 16
        with g.name_scope('stage1'):
            for b in range(1, 4):
                with g.name_scope(f'block{b}'):
                    identity = x
                    with g.name_scope('conv_a'):
                        y = conv(x, filters=C, kernel_size=3, pad='SAME',
                                 stride=(1,1,1,1), c_dtype=INT8, w_dtype=INT8)
                    with g.name_scope('conv_b'):
                        y = conv(y, filters=C, kernel_size=3, pad='SAME',
                                 stride=(1,1,1,1), c_dtype=INT8, w_dtype=INT8)
                    with g.name_scope('add'):
                        x = add((identity, y))

        # -------- Stage 2: C=32, first block stride=2 --------
        C = 32
        with g.name_scope('stage2'):
            for b in range(1, 4):
                with g.name_scope(f'block{b}'):
                    stride = (1,2,2,1) if b == 1 else (1,1,1,1)
                    with g.name_scope('conv_a'):
                        y = conv(x, filters=C, kernel_size=3, pad='SAME',
                                 stride=stride, c_dtype=INT8, w_dtype=INT8)
                    with g.name_scope('conv_b'):
                        y = conv(y, filters=C, kernel_size=3, pad='SAME',
                                 stride=(1,1,1,1), c_dtype=INT8, w_dtype=INT8)
                    if b == 1:
                        with g.name_scope('proj'):
                            identity = conv(x, filters=C, kernel_size=1, pad='SAME',
                                            stride=stride, c_dtype=INT8, w_dtype=INT8)
                    else:
                        identity = x
                    with g.name_scope('add'):
                        x = add((identity, y))

        # -------- Stage 3: C=64, first block stride=2 --------
        C = 64
        with g.name_scope('stage3'):
            for b in range(1, 4):
                with g.name_scope(f'block{b}'):
                    stride = (1,2,2,1) if b == 1 else (1,1,1,1)
                    with g.name_scope('conv_a'):
                        y = conv(x, filters=C, kernel_size=3, pad='SAME',
                                 stride=stride, c_dtype=INT8, w_dtype=INT8)
                    with g.name_scope('conv_b'):
                        y = conv(y, filters=C, kernel_size=3, pad='SAME',
                                 stride=(1,1,1,1), c_dtype=INT8, w_dtype=INT8)
                    if b == 1:
                        with g.name_scope('proj'):
                            identity = conv(x, filters=C, kernel_size=1, pad='SAME',
                                            stride=stride, c_dtype=INT8, w_dtype=INT8)
                    else:
                        identity = x
                    with g.name_scope('add'):
                        x = add((identity, y))

        # 分类头（GAP -> FC(100)）
        with g.name_scope('head'):
            gap = globalAvgPool(x, dtype=INT8)           # [N, C]
            logits = fc(gap, output_channels=100,        # CIFAR-100
                        w_dtype=INT8, f_dtype=INT8, act='linear')

    return g



# ========= ResNet-18（保留原实现） =========
def get_resnet_18_twn():
    g = Graph('ResNet-18-TWN', dataset='ImageNet', log_level=logging.INFO)
    batch_size = 1
    with g.as_default():
        with g.name_scope('inputs'):
            i = get_tensor(shape=(batch_size,224,224,3), name='data',
                           dtype=FQDtype.FXP8, trainable=False)

        with g.name_scope('conv1_a'):
            conv1_a = conv(i, filters=64, kernel_size=7, pad='SAME',
                           stride=(1,2,2,1),
                           c_dtype=FQDtype.FXP4, w_dtype=FQDtype.FXP8)
        with g.name_scope('pool1_a'):
            pool1_a = maxPool(conv1_a, pooling_kernel=(1,2,2,1),
                              stride=(1,2,2,1), pad='VALID')

        with g.name_scope('module2'):
            for ii in range(1, 3):
                prev = pool1_a if ii == 1 else conv2_b
                with g.name_scope(f'conv2_{ii}_a'):
                    conv2_a = conv(prev, filters=64, kernel_size=1, pad='SAME',
                                   c_dtype=FQDtype.FXP4, w_dtype=FQDtype.FXP4)
                with g.name_scope(f'conv2_{ii}_b'):
                    conv2_b = conv(conv2_a, filters=64, kernel_size=3, pad='SAME',
                                   c_dtype=FQDtype.FXP4, w_dtype=FQDtype.FXP4)
        with g.name_scope('add2'):
            add2 = add((conv2_a, conv2_b))

        with g.name_scope('module3'):
            for ii in range(1, 3):
                prev  = add2 if ii == 1 else conv3_b
                stride = (1,2,2,1) if ii == 1 else (1,1,1,1)
                with g.name_scope(f'conv3_{ii}_a'):
                    conv3_a = conv(prev, filters=128, kernel_size=1, pad='SAME',
                                   stride=stride,
                                   c_dtype=FQDtype.FXP4, w_dtype=FQDtype.FXP4)
                with g.name_scope(f'conv3_{ii}_b'):
                    conv3_b = conv(conv3_a, filters=128, kernel_size=3, pad='SAME',
                                   c_dtype=FQDtype.FXP4, w_dtype=FQDtype.FXP4)
        with g.name_scope('add3'):
            add3 = add((conv3_a, conv3_b))

        with g.name_scope('module4'):
            for ii in range(1, 3):
                prev  = add3 if ii == 1 else conv4_b
                stride = (1,2,2,1) if ii == 1 else (1,1,1,1)
                with g.name_scope(f'conv4_{ii}_a'):
                    conv4_a = conv(prev, filters=256, kernel_size=1, pad='SAME',
                                   stride=stride,
                                   c_dtype=FQDtype.FXP4, w_dtype=FQDtype.FXP4)
                with g.name_scope(f'conv4_{ii}_b'):
                    conv4_b = conv(conv4_a, filters=256, kernel_size=3, pad='SAME',
                                   c_dtype=FQDtype.FXP4, w_dtype=FQDtype.FXP4)
        with g.name_scope('add4'):
            add4 = add((conv4_a, conv4_b))

        with g.name_scope('module5'):
            for ii in range(1, 3):
                prev  = add4 if ii == 1 else conv5_b
                stride = (1,2,2,1) if ii == 1 else (1,1,1,1)
                with g.name_scope(f'conv5_{ii}_a'):
                    conv5_a = conv(prev, filters=512, kernel_size=1, pad='SAME',
                                   stride=stride,
                                   c_dtype=FQDtype.FXP4, w_dtype=FQDtype.FXP4)
                with g.name_scope(f'conv5_{ii}_b'):
                    conv5_b = conv(conv5_a, filters=512, kernel_size=3, pad='SAME',
                                   c_dtype=FQDtype.FXP4, w_dtype=FQDtype.FXP4)
    return g


def get_resnet_18_twn__():
    g = Graph('ResNet-18-TWN', dataset='ImageNet', log_level=logging.INFO)
    batch_size = 1
    with g.as_default():
        with g.name_scope('inputs'):
            i = get_tensor(shape=(batch_size,224,224,3), name='data',
                           dtype=FQDtype.FP32, trainable=False)

        with g.name_scope('conv1_a'):
            conv1_a = conv(i, filters=64, kernel_size=7, pad='SAME',
                           stride=(1,2,2,1),
                           c_dtype=FQDtype.FP32, w_dtype=FQDtype.FP32)
        with g.name_scope('pool1_a'):
            pool1_a = maxPool(conv1_a, pooling_kernel=(1,2,2,1),
                              stride=(1,2,2,1), pad='VALID')

        with g.name_scope('module2'):
            for ii in range(1, 3):
                prev = pool1_a if ii == 1 else conv2_b
                with g.name_scope(f'conv2_{ii}_a'):
                    conv2_a = conv(prev, filters=64, kernel_size=1, pad='SAME',
                                   c_dtype=FQDtype.FP32, w_dtype=FQDtype.FP32)
                with g.name_scope(f'conv2_{ii}_b'):
                    conv2_b = conv(conv2_a, filters=64, kernel_size=3, pad='SAME',
                                   c_dtype=FQDtype.FP32, w_dtype=FQDtype.FP32)
        with g.name_scope('add2'):
            add2 = add((conv2_a, conv2_b))

        with g.name_scope('module3'):
            for ii in range(1, 3):
                prev  = add2 if ii == 1 else conv3_b
                stride = (1,2,2,1) if ii == 1 else (1,1,1,1)
                with g.name_scope(f'conv3_{ii}_a'):
                    conv3_a = conv(prev, filters=128, kernel_size=1, pad='SAME',
                                   stride=stride,
                                   c_dtype=FQDtype.FP32, w_dtype=FQDtype.FP32)
                with g.name_scope(f'conv3_{ii}_b'):
                    conv3_b = conv(conv3_a, filters=128, kernel_size=3, pad='SAME',
                                   c_dtype=FQDtype.FP32, w_dtype=FQDtype.FP32)
        with g.name_scope('add3'):
            add3 = add((conv3_a, conv3_b))

        with g.name_scope('module4'):
            for ii in range(1, 3):
                prev  = add3 if ii == 1 else conv4_b
                stride = (1,2,2,1) if ii == 1 else (1,1,1,1)
                with g.name_scope(f'conv4_{ii}_a'):
                    conv4_a = conv(prev, filters=256, kernel_size=1, pad='SAME',
                                   stride=stride,
                                   c_dtype=FQDtype.FP32, w_dtype=FQDtype.FP32)
                with g.name_scope(f'conv4_{ii}_b'):
                    conv4_b = conv(conv4_a, filters=256, kernel_size=3, pad='SAME',
                                   c_dtype=FQDtype.FP32, w_dtype=FQDtype.FP32)
        with g.name_scope('add4'):
            add4 = add((conv4_a, conv4_b))

        with g.name_scope('module5'):
            for ii in range(1, 3):
                prev  = add4 if ii == 1 else conv5_b
                stride = (1,2,2,1) if ii == 1 else (1,1,1,1)
                with g.name_scope(f'conv5_{ii}_a'):
                    conv5_a = conv(prev, filters=512, kernel_size=1, pad='SAME',
                                   stride=stride,
                                   c_dtype=FQDtype.FP32, w_dtype=FQDtype.FP32)
                with g.name_scope(f'conv5_{ii}_b'):
                    conv5_b = conv(conv5_a, filters=512, kernel_size=3, pad='SAME',
                                   c_dtype=FQDtype.FP32, w_dtype=FQDtype.FP32)
    return g

def get_resnet_18_int8():
    """
    ResNet-18_INT8
    - 权重/激活：FixedPoint(8,0) 纯整型
    - bias：FixedPoint(32, w_frac + a_frac)；此处 a_frac=w_frac=0 → FixedPoint(32,0)
    """
    g = Graph('ResNet-18-INT8', dataset='ImageNet', log_level=logging.INFO)
    batch_size = 1

    with g.as_default():
        with g.name_scope('inputs'):
            i = get_tensor(shape=(batch_size,224,224,3), name='data', dtype=INT8, trainable=False)

        with g.name_scope('conv1_a'):
            conv1_a = conv(i, filters=64, kernel_size=7, pad='SAME', stride=(1,2,2,1),
                           c_dtype=INT8, w_dtype=INT8)
        with g.name_scope('pool1_a'):
            pool1_a = maxPool(conv1_a, pooling_kernel=(1,2,2,1), stride=(1,2,2,1), pad='VALID')

        with g.name_scope('module2'):
            for ii in range(1, 3):
                prev = pool1_a if ii == 1 else conv2_b
                with g.name_scope(f'conv2_{ii}_a'):
                    conv2_a = conv(prev, filters=64, kernel_size=1, pad='SAME',
                                   c_dtype=INT8, w_dtype=INT8)
                with g.name_scope(f'conv2_{ii}_b'):
                    conv2_b = conv(conv2_a, filters=64, kernel_size=3, pad='SAME',
                                   c_dtype=INT8, w_dtype=INT8)
        with g.name_scope('add2'):
            add2 = add((conv2_a, conv2_b))

        with g.name_scope('module3'):
            for ii in range(1, 3):
                if ii == 1:
                    prev = add2
                    stride = (1,2,2,1)
                else:
                    prev = conv3_b
                    stride = (1,1,1,1)
                with g.name_scope(f'conv3_{ii}_a'):
                    conv3_a = conv(prev, filters=128, kernel_size=1, pad='SAME', stride=stride,
                                   c_dtype=INT8, w_dtype=INT8)
                with g.name_scope(f'conv3_{ii}_b'):
                    conv3_b = conv(conv3_a, filters=128, kernel_size=3, pad='SAME',
                                   c_dtype=INT8, w_dtype=INT8)
        with g.name_scope('add3'):
            add3 = add((conv3_a, conv3_b))

        with g.name_scope('module4'):
            for ii in range(1, 3):
                if ii == 1:
                    prev = add3
                    stride = (1,2,2,1)
                else:
                    prev = conv4_b
                    stride = (1,1,1,1)
                with g.name_scope(f'conv4_{ii}_a'):
                    conv4_a = conv(prev, filters=256, kernel_size=1, pad='SAME', stride=stride,
                                   c_dtype=INT8, w_dtype=INT8)
                with g.name_scope(f'conv4_{ii}_b'):
                    conv4_b = conv(conv4_a, filters=256, kernel_size=3, pad='SAME',
                                   c_dtype=INT8, w_dtype=INT8)
        with g.name_scope('add4'):
            add4 = add((conv4_a, conv4_b))

        with g.name_scope('module5'):
            for ii in range(1, 3):
                if ii == 1:
                    prev = add4
                    stride = (1,2,2,1)
                else:
                    prev = conv5_b
                    stride = (1,1,1,1)
                with g.name_scope(f'conv5_{ii}_a'):
                    conv5_a = conv(prev, filters=512, kernel_size=1, pad='SAME', stride=stride,
                                   c_dtype=INT8, w_dtype=INT8)
                with g.name_scope(f'conv5_{ii}_b'):
                    conv5_b = conv(conv5_a, filters=512, kernel_size=3, pad='SAME',
                                   c_dtype=INT8, w_dtype=INT8)
    return g


def get_resnet_18_int4():
    """
    ResNet-18_INT4
    - 权重/激活：FixedPoint(4,0) 纯整型
    - bias：FixedPoint(32,0)
    """
    g = Graph('ResNet-18-INT4', dataset='ImageNet', log_level=logging.INFO)
    batch_size = 1
    INT4 = FixedPoint(4, 0)

    with g.as_default():
        with g.name_scope('inputs'):
            i = get_tensor(shape=(batch_size,224,224,3), name='data', dtype=INT4, trainable=False)

        with g.name_scope('conv1_a'):
            conv1_a = conv(i, filters=64, kernel_size=7, pad='SAME', stride=(1,2,2,1),
                           c_dtype=INT4, w_dtype=INT4)
        with g.name_scope('pool1_a'):
            pool1_a = maxPool(conv1_a, pooling_kernel=(1,2,2,1), stride=(1,2,2,1), pad='VALID')

        with g.name_scope('module2'):
            for ii in range(1, 3):
                prev = pool1_a if ii == 1 else conv2_b
                with g.name_scope(f'conv2_{ii}_a'):
                    conv2_a = conv(prev, filters=64, kernel_size=1, pad='SAME',
                                   c_dtype=INT4, w_dtype=INT4)
                with g.name_scope(f'conv2_{ii}_b'):
                    conv2_b = conv(conv2_a, filters=64, kernel_size=3, pad='SAME',
                                   c_dtype=INT4, w_dtype=INT4)
        with g.name_scope('add2'):
            add2 = add((conv2_a, conv2_b))

        with g.name_scope('module3'):
            for ii in range(1, 3):
                if ii == 1:
                    prev = add2
                    stride = (1,2,2,1)
                else:
                    prev = conv3_b
                    stride = (1,1,1,1)
                with g.name_scope(f'conv3_{ii}_a'):
                    conv3_a = conv(prev, filters=128, kernel_size=1, pad='SAME', stride=stride,
                                   c_dtype=INT4, w_dtype=INT4)
                with g.name_scope(f'conv3_{ii}_b'):
                    conv3_b = conv(conv3_a, filters=128, kernel_size=3, pad='SAME',
                                   c_dtype=INT4, w_dtype=INT4)
        with g.name_scope('add3'):
            add3 = add((conv3_a, conv3_b))

        with g.name_scope('module4'):
            for ii in range(1, 3):
                if ii == 1:
                    prev = add3
                    stride = (1,2,2,1)
                else:
                    prev = conv4_b
                    stride = (1,1,1,1)
                with g.name_scope(f'conv4_{ii}_a'):
                    conv4_a = conv(prev, filters=256, kernel_size=1, pad='SAME', stride=stride,
                                   c_dtype=INT4, w_dtype=INT4)
                with g.name_scope(f'conv4_{ii}_b'):
                    conv4_b = conv(conv4_a, filters=256, kernel_size=3, pad='SAME',
                                   c_dtype=INT4, w_dtype=INT4)
        with g.name_scope('add4'):
            add4 = add((conv4_a, conv4_b))

        with g.name_scope('module5'):
            for ii in range(1, 3):
                if ii == 1:
                    prev = add4
                    stride = (1,2,2,1)
                else:
                    prev = conv5_b
                    stride = (1,1,1,1)
                with g.name_scope(f'conv5_{ii}_a'):
                    conv5_a = conv(prev, filters=512, kernel_size=1, pad='SAME', stride=stride,
                                   c_dtype=INT4, w_dtype=INT4)
                with g.name_scope(f'conv5_{ii}_b'):
                    conv5_b = conv(conv5_a, filters=512, kernel_size=3, pad='SAME',
                                   c_dtype=INT4, w_dtype=INT4)
    return g


def get_resnet_18_int2():
    """
    ResNet-18_INT2
    - 权重/激活：FixedPoint(2,0) 纯整型
    - bias：FixedPoint(32,0)
    """
    g = Graph('ResNet-18-INT2', dataset='ImageNet', log_level=logging.INFO)
    batch_size = 1
    INT2 = FixedPoint(2, 0)

    with g.as_default():
        with g.name_scope('inputs'):
            i = get_tensor(shape=(batch_size,224,224,3), name='data', dtype=INT2, trainable=False)

        with g.name_scope('conv1_a'):
            conv1_a = conv(i, filters=64, kernel_size=7, pad='SAME', stride=(1,2,2,1),
                           c_dtype=INT2, w_dtype=INT2)
        with g.name_scope('pool1_a'):
            pool1_a = maxPool(conv1_a, pooling_kernel=(1,2,2,1), stride=(1,2,2,1), pad='VALID')

        with g.name_scope('module2'):
            for ii in range(1, 3):
                prev = pool1_a if ii == 1 else conv2_b
                with g.name_scope(f'conv2_{ii}_a'):
                    conv2_a = conv(prev, filters=64, kernel_size=1, pad='SAME',
                                   c_dtype=INT2, w_dtype=INT2)
                with g.name_scope(f'conv2_{ii}_b'):
                    conv2_b = conv(conv2_a, filters=64, kernel_size=3, pad='SAME',
                                   c_dtype=INT2, w_dtype=INT2)
        with g.name_scope('add2'):
            add2 = add((conv2_a, conv2_b))

        with g.name_scope('module3'):
            for ii in range(1, 3):
                if ii == 1:
                    prev = add2
                    stride = (1,2,2,1)
                else:
                    prev = conv3_b
                    stride = (1,1,1,1)
                with g.name_scope(f'conv3_{ii}_a'):
                    conv3_a = conv(prev, filters=128, kernel_size=1, pad='SAME', stride=stride,
                                   c_dtype=INT2, w_dtype=INT2)
                with g.name_scope(f'conv3_{ii}_b'):
                    conv3_b = conv(conv3_a, filters=128, kernel_size=3, pad='SAME',
                                   c_dtype=INT2, w_dtype=INT2)
        with g.name_scope('add3'):
            add3 = add((conv3_a, conv3_b))

        with g.name_scope('module4'):
            for ii in range(1, 3):
                if ii == 1:
                    prev = add3
                    stride = (1,2,2,1)
                else:
                    prev = conv4_b
                    stride = (1,1,1,1)
                with g.name_scope(f'conv4_{ii}_a'):
                    conv4_a = conv(prev, filters=256, kernel_size=1, pad='SAME', stride=stride,
                                   c_dtype=INT2, w_dtype=INT2)
                with g.name_scope(f'conv4_{ii}_b'):
                    conv4_b = conv(conv4_a, filters=256, kernel_size=3, pad='SAME',
                                   c_dtype=INT2, w_dtype=INT2)
        with g.name_scope('add4'):
            add4 = add((conv4_a, conv4_b))

        with g.name_scope('module5'):
            for ii in range(1, 3):
                if ii == 1:
                    prev = add4
                    stride = (1,2,2,1)
                else:
                    prev = conv5_b
                    stride = (1,1,1,1)
                with g.name_scope(f'conv5_{ii}_a'):
                    conv5_a = conv(prev, filters=512, kernel_size=1, pad='SAME', stride=stride,
                                   c_dtype=INT2, w_dtype=INT2)
                with g.name_scope(f'conv5_{ii}_b'):
                    conv5_b = conv(conv5_a, filters=512, kernel_size=3, pad='SAME',
                                   c_dtype=INT2, w_dtype=INT2)
    return g



def get_resnet_18_int8_int4_alt():
    """
    ResNet-18_INT8_INT4_Alt
    层间交替：INT8 / INT4 / INT8 / INT4 ...
    """
    g = Graph('ResNet-18-INT8-INT4-ALT', dataset='ImageNet', log_level=logging.INFO)
    batch_size = 1
    INT8 = FixedPoint(8, 0)
    INT4 = FixedPoint(4, 0)
    bit_cfg = [INT8, INT4]  # 交替序列

    with g.as_default():
        with g.name_scope('inputs'):
            i = get_tensor(shape=(batch_size,224,224,3), name='data', dtype=INT8, trainable=False)

        # 首层用 INT8
        with g.name_scope('conv1_a'):
            conv1_a = conv(i, filters=64, kernel_size=7, pad='SAME', stride=(1,2,2,1),
                           c_dtype=INT8, w_dtype=INT8)
        with g.name_scope('pool1_a'):
            pool1_a = maxPool(conv1_a, pooling_kernel=(1,2,2,1), stride=(1,2,2,1), pad='VALID')

        prev = pool1_a
        modules = [(64, 'module2'), (128, 'module3'), (256, 'module4'), (512, 'module5')]
        layer_id = 0
        for filters, name in modules:
            for ii in range(1, 3):
                bit = bit_cfg[layer_id % 2]
                stride = (1,2,2,1) if (ii == 1 and filters != 64) else (1,1,1,1)
                with g.name_scope(f'{name}_conv{ii}_a'):
                    conv_a = conv(prev, filters=filters, kernel_size=1, pad='SAME', stride=stride,
                                  c_dtype=bit, w_dtype=bit)
                with g.name_scope(f'{name}_conv{ii}_b'):
                    conv_b = conv(conv_a, filters=filters, kernel_size=3, pad='SAME',
                                  c_dtype=bit, w_dtype=bit)
                prev = conv_b
                layer_id += 1
            with g.name_scope(f'{name}_add'):
                prev = add((conv_a, conv_b))
    return g


def get_resnet_18_int4_int2_alt():
    """
    ResNet-18_INT4_INT2_Alt
    层间交替：INT4 / INT2 / INT4 / INT2 ...
    """
    g = Graph('ResNet-18-INT4-INT2-ALT', dataset='ImageNet', log_level=logging.INFO)
    batch_size = 1
    INT4 = FixedPoint(4, 0)
    INT2 = FixedPoint(2, 0)
    bit_cfg = [INT4, INT2]

    with g.as_default():
        with g.name_scope('inputs'):
            i = get_tensor(shape=(batch_size,224,224,3), name='data', dtype=INT4, trainable=False)

        with g.name_scope('conv1_a'):
            conv1_a = conv(i, filters=64, kernel_size=7, pad='SAME', stride=(1,2,2,1),
                           c_dtype=INT4, w_dtype=INT4)
        with g.name_scope('pool1_a'):
            pool1_a = maxPool(conv1_a, pooling_kernel=(1,2,2,1), stride=(1,2,2,1), pad='VALID')

        prev = pool1_a
        modules = [(64, 'module2'), (128, 'module3'), (256, 'module4'), (512, 'module5')]
        layer_id = 0
        for filters, name in modules:
            for ii in range(1, 3):
                bit = bit_cfg[layer_id % 2]
                stride = (1,2,2,1) if (ii == 1 and filters != 64) else (1,1,1,1)
                with g.name_scope(f'{name}_conv{ii}_a'):
                    conv_a = conv(prev, filters=filters, kernel_size=1, pad='SAME', stride=stride,
                                  c_dtype=bit, w_dtype=bit)
                with g.name_scope(f'{name}_conv{ii}_b'):
                    conv_b = conv(conv_a, filters=filters, kernel_size=3, pad='SAME',
                                  c_dtype=bit, w_dtype=bit)
                prev = conv_b
                layer_id += 1
            with g.name_scope(f'{name}_add'):
                prev = add((conv_a, conv_b))
    return g


def get_resnet_18_int8_int4_int2_alt():
    """
    ResNet-18_INT8_INT4_INT2_Alt
    层间交替：INT8 / INT4 / INT2 / INT8 / INT4 / INT2 ...
    """
    g = Graph('ResNet-18-INT8-INT4-INT2-ALT', dataset='ImageNet', log_level=logging.INFO)
    batch_size = 1
    INT8 = FixedPoint(8, 0)
    INT4 = FixedPoint(4, 0)
    INT2 = FixedPoint(2, 0)
    bit_cfg = [INT8, INT4, INT2]

    with g.as_default():
        with g.name_scope('inputs'):
            i = get_tensor(shape=(batch_size,224,224,3), name='data', dtype=INT8, trainable=False)

        with g.name_scope('conv1_a'):
            conv1_a = conv(i, filters=64, kernel_size=7, pad='SAME', stride=(1,2,2,1),
                           c_dtype=INT8, w_dtype=INT8)
        with g.name_scope('pool1_a'):
            pool1_a = maxPool(conv1_a, pooling_kernel=(1,2,2,1), stride=(1,2,2,1), pad='VALID')

        prev = pool1_a
        modules = [(64, 'module2'), (128, 'module3'), (256, 'module4'), (512, 'module5')]
        layer_id = 0
        for filters, name in modules:
            for ii in range(1, 3):
                bit = bit_cfg[layer_id % 3]
                stride = (1,2,2,1) if (ii == 1 and filters != 64) else (1,1,1,1)
                with g.name_scope(f'{name}_conv{ii}_a'):
                    conv_a = conv(prev, filters=filters, kernel_size=1, pad='SAME', stride=stride,
                                  c_dtype=bit, w_dtype=bit)
                with g.name_scope(f'{name}_conv{ii}_b'):
                    conv_b = conv(conv_a, filters=filters, kernel_size=3, pad='SAME',
                                  c_dtype=bit, w_dtype=bit)
                prev = conv_b
                layer_id += 1
            with g.name_scope(f'{name}_add'):
                prev = add((conv_a, conv_b))
    return g





# ========= 新增：MobileNet-V2（INT8 纯整型） =========
# 说明：所有 c_dtype / w_dtype 使用 FixedPoint(8, 0)
INT8 = FixedPoint(8, 0)

def inverted_residual(x, in_ch, out_ch, stride, expand_ratio, scope_prefix):
    """MobileNetV2 的 IR 模块（depthwise 用常规 3x3 卷积近似）"""
    mid_ch = in_ch * expand_ratio

    # 1) 扩张 1x1
    with get_default_graph().name_scope(f'{scope_prefix}_expand_1x1'):
        y = conv(x, filters=mid_ch, kernel_size=1, pad='SAME',
                 stride=(1,1,1,1),
                 c_dtype=INT8, w_dtype=INT8)

    # 2) Depthwise 3x3（近似：常规 3x3，filters=mid_ch）
    with get_default_graph().name_scope(f'{scope_prefix}_dw_3x3_s{stride[1]}'):
        y = conv(y, filters=mid_ch, kernel_size=3, pad='SAME',
                 stride=stride,
                 c_dtype=INT8, w_dtype=INT8)

    # 3) 投影 1x1 到 out_ch
    with get_default_graph().name_scope(f'{scope_prefix}_project_1x1'):
        y = conv(y, filters=out_ch, kernel_size=1, pad='SAME',
                 stride=(1,1,1,1),
                 c_dtype=INT8, w_dtype=INT8)

    # 残差（形状一致且步幅 1 才加）
    if stride == (1,1,1,1) and in_ch == out_ch:
        with get_default_graph().name_scope(f'{scope_prefix}_add'):
            y = add((x, y))
    return y

# def get_mobilenet_v2_int8():
#     """
#     MobileNet-V2, ImageNet 输入, INT8 纯整型（FixedPoint(8,0)）
#     配置 (t, c, n, s)：
#       - (1, 16, 1, 1)
#       - (6, 24, 2, 2)
#       - (6, 32, 3, 2)
#       - (6, 64, 4, 2)
#       - (6, 96, 3, 1)
#       - (6, 160, 3, 2)
#       - (6, 320, 1, 1)
#     末端使用 1x1 conv 到 1280，随后直接 flatten + fc 到 1000 类
#     """
#     g = Graph('MobileNet-V2-INT8', dataset='ImageNet', log_level=logging.INFO)
#     batch_size = 1
#
#     with g.as_default():
#         with g.name_scope('inputs'):
#             x = get_tensor(shape=(batch_size,224,224,3), name='data',
#                            dtype=INT8, trainable=False)
#
#         # Stem: 3x3 Conv, 32, stride=2
#         with g.name_scope('stem'):
#             x = conv(x, filters=32, kernel_size=3, pad='SAME',
#                      stride=(1,2,2,1),
#                      c_dtype=INT8, w_dtype=INT8)
#
#         # Bottleneck settings
#         settings = [
#             (1,  16, 1, 1),
#             (6,  24, 2, 2),
#             (6,  32, 3, 2),
#             (6,  64, 4, 2),
#             (6,  96, 3, 1),
#             (6, 160, 3, 2),
#             (6, 320, 1, 1),
#         ]
#
#         in_ch = 32
#         block_id = 0
#         for (t, c, n, s) in settings:
#             for i in range(n):
#                 block_id += 1
#                 stride = (1, s, s, 1) if i == 0 else (1,1,1,1)
#                 x = inverted_residual(x, in_ch=in_ch, out_ch=c,
#                                       stride=stride, expand_ratio=t,
#                                       scope_prefix=f'ir_{block_id}')
#                 in_ch = c
#
#         # Final 1x1 conv -> 1280
#         with g.name_scope('conv_last_1x1'):
#             x = conv(x, filters=1280, kernel_size=1, pad='SAME',
#                      stride=(1,1,1,1),
#                      c_dtype=INT8, w_dtype=INT8)
#
#         # 这里没有 avg pool 算子，直接 flatten + fc 到 1000 类
#         with g.name_scope('flatten'):
#             x = flatten(x)
#
#         with g.name_scope('fc_logits'):
#             x = fc(x, output_channels=1000, w_dtype=INT8, f_dtype=INT8, act='linear')
#
#     return g
#
#
# def get_mobilenet_v2_int8():
#     """
#     MobileNet-V2, ImageNet 输入, INT8 纯整型（FixedPoint(8,0)）
#     配置 (t, c, n, s)：
#       - (1, 16, 1, 1)
#       - (6, 24, 2, 2)
#       - (6, 32, 3, 2)
#       - (6, 64, 4, 2)
#       - (6, 96, 3, 1)
#       - (6, 160, 3, 2)
#       - (6, 320, 1, 1)
#     末端使用 1x1 conv 到 1280，随后直接 flatten + fc 到 1000 类
#     """
#     g = Graph('MobileNet-V2-INT8', dataset='ImageNet', log_level=logging.INFO)
#     batch_size = 1
#
#     with g.as_default():
#         with g.name_scope('inputs'):
#             x = get_tensor(shape=(batch_size,224,224,3), name='data',
#                            dtype=INT8, trainable=False)
#
#         # Stem: 3x3 Conv, 32, stride=2
#         with g.name_scope('stem'):
#             x = conv(x, filters=32, kernel_size=3, pad='SAME',
#                      stride=(1,2,2,1),
#                      c_dtype=INT8, w_dtype=INT8)
#
#         # Bottleneck settings
#         settings = [
#             (1,  16, 1, 1),
#             (6,  24, 2, 2),
#             (6,  32, 3, 2),
#             (6,  64, 4, 2),
#             (6,  96, 3, 1),
#             (6, 160, 3, 2),
#             (6, 320, 1, 1),
#         ]
#
#         in_ch = 32
#         block_id = 0
#         for (t, c, n, s) in settings:
#             for i in range(n):
#                 block_id += 1
#                 stride = (1, s, s, 1) if i == 0 else (1,1,1,1)
#                 x = inverted_residual(x, in_ch=in_ch, out_ch=c,
#                                       stride=stride, expand_ratio=t,
#                                       scope_prefix=f'ir_{block_id}')
#                 in_ch = c
#
#         # Final 1x1 conv -> 1280
#         with g.name_scope('conv_last_1x1'):
#             x = conv(x, filters=1280, kernel_size=1, pad='SAME',
#                      stride=(1,1,1,1),
#                      c_dtype=INT8, w_dtype=INT8)
#
#         # 这里没有 avg pool 算子，直接 flatten + fc 到 1000 类
#         with g.name_scope('flatten'):
#             x = flatten(x)
#
#         with g.name_scope('fc_logits'):
#             x = fc(x, output_channels=1000, w_dtype=INT8, f_dtype=INT8, act='linear')
#
#     return g


# ========= 统计函数（沿用原文件） =========
def get_bench_numbers(graph, sim_obj, batch_size=1):
    stats = {}
    for opname, op in graph.op_registry.items():
        out = sim_obj.get_cycles(op, batch_size)
        if out is not None:
            s, l = out
            stats[opname] = s
    return stats

# ========= 可执行入口（保持原风格） =========
if __name__ == "__main__":
    argp = argparse.ArgumentParser()
    argp.add_argument("-c", "--config_file", dest='config_file', default='conf.ini', type=str)
    argp.add_argument("-v", "--verbose", dest='verbose', default=False, action='store_true')
    args = argp.parse_args()

    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(level=log_level)
    logger = logging.getLogger(__name__)

    logger.info('Creating benchmarks')
    sim_obj = Simulator(args.config_file, args.verbose)

    # 只跑 benchlist 中的模型（RESNET-18 & MOBILENET-V2）
    for bench in benchlist:
        print(bench)
        nn = get_bench_nn(bench)
        print(nn)
        _ = get_bench_numbers(nn, sim_obj)
