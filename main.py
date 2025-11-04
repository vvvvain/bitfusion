# -*- coding:utf-8 -*-
"""
Author:
Date:
Description:
Version:
"""

import warnings
warnings.filterwarnings("ignore", category=FutureWarning, module="bitfusion.src.simulator.simulator")

# ===== 1) 导入 =====
from bitfusion.src.benchmarks import benchmarks as bm
from bitfusion.src.simulator.simulator import Simulator

def main():
    # ===== 2) 选择配置文件并创建模拟器 =====
    config_file = 'bf_e_conf.ini'
    sim = Simulator(config_file, verbose=False)

    # ===== 3) 基准网络 =====
    net_name = 'RESNET-18-842Mixed'                  # MOBILENET-V2-BlockMixed   MOBILENET-V2-BlockMixed
    batch_size = 1
    graph = bm.get_bench_nn(net_name)

    # ===== 4) 逐层仿真并汇总 =====
    layer_stats = bm.get_bench_numbers(graph, sim, batch_size=batch_size)

    from functools import reduce
    total_stats = reduce(lambda a, b: a + b, layer_stats.values())

    # ===== 5) 延迟/能耗 =====
    freq_hz = sim.accelerator.frequency
    time_ms = total_stats.total_cycles * 1e3 / freq_hz

    energy_cost = sim.get_energy_cost()
    total_energy_nJ = total_stats.get_energy(energy_cost)

    fps = batch_size / time_ms * 1e3

    print(f'Network       : {net_name}')
    print(f'Batch size    : {batch_size}')
    print(f'Cycles        : {total_stats.total_cycles:,}')
    print(f'Latency       : {time_ms:.3f} ms')
    print(f'Energy : {total_energy_nJ/1e6:.3f} mJ')
    print(f'FPS (optional): {fps:.2f}')

if __name__ == '__main__':
    # Windows/Notebook 下需要
    from multiprocessing import freeze_support, set_start_method
    freeze_support()
    try:
        set_start_method('spawn')
    except RuntimeError:
        pass
    main()
