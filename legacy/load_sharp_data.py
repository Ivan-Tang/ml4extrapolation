#!/usr/bin/env python3
"""
示例脚本：使用 NF2 包加载 SHARP 数据集

这个脚本展示了如何使用 NF2 的 FITSDataModule 来加载您的 HMI SHARP 数据。
"""

import os
import sys
import glob
from datetime import datetime

from nf2.loader.fits import FITSDataModule

from pytorch_lightning.loggers import WandbLogger

wandb_logger = WandbLogger(offline=True)

def get_sharp_files_at_time(data_dir, time_str):
    """
    获取指定时间的 SHARP 文件路径
    
    Args:
        data_dir: 数据目录路径
        time_str: 时间字符串，例如 '20210419_000000'
    
    Returns:
        dict: 包含 Br, Bt, Bp 和对应错误文件路径的字典
    """
    fits_path = {}
    error_path = {}
    
    # 磁场分量文件
    fits_path['Br'] = os.path.join(data_dir, f'*{time_str}*Br.fits')
    fits_path['Bt'] = os.path.join(data_dir, f'*{time_str}*Bt.fits')  
    fits_path['Bp'] = os.path.join(data_dir, f'*{time_str}*Bp.fits')
    
    # 错误文件
    error_path['Br_err'] = os.path.join(data_dir, f'*{time_str}*Br_err.fits')
    error_path['Bt_err'] = os.path.join(data_dir, f'*{time_str}*Bt_err.fits')
    error_path['Bp_err'] = os.path.join(data_dir, f'*{time_str}*Bp_err.fits')
    
    # 解析通配符路径
    for key in fits_path:
        matches = glob.glob(fits_path[key])
        if matches:
            fits_path[key] = matches[0]
        else:
            raise FileNotFoundError(f"未找到文件: {fits_path[key]}")
    
    for key in error_path:
        matches = glob.glob(error_path[key])
        if matches:
            error_path[key] = matches[0]
        else:
            print(f"警告: 未找到错误文件: {error_path[key]}")
            error_path = None
            break
    
    return fits_path, error_path

def create_data_config(data_dir, time_str, work_dir="/tmp/nf2_work"):
    """
    创建数据配置字典
    
    Args:
        data_dir: 数据目录路径
        time_str: 时间字符串
        work_dir: 工作目录路径
    
    Returns:
        dict: 数据配置字典
    """
    fits_path, error_path = get_sharp_files_at_time(data_dir, time_str)
    
    # 创建数据配置
    data_config = {
        'type': 'fits',
        'slices': [{
            'fits_path': fits_path,
            'error_path': error_path,
            'batch_size': 2048  # 边界数据批次大小
        }],
        'work_directory': work_dir,
        'random_config': {
            'batch_size': 4096  # 随机采样批次大小
        },
        'num_workers': 4,  # 并行工作进程数
        'iterations': 10000,  # 训练迭代次数
        'z_range': [0, 100],  # Z方向范围 (Mm)
        'Mm_per_ds': 115.2,   # 每数据单位对应的兆米数
        'G_per_dB': 2500,     # 每数据单位对应的高斯数
        'validation_batch_size': 32768,
        'log_shape': True,     # 打印立方体形状信息
        'boundary_config': {
            'type': 'potential',  # 使用势场作为边界条件
            'strides': 4
        }
    }
    
    return data_config

def load_sharp_dataset():
    """
    加载 SHARP 数据集的主函数
    """
    # 您的数据路径
    data_dir = "/Users/IvanTang/Solarphysics/ml4extrapolation/data/202104190000-202104200000-12816"
    time_str = "20210419_000000"  # 选择第一个时间点
    work_dir = "/tmp/nf2_work"
    
    # 创建工作目录
    os.makedirs(work_dir, exist_ok=True)
    
    try:
        # 创建数据配置
        print("创建数据配置...")
        data_config = create_data_config(data_dir, time_str, work_dir)
        
        # 初始化数据模块
        print("初始化 FITSDataModule...")
        data_module = FITSDataModule(**data_config)
        
        print("数据加载成功！")
        print(f"训练数据集: {list(data_module.training_datasets.keys())}")
        print(f"验证数据集: {list(data_module.validation_datasets.keys())}")
        
        # 获取训练数据加载器
        print("\n获取训练数据加载器...")
        train_loaders = data_module.train_dataloader()
        
        # 获取验证数据加载器
        print("获取验证数据加载器...")
        val_loaders = data_module.val_dataloader()
        
        # 测试加载一个批次的数据
        print("\n测试加载数据批次...")
        for name, loader in train_loaders.items():
            print(f"数据集: {name}")
            batch = next(iter(loader))
            if isinstance(batch, dict):
                for key, tensor in batch.items():
                    print(f"  {key}: {tensor.shape}")
            else:
                print(f"  形状: {batch.shape}")
            break  # 只测试第一个数据集
        
        print("\n数据配置信息:")
        print(f"数据类型: {data_module.config['type']}")
        print(f"最大高度: {data_module.config['max_height']} Mm")
        print(f"空间单位转换: {data_module.config['Mm_per_ds']} Mm/ds")
        print(f"磁场单位转换: {data_module.config['G_per_dB']} G/dB")
        
        return data_module
        
    except Exception as e:
        print(f"错误: {e}")
        return None
    
    finally:
        # 清理工作目录（可选）
        # import shutil
        # if os.path.exists(work_dir):
        #     shutil.rmtree(work_dir)
        pass

def list_available_times(data_dir):
    """
    列出数据目录中所有可用的时间点
    """
    print("数据目录中的可用时间点:")
    
    # 查找所有 Br.fits 文件
    br_files = glob.glob(os.path.join(data_dir, "*Br.fits"))
    
    times = []
    for file_path in sorted(br_files):
        filename = os.path.basename(file_path)
        # 提取时间字符串 (例如: 20210419_000000)
        parts = filename.split('.')
        for part in parts:
            if '_TAI' in part and len(part) == 19:  # 格式: 20210419_000000_TAI
                time_str = part.replace('_TAI', '')
                times.append(time_str)
                break
    
    for i, time_str in enumerate(sorted(set(times))):
        print(f"{i+1:2d}. {time_str}")
    
    return sorted(set(times))

if __name__ == "__main__":
    print("NF2 SHARP 数据加载示例")
    print("=" * 50)
    
    # 列出可用时间点
    data_dir = "/Users/IvanTang/Solarphysics/ml4extrapolation/data/202104190000-202104200000-12816"
    available_times = list_available_times(data_dir)
    
    print("\n正在加载数据...")
    data_module = load_sharp_dataset()
    
    if data_module:
        print("\n✅ 数据加载成功！您现在可以使用这个 data_module 进行训练。")
        
        # 清理资源
        print("\n清理临时文件...")
        data_module.clear()
    else:
        print("\n❌ 数据加载失败。")