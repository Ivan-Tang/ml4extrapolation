#!/usr/bin/env python3
"""
简化版解析磁场数据模块
只保留核心功能：case 1 + potential 边界条件
"""

import os
import numpy as np
from pytorch_lightning import LightningDataModule
from torch.utils.data import DataLoader, RandomSampler

import nf2

from nf2.data.analytical_field import get_analytic_b_field
from nf2.data.dataset import BatchesDataset, RandomCoordinateDataset, CubeDataset
from nf2.data.loader import prep_b_data


class SimpleAnalyticDataModule(LightningDataModule):
    """简化的解析数据模块"""

    def __init__(self, height=64, spatial_norm=64, b_norm=2500, work_directory="/tmp/simple_analytic",
                 batch_size={"boundary": 10000, "random": 20000}, iterations=100000, num_workers=4):
        super().__init__()
        
        # 基本参数
        self.spatial_norm = spatial_norm
        self.height = height
        self.b_norm = b_norm
        self.iterations = int(iterations)
        self.num_workers = num_workers
        
        # 创建工作目录
        os.makedirs(work_directory, exist_ok=True)
        
        # 1. 生成解析磁场 (固定使用 case 1)
        print("生成解析磁场...")
        b_cube = get_analytic_b_field(n=1, m=1, l=0.3, psi=np.pi / 4)
        print(f"磁场立方体形状: {b_cube.shape}")
        
        # 2. 处理边界条件 (固定使用 potential)
        print("处理势场边界条件...")
        b_boundary = b_cube[:, :, 0]  # 只使用底面
        print(b_boundary.shape)
        coords, values, _ = prep_b_data(b_boundary, np.zeros_like(b_boundary), height,
                                       potential_boundary=True, potential_strides=4)
        print(f"边界数据点数: {coords.shape[0]}")
        
        # 3. 数据归一化
        values = values / b_norm
        coords = coords / spatial_norm
        
        # 4. 设置立方体形状
        cube_shape = [*b_boundary.shape, height]
        self.cube_shape = cube_shape
        
        # 5. 随机打乱数据
        print("随机打乱数据...")
        r = np.random.permutation(coords.shape[0])
        coords = coords[r]
        values = values[r]
        
        # 6. 保存到磁盘
        coords_path = os.path.join(work_directory, 'coords.npy')
        values_path = os.path.join(work_directory, 'values.npy')
        np.save(coords_path, coords)
        np.save(values_path, values)
        
        # 7. 创建数据集
        batches_path = {'coords': coords_path, 'values': values_path}
        boundary_batch_size = int(batch_size['boundary'])
        random_batch_size = int(batch_size['random'])
        
        self.dataset = BatchesDataset(batches_path, boundary_batch_size)
        self.random_dataset = RandomCoordinateDataset(cube_shape, spatial_norm, random_batch_size)
        self.cube_dataset = CubeDataset(cube_shape, spatial_norm, batch_size=boundary_batch_size)
        self.batches_path = batches_path
        
        print("简化解析数据模块初始化完成!")

    def clear(self):
        """清理临时文件"""
        [os.remove(f) for f in self.batches_path.values()]

    def train_dataloader(self):
        """训练数据加载器"""
        # 边界数据加载器
        boundary_loader = DataLoader(
            self.dataset, 
            batch_size=None, 
            num_workers=self.num_workers, 
            pin_memory=True,
            sampler=RandomSampler(self.dataset, replacement=True, num_samples=self.iterations)
        )
        
        # 随机坐标加载器
        random_loader = DataLoader(
            self.random_dataset, 
            batch_size=None, 
            num_workers=self.num_workers, 
            pin_memory=True,
            sampler=RandomSampler(self.random_dataset, replacement=True, num_samples=self.iterations)
        )
        
        return {'boundary': boundary_loader, 'random': random_loader}

    def val_dataloader(self):
        """验证数据加载器"""
        cube_loader = DataLoader(
            self.cube_dataset, 
            batch_size=None, 
            num_workers=self.num_workers, 
            pin_memory=True,
            shuffle=False
        )
        
        boundary_loader = DataLoader(
            self.dataset, 
            batch_size=None, 
            num_workers=self.num_workers, 
            pin_memory=True,
            shuffle=False
        )
        
        return [cube_loader, boundary_loader]


def test_simple_module():
    """测试简化模块"""
    print("测试简化解析数据模块")
    print("=" * 50)
    
    # 创建数据模块
    data_module = SimpleAnalyticDataModule(
        height=32,           # 较小的高度用于测试
        spatial_norm=32,     # 较小的归一化因子
        iterations=1000      # 较少的迭代次数
    )
    
    # 获取训练数据加载器
    print("\n获取训练数据...")
    train_loaders = data_module.train_dataloader()
    
    # 测试边界数据
    print("测试边界数据:")
    boundary_batch = next(iter(train_loaders['boundary']))
    print(f"  coords 形状: {boundary_batch['coords'].shape}")
    print(f"  values 形状: {boundary_batch['values'].shape}")
    print(f"  coords 范围: [{boundary_batch['coords'].min():.3f}, {boundary_batch['coords'].max():.3f}]")
    print(f"  values 范围: [{boundary_batch['values'].min():.3f}, {boundary_batch['values'].max():.3f}]")
    
    # 测试随机数据
    print("\n测试随机数据:")
    random_batch = next(iter(train_loaders['random']))
    print(f"  coords 形状: {random_batch['coords'].shape}")
    print(f"  coords 范围: [{random_batch['coords'].min():.3f}, {random_batch['coords'].max():.3f}]")
    
    # 获取验证数据
    print("\n获取验证数据...")
    val_loaders = data_module.val_dataloader()
    cube_batch = next(iter(val_loaders[0]))
    print(f"立方体验证数据 coords 形状: {cube_batch['coords'].shape}")
    
    # 清理
    print("\n清理临时文件...")
    data_module.clear()
    print("✅ 测试完成!")


if __name__ == "__main__":
    test_simple_module()