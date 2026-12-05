#!/usr/bin/env python3
"""
使用 NF2 进行 SHARP 数据外推的运行脚本
"""

import sys
import os

# 添加 NF2 包路径
sys.path.append('/Users/IvanTang/Solarphysics/NF2')

from nf2.extrapolate import run
from nf2.train.util import load_yaml_config

def run_sharp_extrapolation():
    """运行 SHARP 数据的磁场外推"""
    
    # 加载配置文件
    config_path = "/Users/IvanTang/Solarphysics/ml4extrapolation/sharp_config.yaml"
    
    if not os.path.exists(config_path):
        print(f"错误: 配置文件不存在 {config_path}")
        return
    
    print("加载配置文件...")
    config = load_yaml_config(config_path, [])
    
    print("开始磁场外推...")
    print(f"基础路径: {config['base_path']}")
    print(f"工作目录: {config['work_directory']}")
    
    try:
        # 运行外推
        run(**config)
        print("✅ 磁场外推完成！")
        
    except Exception as e:
        print(f"❌ 外推过程中出现错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    run_sharp_extrapolation()