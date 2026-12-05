import os
import sys
import glob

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

if __name__ == '__main__':
    data_dir = '/Users/IvanTang/Solarphysics/ml4extrapolation/data/202104190000-202104200000-12816'
    available_times = list_available_times(data_dir)
    print