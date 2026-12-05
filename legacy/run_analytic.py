# run_analytic.py
import numpy as np
from nf2.data.analytical_field import get_analytic_b_field

# 生成解析场（分辨率小点做快速测试）
b_field = get_analytic_b_field(n=1, m=2, l=0.3, psi=0.8, resolution=72, bounds=[-1,1,-1,1,0,1])

print("b_field shape:", b_field.shape)  # (nx, ny, nz, 3)
# 保存第一个高度层为 numpy 文件
np.save("analytic_b_slice_z0.npy", b_field[..., 0, :])  # 存一层 2D 矢量场
print("saved analytic_b_slice_z0.npy")