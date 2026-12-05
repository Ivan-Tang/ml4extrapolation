# inspect_dataset.py
import numpy as np
from nf2.data.dataset import SlicesDataset

# coord_range is a 3x2 array: [[x0,x1],[y0,y1],[z0,z1]]
coord_range = np.array([[0, 10], [0, 10], [0, 2]], dtype=np.float32)
ds = SlicesDataset(coord_range, ds_per_pixel=0.5, n_slices=5, batch_size=4096)

print("num batches:", len(ds))
batch0 = ds[0]
print("batch0 keys:", batch0.keys())
coords = batch0['coords']
print("coords type:", type(coords), "shape:", coords.shape)