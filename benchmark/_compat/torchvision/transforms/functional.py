"""torchvision.transforms.functional 的最小替代（仅 center_crop）。"""


def center_crop(img, output_size):
    """中心裁剪。img: (..., H, W)；output_size: int 或 [h, w]。纯 torch 实现。"""
    if isinstance(output_size, int):
        h = w = output_size
    else:
        h, w = output_size[0], output_size[1]
    H, W = img.shape[-2], img.shape[-1]
    top = max((H - h) // 2, 0)
    left = max((W - w) // 2, 0)
    return img[..., top:top + h, left:left + w]
