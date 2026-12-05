#!/usr/bin/env python3
"""用 JSOC（drms export + urllib）下载真实 SHARP CEA 边界（Bp/Bt/Br），扩充真实测试集。

需 JSOC 注册邮箱。用 drms 直接导出 URL 再用 urllib 下载（urllib 读环境代理，
绕开 sunpy parfive 的 ssl_handshake_timeout bug）。每个活动区一个子目录，供 run_sharp 评估。
（观测边界、无 3D 真值，仅自洽指标。）

用法（服务器，需隧道代理出网）：
    http_proxy=http://localhost:18899 https_proxy=http://localhost:18899 \
    PYTHONPATH=. python -u -m benchmark.download_sharp \
        --email you@x.edu --out /data1/.../sharp_test \
        --harp 377,7115 --time 2011.02.15_01:00:00,2017.09.06_11:00:00
"""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--email", required=True, help="JSOC 注册邮箱")
    p.add_argument("--out", required=True, help="输出根目录")
    p.add_argument("--harp", required=True, help="逗号分隔 HARPNUM")
    p.add_argument("--time", required=True, help="逗号分隔 T_REC（与 harp 对应），如 2011.02.15_01:00:00")
    args = p.parse_args()

    import drms

    harps = args.harp.split(",")
    times = args.time.split(",")
    assert len(harps) == len(times), "harp 与 time 数量需一致"
    out = Path(args.out)
    client = drms.Client(email=args.email)
    opener = urllib.request.build_opener()  # 自动读取 http_proxy/https_proxy 环境变量

    for harp, t in zip(harps, times):
        save_dir = out / f"HARP{harp}_{t.split('_')[0]}"
        save_dir.mkdir(parents=True, exist_ok=True)
        query = f"hmi.sharp_cea_720s[{harp}][{t}_TAI]{{Bp,Bt,Br}}"
        print(f"\n=== {query} -> {save_dir} ===", flush=True)
        try:
            r = client.export(query, method="url", protocol="fits")
            r.wait()
            for url, fn in zip(r.urls.url, r.urls.filename):
                dst = save_dir / Path(fn).name
                with opener.open(url, timeout=120) as resp, open(dst, "wb") as f:
                    f.write(resp.read())
                print(f"  下载 {dst.name} ({dst.stat().st_size//1024} KB)", flush=True)
        except Exception as e:
            print(f"  !! 失败: {e}", flush=True)
    print("\n完成。", flush=True)


if __name__ == "__main__":
    main()
