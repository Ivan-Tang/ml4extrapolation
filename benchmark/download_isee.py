#!/usr/bin/env python3
"""下载 ISEE NLFFF 数据库的 .nc（真实 AR 3D NLFFF，训练/测试用）。

对每个 NOAA AR：拉它的 bash 下载脚本（含所有时刻的 .nc URL），取中间一个时刻下载。
每文件 ~1.6GB。经隧道代理出网（urllib 读环境代理）。可断点续跑（跳过已下）。

用法（服务器，需隧道代理）：
    http_proxy=http://localhost:18899 https_proxy=http://localhost:18899 \
    PYTHONPATH=. python -u -m benchmark.download_isee --out /data1/.../isee --ars 11078,11089,...
"""

from __future__ import annotations

import argparse
import re
import urllib.request
from pathlib import Path

BASE = "https://hinode.isee.nagoya-u.ac.jp/nlfff_database/"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--ars", default="", help="逗号分隔 NOAA AR 号")
    p.add_argument("--all", action="store_true", help="下 ISEE 全集中尚未下载的 AR（自动跳已下）")
    p.add_argument("--per_ar", type=int, default=1, help="每 AR 下多少时刻（默认 1，取中间）")
    args = p.parse_args()

    out = Path(args.out)
    opener = urllib.request.build_opener()  # 读环境代理
    opener.addheaders = [("User-Agent", "Mozilla/5.0")]
    if args.all:
        import os
        h = opener.open(BASE, timeout=60).read().decode("utf-8", "ignore")
        allar = sorted(set(re.findall(r"noaa_(\d{5})", h)))
        exist = {d for d in os.listdir(out) if d.isdigit()} if out.exists() else set()
        ars = [a for a in allar if a not in exist]
        print(f"ISEE 全集 {len(allar)}，已有 {len(exist)}，待下 {len(ars)}", flush=True)
    else:
        ars = args.ars.split(",")
    done, fail = 0, 0

    for i, ar in enumerate(ars, 1):
        try:
            sh = opener.open(BASE + f"bash/noaa_{ar}.sh", timeout=60).read().decode("utf-8", "ignore")
            ncs = re.findall(r"v12/\d+/\d+/\S+?\.nc", sh)
            if not ncs:
                print(f"[{i}/{len(ars)}] {ar}: .sh 无 .nc，跳过", flush=True)
                fail += 1
                continue
            # 取中间几个时刻
            idxs = [len(ncs) // 2]
            for k in range(1, args.per_ar):
                idxs.append(min(len(ncs) - 1, len(ncs) // 2 + k))
            for rel in [ncs[j] for j in idxs[:args.per_ar]]:
                fn = rel.split("/")[-1]
                dst = out / ar / fn
                dst.parent.mkdir(parents=True, exist_ok=True)
                if dst.exists() and dst.stat().st_size > 1e8:
                    print(f"[{i}/{len(ars)}] {ar}/{fn} 已存在，跳过", flush=True)
                    done += 1
                    continue
                with opener.open(BASE + rel, timeout=300) as r, open(dst, "wb") as f:
                    while True:
                        chunk = r.read(1 << 20)
                        if not chunk:
                            break
                        f.write(chunk)
                print(f"[{i}/{len(ars)}] {ar}/{fn}  {dst.stat().st_size/1e6:.0f}MB", flush=True)
                done += 1
        except Exception as e:
            print(f"[{i}/{len(ars)}] {ar} 失败: {e}", flush=True)
            fail += 1
    print(f"\n完成：{done} 个文件，失败 {fail}", flush=True)


if __name__ == "__main__":
    main()
