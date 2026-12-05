"""外推方法 runner。

每个方法以薄封装形式接入：不改动各外部仓库原代码，只在此实现统一接口。
"""

from benchmark.runners.base import ExtrapolationRunner
from benchmark.runners.cnf import CNFRunner
from benchmark.runners.lfff import LFFFRunner
from benchmark.runners.nf2 import NF2Runner
from benchmark.runners.nlfff_opt import NLFFFOptRunner
from benchmark.runners.pf2nlfff import PF2nlfffRunner
from benchmark.runners.potential import PotentialFieldRunner
from benchmark.runners.rtmag import RTMagRunner

# runner 注册表：name -> 类，driver 据此遍历各方法
# 注：nf2/pf2nlfff 需逐样本 GPU 训练/精修，较重；默认对比建议显式 --methods 选择。
REGISTRY: dict[str, type[ExtrapolationRunner]] = {
    "potential": PotentialFieldRunner,
    "lfff": LFFFRunner,
    "nlfff_opt": NLFFFOptRunner,
    "rtmag": RTMagRunner,
    "nf2": NF2Runner,
    "pf2nlfff": PF2nlfffRunner,
    "cnf": CNFRunner,
}

__all__ = ["ExtrapolationRunner", "PotentialFieldRunner", "LFFFRunner",
           "NLFFFOptRunner", "RTMagRunner", "NF2Runner", "PF2nlfffRunner",
           "CNFRunner", "REGISTRY"]
