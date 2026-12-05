"""传统外推算法的可调用实现。

原始代码（../NLFFF_opti/{linearfff,nonlinearfff}.py）是硬编码读写 FITS 的脚本，
无法直接 import，故在此忠实移植为纯函数；runner 薄封装这些函数。
算法来源：Chiu & Hilton (1977) 线性无力场；Wheatland et al. (2000) 优化法。
"""
