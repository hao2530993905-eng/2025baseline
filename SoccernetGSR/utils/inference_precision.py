"""统一精度优先的推理设置，供正式任务和验证脚本共用。"""

import os


def configure_inference():
    """使用确定性的完整精度计算，关闭可能改变运算顺序的融合注意力。"""
    # 在创建 CUDA 上下文前设置，保证 cuBLAS 能使用确定性矩阵运算。
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import torch

    # highest 关闭矩阵乘法的 TF32；卷积的 TF32 需要单独关闭。
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    # 注意力采用普通数学实现，避免 Flash、内存优化和 cuDNN 融合内核的数值差异。
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
