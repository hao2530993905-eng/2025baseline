"""为同一套 CLIP 权重选择 PyTorch 编译或 TensorRT 推理后端。"""

from pathlib import Path
from types import MethodType
import fcntl

import torch
import torch.nn.functional as F


def tensorrt_attention(block, values):
    """按 batch 在前的布局计算相同注意力，便于 TensorRT 导出动态 batch。"""
    length, batch, width = values.shape
    heads = block.attn.num_heads
    projected = F.linear(values, block.attn.in_proj_weight, block.attn.in_proj_bias)
    query, key, value = [part.permute(1, 0, 2).reshape(batch, length, heads, width // heads).transpose(1, 2)
                         for part in projected.chunk(3, dim=-1)]
    attended = F.scaled_dot_product_attention(query, key, value)
    attended = attended.transpose(1, 2).contiguous().reshape(batch, length, width)
    return F.linear(attended, block.attn.out_proj.weight, block.attn.out_proj.bias).transpose(0, 1)


def accelerate_clip(model, config):
    """只优化视觉前向，预处理、颜色词表和输出字段继续使用原来的实现。"""
    backend = config.get("BACKEND", "torch")
    print(f"CLIP 推理后端：{backend}，识别 batch={config['BATCH_SIZE']}", flush=True)
    if backend == "torch":
        if config.get("CUDA_GRAPH", False):
            from utils.cuda_graph import CudaGraphModel
            captured = CudaGraphModel(model)
            captured.preprocess = model.preprocess
            return captured
        return model
    if backend == "compile":
        # Inductor/Triton 融合算子；动态 batch 支持每批最后不足额的球员裁剪。
        model.compile(mode="reduce-overhead", dynamic=True)
        return model

    import torch_tensorrt
    # 只替换视觉注意力的数据布局，沿用原来的 QKV、输出投影和 SDPA 计算。
    for block in model.clip_model.visual.transformer.resblocks:
        block.attention = MethodType(tensorrt_attention, block)
    batch = config["BATCH_SIZE"]
    size = model.clip_model.visual.input_resolution
    cache = Path(__file__).resolve().parents[2] / "cache/tensorrt"
    cache.mkdir(parents=True, exist_ok=True)
    # TensorRT 的动态范围覆盖 1 到识别 batch，最后一批也直接运行。
    # 只串行创建/加载共享引擎缓存，各 GPU 的实际推理继续独立并行。
    with (cache / ".build.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        compiled = torch_tensorrt.compile(
            model, ir="dynamo",
            inputs=[torch_tensorrt.Input(min_shape=(1, 3, size, size),
                                         opt_shape=(batch, 3, size, size),
                                         max_shape=(batch, 3, size, size), dtype=torch.float32)],
            enabled_precisions={torch.float16 if config.get("FP16", False) else torch.float32},
            disable_tf32=True, require_full_compilation=True,
            cache_built_engines=True, reuse_cached_engines=True,
            immutable_weights=False, engine_cache_dir=str(cache), workspace_size=2 * 1024 ** 3,
        )
    compiled.preprocess = model.preprocess
    return compiled
