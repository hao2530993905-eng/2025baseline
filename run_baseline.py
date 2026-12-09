"""一次运行 train、val、test 的冠军基线推理和评测。"""

import argparse
from pathlib import Path
import os

import yaml

from runner.stages import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/baseline.yaml")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "resources/SN-GSR-2025")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument("--log-dir", type=Path, default=ROOT / "log")
    parser.add_argument("--splits", nargs="+", choices=["train", "val", "test"], default=["train", "val", "test"])
    parser.add_argument("--gpus", default="all", help="all 或英文逗号分隔的物理卡编号")
    parser.add_argument("--jersey-mode", choices=["LLAMA", "CLIP"], help="识别模型，默认读取 YAML")
    parser.add_argument("--batch-size", type=int, help="每张 GPU 的检测图像批大小，默认读取 YAML 或使用 1")
    parser.add_argument("--jersey-batch-size", type=int, help="CLIP 或 LLaMA 的球员裁剪批大小，默认读取 YAML 或使用 1")
    parser.add_argument("--calibration-dir", type=Path, help="复用此前输出目录中已完成的球场标定")
    parser.add_argument("--log-interval", type=float, default=10, help="阶段进度日志间隔，单位秒")
    parser.add_argument("--max-sequences", type=int, default=0, help="每个划分最多运行多少序列，0 为全部")
    parser.add_argument("--max-frames", type=int, default=0, help="每条序列最多运行多少帧，0 为全部")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="覆盖 YAML 参数，例如 TRACKER.CONF=0.1")
    args = parser.parse_args()
    for name in ["config", "data_dir", "output_dir", "log_dir"]:
        setattr(args, name, getattr(args, name).resolve())
    if args.calibration_dir:
        args.calibration_dir = args.calibration_dir.resolve()
    config = yaml.safe_load(args.config.read_text())
    # 先应用通用覆盖，再应用专用参数：专用命令行参数 > --set > YAML > 默认值。
    for setting in args.set:
        key, value = setting.split("=", 1)
        target = config
        parts = key.split(".")
        for part in parts[:-1]:
            target = target[part]
        target[parts[-1]] = yaml.safe_load(value)
    mode = args.jersey_mode if args.jersey_mode is not None else config["JERSEY_MODE"]
    config["JERSEY_MODE"] = mode
    config["BATCH_SIZE"] = args.batch_size if args.batch_size is not None else config.get("BATCH_SIZE", 1)
    config[mode]["BATCH_SIZE"] = (args.jersey_batch_size if args.jersey_batch_size is not None
                                  else config[mode].get("BATCH_SIZE", 1))
    import torch
    if args.gpus == "all":
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        args.gpus = visible.split(",") if visible else list(range(torch.cuda.device_count()))
    else:
        args.gpus = [int(x) for x in args.gpus.split(",")]
    assert args.gpus and len(set(args.gpus)) == len(args.gpus), "GPU 列表必须非空且不能重复"
    assert config["BATCH_SIZE"] > 0 and args.log_interval > 0
    # torchvision 仍按原版加载 ImageNet 初始化，从本项目缓存引用已下载文件。
    cache = ROOT / "cache/torch/hub/checkpoints"
    cache.mkdir(parents=True, exist_ok=True)
    entry = cache / "efficientnet_v2_s-dd5fe13b.pth"
    if not entry.is_symlink():
        entry.symlink_to(Path(config["SFR"]["MODEL_PATH"]).parent / entry.name)
    os.environ["TORCH_HOME"] = str(ROOT / "cache/torch")
    from runner.pipeline import execute
    execute(args, config)


if __name__ == "__main__":
    main()
