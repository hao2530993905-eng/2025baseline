"""用真实球员裁剪，比较 CLIP 或 LLaMA 各个 batch 的吞吐与显存。"""

import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time


ROOT = Path(__file__).resolve().parents[1]


def measure(gpu, batches, args):
    """每张卡各加载一套完整跟踪模型，让显存测量接近正式运行。"""
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    # 测速与正式任务采用同样的独立代码目录，四卡同时加载时互不覆盖。
    os.environ["UNSLOTH_COMPILE_LOCATION"] = str(ROOT / "cache/unsloth" / f"gpu_{gpu}_{os.getpid()}")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"
    os.chdir(ROOT / "SoccernetGSR")
    sys.path[:0] = [str(ROOT / "SoccernetGSR"), str(ROOT / "SoccernetGSR/IDATR")]

    import yaml
    config = yaml.safe_load(args.config.read_text())
    config["JERSEY_MODE"] = args.jersey_mode
    if args.backend:
        config["CLIP"]["BACKEND"] = args.backend
    # 编译和 TensorRT 的输入范围要覆盖本进程待测的全部 batch。
    config[args.jersey_mode]["BATCH_SIZE"] = max(batches)
    # CLIP 直接加载视觉模型；LLaMA 在 transformers 之前启用 Unsloth。
    if args.jersey_mode == "LLAMA":
        import unsloth
    import cv2
    import pandas as pd
    from PIL import Image
    import torch
    from inference_soccernetGSR import GSRPipeline, predict_role_and_jersey_batch, predict_role_and_jersey_batch_clip
    from utils.inference_precision import configure_inference

    configure_inference()
    torch.set_num_threads(4)
    pipeline = GSRPipeline(config, torch.device("cuda:0"))
    tracks = pd.read_csv(args.tracks, header=None).iloc[:args.samples]
    crops = []
    for row in tracks.itertuples(index=False, name=None):
        frame, _, x, y, width, height = row[:6]
        image = cv2.imread(str(args.tracks.parent / "img1" / f"{int(frame):06d}.jpg"))
        crop = image[max(0, int(y)):int(y + height), max(0, int(x)):int(x + width)]
        crops.append(Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)))

    def predict(images, batch):
        """两种识别模型共用预热、计时和显存统计流程。"""
        if args.jersey_mode == "CLIP":
            return predict_role_and_jersey_batch_clip(
                images, pipeline.jersey_model, pipeline.device, pipeline.clip_color_features,
                batch_size=batch,
                preprocess_batch_size=config['CLIP'].get('PREFETCH_BATCH_SIZE', 32),
                preprocess_pool=pipeline.predictor.preprocess_pool,
            )
        return predict_role_and_jersey_batch(
            images, pipeline.jersey_model, pipeline.jersey_tokenizer,
            generation_kwargs=config["LLAMA"]["GENERATION"], batch_size=batch,
        )

    records = []
    for batch in batches:
        # 首轮包含内核初始化和编译，单独预热后再计时。
        for _ in range(args.warmup):
            predict(crops[:batch], batch)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        for _ in range(args.repeats):
            predictions = predict(crops, batch)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        record = {
            "gpu": gpu, "jersey_mode": args.jersey_mode, "batch_size": batch, "crops": len(crops), "repeats": args.repeats,
            "backend": config[args.jersey_mode].get("BACKEND", "unsloth" if args.jersey_mode == "LLAMA" else "torch"),
            "seconds": elapsed, "crops_per_second": len(crops) * args.repeats / elapsed,
            "peak_allocated_gib": torch.cuda.max_memory_allocated() / 1024 ** 3,
            "peak_reserved_gib": torch.cuda.max_memory_reserved() / 1024 ** 3,
            "predictions": predictions,
        }
        records.append(record)
        print(json.dumps({key: value for key, value in record.items() if key != "predictions"},
                         ensure_ascii=False), flush=True)
        (args.output / f"gpu_{gpu}.json").write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/baseline.yaml")
    parser.add_argument("--jersey-mode", choices=["LLAMA", "CLIP"], default="LLAMA")
    parser.add_argument("--backend", choices=["torch", "compile", "tensorrt"], help="CLIP 推理后端，默认读取 YAML")
    parser.add_argument("--tracks", type=Path, default=ROOT / "outputs/train/work/train/SNGS-060/interpolate_SNGS-060.txt")
    parser.add_argument("--gpus", default="0,1,2,3")
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[4, 8, 16, 32])
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--output", type=Path, default=ROOT / "audit/jersey_benchmark")
    args = parser.parse_args()
    args.config, args.tracks, args.output = args.config.resolve(), args.tracks.resolve(), args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    gpus = [int(gpu) for gpu in args.gpus.split(",")]
    context = mp.get_context("spawn")
    workers = [context.Process(target=measure, args=(gpu, args.batch_sizes[index::len(gpus)], args))
               for index, gpu in enumerate(gpus[:len(args.batch_sizes)])]
    for worker in workers:
        worker.start()
    try:
        for worker in workers:
            worker.join()
    finally:
        # Ctrl+C 同时结束所有测试进程，不留下继续占卡的子进程。
        for worker in workers:
            if worker.is_alive():
                worker.terminate()
        for worker in workers:
            worker.join()
    if any(worker.exitcode for worker in workers):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
