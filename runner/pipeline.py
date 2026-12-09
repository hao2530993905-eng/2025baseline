"""顺序运行 train、val、test，并按阶段汇总进度和 GS-HOTA。"""

from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from queue import Empty
from importlib.metadata import version
import fcntl
import hashlib
import json
import logging
import multiprocessing as mp
import os
import shutil
import sys
import time
import zipfile

from .progress import log_progress
from .stages import REPO, ROOT, STAGES, worker_loop


def prepare_split(args, split, fingerprint):
    """图片只建软链接，中间矩阵写在本次输出目录；真值仅交给评测器。"""
    actual_split = "valid" if split == "val" else split
    source = args.data_dir / actual_split
    sequences = sorted(p for p in source.glob("SNGS-*") if p.is_dir())
    if args.max_sequences:
        sequences = sequences[:args.max_sequences]
    jobs = []
    for sequence in sequences:
        frames = sorted((sequence / "img1").glob("*.jpg"))
        if args.max_frames:
            frames = frames[:args.max_frames]
        work = args.output_dir / split / "work" / actual_split / sequence.name
        signature = work / ".input.json"
        if signature.exists() and json.loads(signature.read_text())["fingerprint"] != fingerprint:
            shutil.rmtree(work)
        (work / "img1").mkdir(parents=True, exist_ok=True)
        for image in frames:
            entry = work / "img1" / image.name
            if not entry.is_symlink():
                entry.symlink_to(image)
        signature.write_text(json.dumps({"fingerprint": fingerprint}) + "\n")
        if args.calibration_dir:
            # 标定只依赖输入图片和 SFR；检测与号码识别换配置时可以复用矩阵。
            previous = args.calibration_dir / split / "work" / actual_split / sequence.name
            for image in frames:
                shutil.copy2(previous / "img1" / f"{image.stem}.npy", work / "img1" / f"{image.stem}.npy")
            (work / ".calibration.done.json").write_text(json.dumps({"fingerprint": fingerprint}) + "\n")
        gt = args.output_dir / split / "ground_truth" / sequence.name / "Labels-GameState.json"
        gt.parent.mkdir(parents=True, exist_ok=True)
        if gt.exists() or gt.is_symlink():
            gt.unlink()
        if args.max_frames:
            data = json.loads((sequence / "Labels-GameState.json").read_text())
            filenames = {p.name for p in frames}
            data["images"] = [im for im in data["images"] if im["file_name"] in filenames]
            identifiers = {im["image_id"] for im in data["images"]}
            data["annotations"] = [ann for ann in data["annotations"] if ann["image_id"] in identifiers]
            data["info"]["seq_length"] = len(frames)
            gt.write_text(json.dumps(data))
        else:
            gt.symlink_to(sequence / "Labels-GameState.json")
        jobs.append({
            "name": sequence.name, "split": split, "frames": len(frames),
            "work": str(work), "labels": str(gt),
            "prediction": str(args.output_dir / split / "predictions" / "broadcast2pitch" / f"{sequence.name}.json"),
        })
    assert jobs, f"{source} 中没有可运行的序列"
    return jobs


def run_phase(tasks, events, workers, jobs, stage, title, config, fingerprint, args, logger):
    """每个阶段设一道完成屏障，确保上一阶段全部完成后再继续。"""
    fractions = {job["name"]: 0 for job in jobs}
    weights = {job["name"]: job["frames"] for job in jobs}
    started = last_log = time.monotonic()
    split = jobs[0]["split"]
    logger.info("开始 %s / %s", split, title)
    log_progress(logger, split, title, fractions, weights, started)
    for job in jobs:
        tasks.put((job, stage, config, fingerprint, str(args.log_dir)))
    finished = 0
    while finished < len(jobs):
        try:
            kind, event_stage, name, fraction = events.get(timeout=min(args.log_interval, 1))
            if kind == "error":
                raise RuntimeError(f"GPU {event_stage} 执行失败：\n{fraction}")
            if kind == "ready":
                logger.info("GPU %s 工作进程已启动，PID=%s", event_stage, name)
            elif event_stage == stage:
                fractions[name] = max(fractions[name], fraction)
                finished += kind == "done"
        except Empty:
            for worker in workers:
                if worker.exitcode is not None:
                    raise RuntimeError(f"工作进程 {worker.pid} 提前退出，退出码 {worker.exitcode}")
        if time.monotonic() - last_log >= args.log_interval or finished == len(jobs):
            log_progress(logger, split, title, fractions, weights, started)
            last_log = time.monotonic()
        status = {"split": split, "stage": stage, "completed_sequences": finished,
                  "total_sequences": len(jobs), "progress": fractions}
        (args.output_dir / split / "status.json").write_text(json.dumps(status, ensure_ascii=False, indent=2))


def evaluate_split(args, split, jobs, logger):
    """调用仓库自带 SoccerNetGS 评测器；HOTA 在这里即 GS-HOTA。"""
    import numpy as np
    sys.path.insert(0, str(REPO / "sn-trackeval"))
    import trackeval
    from trackeval import eval as evaluation

    root = args.output_dir / split
    fractions = {job["name"]: 0 for job in jobs}
    weights = {job["name"]: job["frames"] for job in jobs}
    started = time.monotonic()
    original = evaluation.eval_sequence

    def report_sequence(sequence, *positional, **keywords):
        result = original(sequence, *positional, **keywords)
        fractions[sequence] = 1
        log_progress(logger, split, "官方 GS-HOTA 评测", fractions, weights, started)
        return result

    evaluation.eval_sequence = report_sequence
    log_progress(logger, split, "官方 GS-HOTA 评测", fractions, weights, started)
    detail = args.log_dir / split / "evaluation.log"
    detail.parent.mkdir(parents=True, exist_ok=True)
    with detail.open("w") as stream, redirect_stdout(stream), redirect_stderr(stream):
        dataset = trackeval.datasets.SoccerNetGS({
            "GT_FOLDER": str(root / "ground_truth"),
            "TRACKERS_FOLDER": str(root / "predictions"),
            "OUTPUT_FOLDER": str(root / "evaluation"),
            "TRACKERS_TO_EVAL": ["broadcast2pitch"], "TRACKER_SUB_FOLDER": "",
            "SKIP_SPLIT_FOL": True, "SEQ_INFO": {job["name"]: None for job in jobs},
            "SPLIT_TO_EVAL": "valid" if split == "val" else split,
            "PRINT_CONFIG": False,
        })
        evaluator = trackeval.Evaluator({
            "USE_PARALLEL": False, "PRINT_CONFIG": False, "PRINT_RESULTS": False,
            "DISPLAY_LESS_PROGRESS": True, "PLOT_CURVES": False, "BREAK_ON_ERROR": True,
        })
        result, _ = evaluator.evaluate([dataset], [trackeval.metrics.HOTA(), trackeval.metrics.Identity()])
    evaluation.eval_sequence = original
    combined = result[dataset.get_name()]["broadcast2pitch"]["COMBINED_SEQ"]["person"]
    hota = combined["HOTA"]
    summary = {
        "split": split, "sequences": len(jobs), "frames": sum(weights.values()),
        "GS-HOTA": float(np.mean(hota["HOTA"]) * 100),
        "GS-DetA": float(np.mean(hota["DetA"]) * 100),
        "GS-AssA": float(np.mean(hota["AssA"]) * 100),
        "IDF1": float(combined["Identity"]["IDF1"] * 100),
    }
    (root / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    with zipfile.ZipFile(root / "submission.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for job in jobs:
            archive.write(job["prediction"], f"{job['name']}.json")
    logger.info("%s 结果：GS-HOTA %.3f，GS-DetA %.3f，GS-AssA %.3f，IDF1 %.3f",
                split, summary["GS-HOTA"], summary["GS-DetA"], summary["GS-AssA"], summary["IDF1"])
    return summary


def execute(args, config):
    """三个划分共用一组 GPU 工作进程，模型加载后可重复使用。"""
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.log_dir.mkdir(parents=True, exist_ok=True)
    # 同一个结果目录只允许一个主任务写入，防止重复启动造成交叉覆盖。
    lock = (args.output_dir / ".run.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    logger = logging.getLogger("baseline")
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    for handler in [logging.StreamHandler(), logging.FileHandler(args.log_dir / "pipeline.log")]:
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    sources = [REPO / name for name in [
        "kpts.py", "inference_soccernetGSR.py", "write_json_file_team.py",
        "IDATR/rmv_doub_bbox.py", "IDATR/gen_tracklets.py",
        "IDATR/refine_tracklets.py", "IDATR/create_court_file.py",
    ]] + sorted((ROOT / "runner").glob("*.py")) + sorted((REPO / "jersey_model").glob("*.py")) + [
        REPO / "utils/inference_precision.py", REPO / "utils/cuda_graph.py", ROOT / "run_baseline.py",
    ]
    semantic = {"config": config, "max_frames": args.max_frames, "data_dir": str(args.data_dir),
                "runtime": {name: version(name) for name in ["torch", "transformers", "peft", "bitsandbytes", "unsloth", "unsloth_zoo"]},
                "source_patch": hashlib.sha256(b"".join(p.read_bytes() for p in sources)).hexdigest()}
    if config["JERSEY_MODE"] == "CLIP" and config["CLIP"].get("BACKEND") == "tensorrt":
        semantic["runtime"].update({name: version(name) for name in ["torch-tensorrt", "tensorrt"]})
    fingerprint = hashlib.sha256(json.dumps(semantic, sort_keys=True).encode()).hexdigest()
    (args.output_dir / "run_config.json").write_text(json.dumps(semantic, ensure_ascii=False, indent=2) + "\n")
    logger.info("主进程 PID=%s；日志目录：%s", os.getpid(), args.log_dir)
    logger.info("推理与评测：%s；GPU %s；每卡检测 batch=%s；识别模型=%s；识别 batch=%s",
                " → ".join(args.splits), args.gpus, config["BATCH_SIZE"], config["JERSEY_MODE"],
                config[config["JERSEY_MODE"]]["BATCH_SIZE"])
    if config["JERSEY_MODE"] == "CLIP":
        logger.info("最终计算配置：YOLOX FP16=%s；CLIP FP16=%s；CLIP 后端=%s",
                    config["TRACKER"]["FP16"], config["CLIP"].get("FP16", False),
                    config["CLIP"].get("BACKEND", "torch"))
        logger.info("调度加速：YOLOX CUDA Graph=%s；CLIP CUDA Graph=%s；读图批=%s；预处理线程=%s；裁剪传输批=%s",
                    config["TRACKER"].get("CUDA_GRAPH", False), config["CLIP"].get("CUDA_GRAPH", False),
                    config.get("FRAME_BATCH_SIZE", config["BATCH_SIZE"]), config.get("PREPROCESS_WORKERS", 4),
                    config["CLIP"].get("PREFETCH_BATCH_SIZE", 32))
    context = mp.get_context("spawn")
    gpus, events, tasks = context.Queue(), context.Queue(), context.Queue()
    for gpu in args.gpus:
        gpus.put(gpu)
    summaries = {}
    workers = [context.Process(target=worker_loop,
               args=(gpus, events, tasks, config["TORCH_THREADS"])) for _ in args.gpus]
    for worker in workers:
        worker.start()
    try:
        for split in args.splits:
            jobs = prepare_split(args, split, fingerprint)
            logger.info("开始数据集 %s：%s 条序列，%s 帧", split, len(jobs), sum(job["frames"] for job in jobs))
            for stage, title in STAGES:
                run_phase(tasks, events, workers, jobs, stage, title, config, fingerprint, args, logger)
            summaries[split] = evaluate_split(args, split, jobs, logger)
            (args.output_dir / "summary.json").write_text(json.dumps(summaries, ensure_ascii=False, indent=2) + "\n")
    except BaseException:
        logger.exception("运行失败，已完成阶段保留，详细异常如下")
        for worker in workers:
            worker.terminate()
        raise
    else:
        for _ in workers:
            tasks.put(None)
    finally:
        for worker in workers:
            worker.join()
        for channel in [gpus, events, tasks]:
            channel.cancel_join_thread()
            channel.close()
    logger.info("所有划分运行完成；结果目录：%s", args.output_dir)
