"""每张 GPU 常驻一个进程，按原版顺序执行各个阶段。"""

from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
import json
import os
import shutil
import sys
import time
import traceback

from . import progress


ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / "SoccernetGSR"
EVENTS = None
PIPELINE = None
GPU = None
STAGES = [
    ("calibration", "球场标定"),
    ("tracking", "检测跟踪与球衣识别"),
    ("deduplicate", "移除重复观测"),
    ("tracklets", "提取轨迹外观特征"),
    ("refine", "身份轨迹细化"),
    ("project", "投影到球场"),
    ("export", "导出预测"),
]


def initialize_worker(gpus, events, threads):
    """先分配物理 GPU，再导入 PyTorch，避免多个进程占用同一张卡。"""
    global EVENTS, GPU
    GPU = gpus.get()
    EVENTS = events
    os.environ["CUDA_VISIBLE_DEVICES"] = str(GPU)
    # Unsloth 会生成 Python 文件；每个工作进程独占目录，避免四卡写同一个文件。
    # 加上进程号也避开上次 Ctrl+C 时可能尚未写完的生成文件。
    os.environ["UNSLOTH_COMPILE_LOCATION"] = str(ROOT / "cache/unsloth" / f"gpu_{GPU}_{os.getpid()}")
    os.chdir(REPO)
    sys.path[:0] = [str(REPO), str(REPO / "IDATR")]
    from utils.inference_precision import configure_inference
    configure_inference()
    import torch
    torch.set_num_threads(threads)


def worker_loop(gpus, events, tasks, threads):
    """常驻进程保留模型；把异常传回主进程，避免任务失败后继续空等。"""
    try:
        initialize_worker(gpus, events, threads)
        events.put(("ready", GPU, os.getpid(), 0))
        while task := tasks.get():
            job, stage, config, fingerprint, log_dir = task
            name = run_stage(job, stage, config, fingerprint, log_dir)
            events.put(("done", stage, name, 1))
    except Exception:
        events.put(("error", GPU, "", traceback.format_exc()))
        raise


def run_stage(job, stage, config, fingerprint, log_dir):
    """一个任务处理一条序列；完成标记用于相同配置的断点续跑。"""
    global PIPELINE
    import torch
    import yaml

    work = Path(job["work"])
    marker = work / f".{stage}.done.json"
    if marker.exists() and json.loads(marker.read_text())["fingerprint"] == fingerprint:
        return job["name"]

    config = dict(config)
    config.update(DATA_DIR=str(work.parent.parent), DATA_SETS=[work.parent.name],
                  NUM_FRAMES=job["frames"], IMG_SAVE_DIR=str(work))
    last_report = 0

    def report(count, total, description):
        nonlocal last_report
        # 标定的第一轮只是读取图片清单，不把它误算为模型推理已完成。
        accepted = {
            "calibration": "Processing frames",
            "tracking": "Processing img1",
            "deduplicate": "Removing duplicates",
            "tracklets": "Extracting tracklet features",
        }
        now = time.monotonic()
        if description == accepted.get(stage) and (now - last_report >= 1 or count == total):
            EVENTS.put(("progress", stage, job["name"], count / total))
            last_report = now

    progress.REPORT = report
    log = Path(log_dir) / job["split"] / stage / f"gpu_{GPU}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", buffering=1) as stream, redirect_stdout(stream), redirect_stderr(stream):
        print(f"开始 {job['name']}，物理 GPU {GPU}，共 {job['frames']} 帧", flush=True)
        torch.manual_seed(config["SEED"])
        config_path = work / "config.yaml"
        config_path.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False))
        if stage == "calibration":
            import kpts
            kpts.tqdm = progress.ProgressBar
            kpts.predict(
                img_path=str(work / "img1"), result_dir=str(work),
                checkpoints=config["SFR"]["MODEL_PATH"],
                template_image=config["SFR"]["TEMPLATE_PATH"],
                template_npy=config["SFR"]["KPTS_PATH"],
                save_viz=False, verbose=True, num_workers=config["NUM_WORKERS"],
            )
        elif stage == "tracking":
            # 必须在 transformers、PEFT 之前导入，Unsloth 才能完整替换推理实现。
            if config["JERSEY_MODE"] == "LLAMA":
                import unsloth
            import inference_soccernetGSR as inference
            inference.tqdm = progress.ProgressBar
            if PIPELINE is None:
                PIPELINE = inference.GSRPipeline(config, torch.device("cuda:0"))
            PIPELINE.cfg = config
            tracks, _ = PIPELINE.process_video(
                str(work / "img1"), str(work), batch_size=config["BATCH_SIZE"],
            )
            tracks = inference.unify_team_assignments(tracks)
            tracks["frame"] = tracks["frame"].astype(str).str.zfill(6)
            tracks.to_csv(work / f"interpolate_{job['name']}.txt", index=False, header=False)
        elif stage == "deduplicate":
            import rmv_doub_bbox
            rmv_doub_bbox.tqdm = progress.ProgressBar
            rmv_doub_bbox.remove_double_bbox(single_sequence_config(config, job), config["DATA_SETS"])
        elif stage == "tracklets":
            import gen_tracklets
            gen_tracklets.tqdm = progress.ProgressBar
            gen_tracklets.generate_tracklets(single_sequence_config(config, job), config["DATA_SETS"])
        elif stage == "refine":
            import refine_tracklets
            refine_tracklets.tqdm = progress.ProgressBar
            refine_tracklets.refine_tracklets(single_sequence_config(config, job), config["DATA_SETS"])
        elif stage == "project":
            import create_court_file
            create_court_file.post_process(single_sequence_config(config, job), work.parent.name)
        elif stage == "export":
            import write_json_file_team
            labels = json.loads(Path(job["labels"]).read_text())
            image_ids = {int(Path(image["file_name"]).stem): image["image_id"] for image in labels["images"]}
            write_json_file_team.main(str(work / "img1"), str(work), job["name"], image_ids)
            destination = Path(job["prediction"])
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(work / f"{job['name']}.json", destination)
        print(f"完成 {job['name']} / {stage}", flush=True)
    marker.write_text(json.dumps({"fingerprint": fingerprint}) + "\n")
    return job["name"]


def single_sequence_config(config, job):
    """让原版批处理函数只看到当前任务，防止四卡重复处理同一序列。"""
    config = dict(config)
    config["SEQUENCES"] = [job["name"]]
    return config
