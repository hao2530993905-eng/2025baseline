本目录运行 [SoccerNet 2025 冠军 SoccernetGSR](https://github.com/yinmayoo185/SoccernetGSR) 的推理与评测，使用作者发布的权重。

**当前采用 FP32 加速配置**

CLIP 和 YOLOX 都使用 FP32，关闭 FP16、TF32、TensorRT、torch.compile，以及会改变计算路径的融合注意力。启用确定性运算，同时保留下面这些加速：

| 策略 | 当前配置与作用 |
| --- | --- |
| CUDA Graphs | YOLOX、CLIP 都开启；重放原有 CUDA 运算，减少逐个启动 GPU 内核的开销，不融合算子、不降低精度 |
| 四卡并行和模型常驻 | 每张卡处理完整序列，模型跨序列复用 |
| 并行预处理 | PREPROCESS_WORKERS=4，多线程处理图片，保持每张图片的预处理和顺序 |
| 读图预取 | FRAME_BATCH_SIZE=16，读图批次与检测模型前向批次分开 |
| 分组传输、减少同步 | CLIP.PREFETCH_BATCH_SIZE=32，锁页内存异步传输，一组结果只回传 CPU 一次 |
| 颜色特征缓存 | 固定颜色文本特征只算一次 |
| calibration 复用 | 复用已完成的标定矩阵 |

YOLOX 模型前向 batch 保持 1，CLIP 的 FP32 模型前向 batch 为 32。读图、传输的批次不等于模型前向批次。批量与调度优化已经用同一组输入逐项验证，结果见下方。

保留四卡按序列并行、模型常驻、固定颜色文本特征缓存，以及已完成的 calibration 复用。正在运行的 LLaMA 任务继续使用它启动时的配置，本次没有停止或重启。

| 文件 | 来源和用途 |
| --- | --- |
| `SoccernetGSR/configs/config.yaml` | 作者原始配置，固定提交 dbfb65c05c847e8e50baa47aa91ace960cc5e600 |
| `configs/baseline.yaml` | 本机适配配置，模型路径、线程等按本机设置，检测/跟踪阈值来自作者；CLIP 和 YOLOX 默认 FP32 |
| `configs/clip_fast.yaml` | 当前 CLIP 精度优先配置，沿用原文件名；原生 PyTorch、FP32、CUDA Graphs、YOLOX batch 1、CLIP batch 32 |
| `configs/llama_fast.yaml` | 此前的 LLaMA 加速配置，本轮保留；运行中的任务也保留原配置 |

作者原项目在 LLaMA 分支就使用 Unsloth；CLIP 采用独立的视觉模型。

**完整启动命令，展示全部参数**

下面运行 test 全部 49 段、36,750 帧，复用 `outputs/` 中已有的 calibration。使用新的 FP32 结果目录，每次创建新的日志目录，日志直接在前台打印。

```bash
cd /data/sda/liuhao/Competition/baseline复现
BASELINE_RUN_LOG="$PWD/log/clip_fp32_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$BASELINE_RUN_LOG"
ln -sfn "$BASELINE_RUN_LOG" log/clip_latest

bash run_baseline.sh \
  --config configs/clip_fast.yaml \
  --data-dir resources/SN-GSR-2025 \
  --output-dir outputs_clip_fp32 \
  --log-dir "$BASELINE_RUN_LOG" \
  --splits test \
  --gpus 0,1,2,3 \
  --jersey-mode CLIP \
  --batch-size 1 \
  --jersey-batch-size 32 \
  --calibration-dir outputs \
  --log-interval 10 \
  --max-sequences 0 \
  --max-frames 0 \
  --set TRACKER.FP16=false CLIP.FP16=false CLIP.BACKEND=torch
```

| 参数 | 作用 |
| --- | --- |
| `--config` | 读取 YAML；当前 CLIP 使用 configs/clip_fast.yaml |
| `--data-dir` | SoccerNet 2025 数据根目录，包含 train、valid、test |
| `--output-dir` | 本次预测、中间结果和评测指标的目录 |
| `--log-dir` | 本次日志目录，示例按启动时间创建 |
| `--splits` | 运行的划分及顺序，例如 test 或 train val test；val 对应磁盘 valid |
| `--gpus` | 物理 GPU 编号；all 使用全部可见卡 |
| `--jersey-mode` | CLIP 或 LLAMA，未指定时读取 YAML |
| `--batch-size` | 每张 GPU 的检测批大小；当前为 1，未指定时读取 YAML |
| `--jersey-batch-size` | 每张 GPU 的 CLIP 模型前向批大小；当前为 32，未指定时读取 YAML |
| `--calibration-dir` | 复用此前结果根目录的标定矩阵，需来自相同图片、SFR 模型和模板，并与本次输出目录不同 |
| `--log-interval` | 每隔多少秒打印阶段进度 |
| `--max-sequences` | 每个划分最多运行多少段，0 为全部 |
| `--max-frames` | 每段最多运行多少帧，0 为全部 |
| `--set KEY=VALUE ...` | 覆盖 YAML；示例明确关闭两种模型的 FP16，并选择原生 PyTorch |
| `--help` | 查看参数帮助 |

跑三个划分时改为 `--splits train val test`。使用 `--calibration-dir` 时，该目录需要包含所有待跑序列的完整标定缓存；重新标定时去掉此参数。

**YAML 和命令行的优先级**

同一个参数出现多次时，优先级从高到低为：**独立命令行参数 > --set > YAML > 程序默认值**。

| 写法 | 最终检测 batch |
| --- | --- |
| YAML 中 BATCH_SIZE 为 1，命令行未指定 | 1 |
| 在上述 YAML 上增加 --set BATCH_SIZE=8 | 8 |
| 同时再增加 --batch-size 2 | 2 |

`--jersey-mode` 和 `--jersey-batch-size` 也遵循这个顺序。最终参数会保存到 `outputs_clip_fp32/run_config.json`，启动日志也会显示实际 batch、FP16 开关和后端。

旧命令中的 `--set TRACKER.FP16=true` 或 `CLIP.BACKEND=tensorrt` 会覆盖 YAML。请使用这里的新命令，明确写 false 和 torch。手动改变已验证的模型 batch 或选择编译后端后，需要重新验证结果。

**查看日志和停止流程**

```bash
tail -n 30 -F /data/sda/liuhao/Competition/baseline复现/log/clip_latest/pipeline.log
```

每张 GPU 的详细日志在 `log/clip_latest/test/tracking/gpu_0.log` 至 `gpu_3.log`。在启动终端按一次 **Ctrl+C**，会结束本次任务的全部 GPU 和读图进程。

最终指标在 `outputs_clip_fp32/test/summary.json`，实时进度在 `outputs_clip_fp32/test/status.json`。

**已验证的范围**

与相同 FP32 设置的作者原始检测、逐帧跟踪和逐目标 CLIP 方法对照：4 段、每段 16 帧，共 853 条观测，框、分数、角色、号码、颜色和球队等所有字段逐项一致，记录在 [audit/clip_fp32_graph_batch_reference_validation.json](audit/clip_fp32_graph_batch_reference_validation.json)。

同一批 128 张裁剪、仍在已有 LLaMA 占卡的条件下，CLIP 识别模块吞吐由约 31 张/秒提升到约 47 张/秒；两次都是 FP32。图片读取和裁剪、模型加载及 CUDA Graph 首次捕获不计入该识别计时。

四卡完整小样本流程也已验证；完整划分尚未完成对照，不能据此承诺所有输入都已验证。CLIP 检查点本身包含作者保存的 FP16 权重，当前将其转为 FP32 计算；对照基准是相同 FP32 设置的作者方法。

此前低精度、TensorRT 和编译实验的记录保留在 audit/ 中，当前默认配置关闭这些方案。更多资源信息见 [运行说明.md](运行说明.md)。
