已下载 SoccerNet 2025 GSR 冠军 KIST 的官方项目 [Broadcast2Pitch / SoccernetGSR](https://github.com/yinmayoo185/SoccernetGSR)。代码位于 [SoccernetGSR](SoccernetGSR/)，固定提交为 `dbfb65c05c847e8e50baa47aa91ace960cc5e600`。

2025 比赛使用短片段；整半场 Long Form 是 [2027 任务](https://github.com/SoccerNet/sn-gsr-2027)，其基线源自 2025 冠军。本目录下载的是冠军作者发布的原仓库，原仓库说明当前球场标定实现采用 WACV 版本，与早期 arXiv 版本略有不同。

**当前状态：** 模型已下载完成，已准备本目录独立兼容环境，并封装了 train → val → test 的推理与评测。`val` 对应数据目录的 `valid`。三个划分依次运行，每个划分内按序列分配到四张 GPU。

直接启动完整数据集：

```bash
cd /data/sda/liuhao/Competition
mkdir Competition/baseline复现/log/test
bash Competition/baseline复现/run_baseline.sh \
  --splits test --gpus 0,1,2,3 \
  --jersey-mode LLAMA --batch-size 16 --log-interval 10 --log-dir Competition/baseline复现/log/test
```

查看各阶段剩余时长：

```bash
tail -n 30 -F /data/sda/liuhao/Competition/baseline复现/log/pipeline.log
```

预测、评测和中间结果分别保存在 `outputs/train/`、`outputs/val/`、`outputs/test/`；每个划分有 `summary.json`，总汇总为 `outputs/summary.json`。日志统一保存在 `log/`。同一配置重复启动可跳过已完成的序列阶段。

完整命令、所有参数及验证范围见 [运行说明.md](运行说明.md)。初次资源检查记录见 [资源核查.md](资源核查.md)，当前下载状态见 [audit/download_completion.json](audit/download_completion.json)。

| 目录或文件 | 内容 |
| --- | --- |
| `SoccernetGSR/` | 冠军 Git 仓库；本地兼容修改见 `runtime.patch` |
| `resources/weights` | 四个视觉任务权重、LLaMA 基础模型和 LoRA、EfficientNet 初始化权重及 Qwen 模型 |
| `resources/ViT-L-14.pt` | 已有的 CLIP 主干，SHA256 与官方一致 |
| `resources/SN-GSR-2025` | train、valid、test、challenge 均可访问；新增的三个划分链接到 `/data/sdb/yujia/soccernet-2025/` |
| `resources/SN-GSR-2027` | 2027 长时挑战数据，74,002 帧已解压 |
| `source.json` | 仓库来源、提交和软链接目标 |
| `audit/` | 模型加载结果、依赖清单、数据统计及官方模型元数据 |

封装入口使用独立工作目录，图片通过软链接读取，标定矩阵和轨迹写在 `outputs/` 下。

**模型下载命令记录**

下面的命令下载 LoRA 的 8 个文件、固定版本的 LLaMA 11B Vision 4bit 基础模型，以及 EfficientNet 初始化权重。文件直接保存在 sdb 上 Qwen 的同级目录。脚本支持断点续传；基础模型的两个权重分片会核对官方 SHA256，EfficientNet 会核对官方哈希前缀。

```bash
nohup /data/sdb/yujia/conda-envs/soccernet-gsr/bin/python -u \
  /data/sda/liuhao/Competition/baseline复现/scripts/download_missing_models.py \
  --weights-dir /data/sdb/yujia/soccernet-2027/sn-gsr-2027/baselines/checkpoints \
  > /data/sda/liuhao/Competition/baseline复现/logs/download_models.log 2>&1 &
```

| 参数 | 作用 |
| --- | --- |
| `--weights-dir` | 模型保存目录，默认就是上述 sdb 实际目录 |

在另一个终端查看下载进度，日志包含逐文件进度条、速度和预计剩余时间：

```bash
tail -n 30 -f /data/sda/liuhao/Competition/baseline复现/logs/download_models.log
```

模型已经下载完成，当前封装所需的依赖、导入路径和本地加载配置也已接好。
