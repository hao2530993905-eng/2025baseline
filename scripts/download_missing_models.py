"""下载冠军原版缺少的三个模型资源，文件统一放在 Qwen 所在的权重目录。"""

import argparse
import hashlib
from pathlib import Path

import gdown
from huggingface_hub import snapshot_download


LLAMA_ID = "unsloth/Llama-3.2-11B-Vision-Instruct-unsloth-bnb-4bit"
LLAMA_REVISION = "4c5458f0d13e856b02c16daf7d39596070dfbe07"
DRIVE_FILES = {
    "adapter_config.json": "1T6WjbnQN4no7lOHnZX7RZgyuqCN2wV1o",
    "chat_template.json": "1m24SyVDMfz864SaegyeBIvfEH_FLKJdX",
    "preprocessor_config.json": "1g7Anx1Whks_q9FjWlKTPtiHjX3upsmZp",
    "README.md": "1pQNYqaeAMdq1ifyDinnhwb5uRDVnLvRf",
    "special_tokens_map.json": "1n8XT9_f4PnUDY1YHnwnGd1uq-_fGniI7",
    "tokenizer.json": "1iZ42u6Q4ZTFqZpzgRvVDKVMtl7nQXdIa",
    "tokenizer_config.json": "1HLlO-jyQsY09OnpBypnb6YTePmTn124h",
    "adapter_model.safetensors": "1NTXv08AZQ4qjaHiZ27yZhb7zAhcDkrzy",
}
SHARD_SHA256 = {
    "model-00001-of-00002.safetensors":
        "afad208b9b805474e7f5d8de82043cf970f6e799c0b655cd6c6e522b9371e618",
    "model-00002-of-00002.safetensors":
        "fc63401a455ef422970874eabac70ebf6380eb565c592341c4932092f569f720",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--weights-dir", type=Path,
        default=Path("/data/sdb/yujia/soccernet-2027/sn-gsr-2027/baselines/checkpoints"),
        help="统一权重目录，默认与现有 Qwen 模型同级",
    )
    args = parser.parse_args()
    weights = args.weights_dir.resolve()
    adapter = weights / "lora_model_jersey_role_soccernet"
    adapter.mkdir(parents=True, exist_ok=True)

    # 使用作者公布的八个文件，避免整目录下载时重复下载已有视觉模型。
    print(f"下载目录：{weights}", flush=True)
    print("[1/3] 下载 LLaMA 球衣识别 LoRA", flush=True)
    for name, file_id in DRIVE_FILES.items():
        gdown.download(
            id=file_id, output=str(adapter / name), resume=True,
            use_cookies=False, quiet=False,
        )

    # 固定已核查过的基础模型版本；Hugging Face 会保留未完成分片以便续传。
    print("[2/3] 下载 LLaMA 11B Vision 4bit 基础模型，约 7.93 GB", flush=True)
    llama = weights / LLAMA_ID.split("/")[-1]
    snapshot_download(
        repo_id=LLAMA_ID, revision=LLAMA_REVISION,
        local_dir=llama, max_workers=4,
    )
    print("核对两个基础模型分片的官方 SHA256……", flush=True)
    for name, expected in SHARD_SHA256.items():
        with (llama / name).open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        assert actual == expected, f"{name} SHA256 不一致"
        print(f"校验通过：{name}", flush=True)

    # 保存到统一权重目录；文件名中的哈希前缀来自 torchvision 官方定义。
    print("[3/3] 下载 EfficientNet ImageNet 初始化权重，约 86.72 MB", flush=True)
    efficientnet = weights / "efficientnet_v2_s-dd5fe13b.pth"
    gdown.download(
        url=f"https://download.pytorch.org/models/{efficientnet.name}",
        output=str(efficientnet), resume=True, use_cookies=False, quiet=False,
    )
    with efficientnet.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    assert digest.startswith("dd5fe13b"), "EfficientNet SHA256 前缀不一致"
    print(f"三个模型资源已下载完成并保存在：{weights}", flush=True)


if __name__ == "__main__":
    main()
