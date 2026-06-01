# finetune_tibetan.py
import os
import re
import shutil
import json
import argparse
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import librosa
import torch
import pandas as pd
from torch.utils.data import Dataset
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim import AdamW
from tqdm import tqdm
from qwen_asr import Qwen3ASRModel
from transformers import GenerationConfig

# ========== 显存碎片修复 ==========
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# ========== 限制使用 0,1,2 号 GPU ==========
os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2"
WORLD_SIZE = 3  # 使用 3 张 GPU


# ========== DDP 初始化 ==========
def setup(rank, world_size):
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12363'

    import torch.distributed as dist
    dist.init_process_group("nccl", rank=rank, world_size=world_size)

    torch.cuda.set_device(rank)


def cleanup():
    import torch.distributed as dist
    dist.destroy_process_group()


def patch_outer_forward(model):
    """给 model 添加 forward 方法，调用 thinker.forward"""
    cls = model.__class__

    if getattr(cls, "_forward_patched", False):
        return

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        input_features=None,
        feature_attention_mask=None,
        labels=None,
        **kwargs,
    ):
        return self.thinker.forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            input_features=input_features,
            feature_attention_mask=feature_attention_mask,
            labels=labels,
            **kwargs,
        )

    cls.forward = forward
    cls._forward_patched = True


def load_audio(path: str, sr: int = 16000):
    wav, _ = librosa.load(path, sr=sr, mono=True)
    return wav


def build_prefix_messages(prompt: str, audio_array):
    return [
        {"role": "system", "content": prompt or ""},
        {"role": "user", "content": [{"type": "audio", "audio": audio_array}]},
    ]


def make_preprocess_fn(processor):
    def _preprocess(row: Dict[str, Any]) -> Dict[str, Any]:
        prompt = row.get("prompt", "")

        dummy_audio = None

        prefix_msgs = build_prefix_messages(prompt, dummy_audio)

        prefix_text = processor.apply_chat_template(
            [prefix_msgs],
            add_generation_prompt=True,
            tokenize=False
        )[0]

        return {
            "prompt": prompt,
            "audio": row["audio"],
            "target": row["text"],
            "prefix_text": prefix_text,
        }

    return _preprocess


@dataclass
class DataCollatorForQwen3ASRFinetuning:
    processor: Any
    sampling_rate: int = 16000

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        audio_paths = [f["audio"] for f in features]
        prefix_texts = [f["prefix_text"] for f in features]
        targets = [f["target"] for f in features]

        eos = self.processor.tokenizer.eos_token or ""
        full_texts = [pfx + tgt + eos for pfx, tgt in zip(prefix_texts, targets)]

        audios = [load_audio(p, sr=self.sampling_rate) for p in audio_paths]

        # ========= 修复 OOM：限制长度 =========
        full_inputs = self.processor(
            text=full_texts,
            audio=audios,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=4096,
        )

        prefix_inputs = self.processor(
            text=prefix_texts,
            audio=audios,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=4096,
        )

        prefix_lens = prefix_inputs["attention_mask"].sum(dim=1).tolist()

        labels = full_inputs["input_ids"].clone()

        for i, pl in enumerate(prefix_lens):
            labels[i, :pl] = -100

        pad_id = self.processor.tokenizer.pad_token_id

        if pad_id is not None:
            labels[labels == pad_id] = -100

        full_inputs["labels"] = labels

        return full_inputs


class TibetanASRDataset(Dataset):
    def __init__(self, df, prompt=""):
        self.df = df.reset_index(drop=True)
        self.prompt = prompt

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        return {
            "audio": row['audio'],
            "text": row['text'],
            "prompt": self.prompt,
        }


def run(rank, world_size, args):
    setup(rank, world_size)

    device = torch.device(f"cuda:{rank}")

    is_main = (rank == 0)

    if is_main:
        print("=" * 60)
        print("藏语 ASR 全参数微调")
        print("=" * 60)
        print(f"设备: {device}")
        print(f"总 GPU 数量: {world_size}")
        print(f"使用数据比例: {args.data_fraction * 100}%")

    # ========== 加载数据 ==========
    csv_path = "/data/dataset/tibetan_dataset/processed_merge_all/U-Tsang/qwen3_asr_train_split.csv"

    df = pd.read_csv(csv_path)[['audio', 'text']]

    total_samples = len(df)

    if is_main:
        print(f"总数据量: {total_samples}")

    if args.data_fraction < 1.0:
        df = df.sample(frac=args.data_fraction, random_state=42)

        if is_main:
            print(f"实际使用数据量: {len(df)} ({args.data_fraction * 100:.0f}%)")

    train_df = df.sample(frac=0.9, random_state=42)
    val_df = df.drop(train_df.index)

    if is_main:
        print(f"训练数据量: {len(train_df)}")
        print(f"验证数据量: {len(val_df)}")

    # ========== 加载模型 ==========
    if is_main:
        print("\n加载模型...")

    use_bf16 = (
        torch.cuda.is_available()
        and torch.cuda.get_device_capability(0)[0] >= 8
    )

    dtype = torch.bfloat16 if use_bf16 else torch.float16

    if is_main:
        print(f"使用精度: {dtype}")

    asr_wrapper = Qwen3ASRModel.from_pretrained(
        args.model_path,
        dtype=dtype,
        device_map=None,
    )

    model = asr_wrapper.model
    processor = asr_wrapper.processor

    # ========= 修复 OOM：开启 checkpoint =========
    model.gradient_checkpointing_enable()
    model.config.use_cache = False

    patch_outer_forward(model)

    model.generation_config = GenerationConfig.from_model_config(model.config)

    # ========== 预处理数据 ==========
    preprocess_fn = make_preprocess_fn(processor)

    # ========== 创建数据集和采样器 ==========
    train_dataset = TibetanASRDataset(train_df)
    val_dataset = TibetanASRDataset(val_df)

    train_sampler = DistributedSampler(
        train_dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=True
    )

    val_sampler = DistributedSampler(
        val_dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=False
    )

    collator = DataCollatorForQwen3ASRFinetuning(
        processor=processor,
        sampling_rate=16000
    )

    # ========== 优化器 ==========
    optimizer = AdamW(model.parameters(), lr=args.lr)

    # 全部参数都训练
    for param in model.parameters():
        param.requires_grad = True

    model = model.to(device)

    model = DDP(
        model,
        device_ids=[rank],
        find_unused_parameters=False
    )

    model.train()

    # ========== 训练配置 ==========
    batch_size = args.batch_size
    grad_accum_steps = args.grad_acc

    autocast = torch.cuda.amp.autocast

    num_epochs = args.epochs
    save_path = args.output_dir

    if is_main:
        print(f"\nBatch size per GPU: {batch_size}")
        print(f"梯度累积步数: {grad_accum_steps}")
        print(f"等效总 batch_size: {batch_size * grad_accum_steps * world_size}")
        print(f"学习率: {args.lr}")
        print(f"训练轮数: {num_epochs}")
        print(f"词表大小: {len(processor.tokenizer)} (不扩展)")
        print("\n开始训练...")

    global_step = 0

    for epoch in range(num_epochs):
        train_sampler.set_epoch(epoch)

        total_loss = 0

        train_indices = list(train_sampler)

        num_batches = (len(train_indices) + batch_size - 1) // batch_size

        progress = (
            tqdm(range(num_batches), desc=f"Epoch {epoch+1} 训练")
            if is_main else range(num_batches)
        )

        optimizer.zero_grad()

        for batch_idx in progress:
            start = batch_idx * batch_size
            end = min(start + batch_size, len(train_indices))

            indices = train_indices[start:end]

            # 获取原始数据并预处理
            batch_raw = [preprocess_fn(train_df.iloc[i]) for i in indices]

            inputs = collator(batch_raw)

            # 移动到设备
            inputs = {
                k: v.to(device) if isinstance(v, torch.Tensor) else v
                for k, v in inputs.items()
            }

            labels = inputs.pop("labels")

            with autocast():
                outputs = model(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs["attention_mask"],
                    input_features=inputs["input_features"],
                    feature_attention_mask=inputs["feature_attention_mask"],
                    labels=labels,
                )

                loss = outputs.loss / grad_accum_steps

            is_last_accum = (
                ((batch_idx + 1) % grad_accum_steps == 0)
                or ((batch_idx + 1) == num_batches)
            )

            # ========= 修复 OOM：no_sync 修正 =========
            if not is_last_accum:
                with model.no_sync():
                    loss.backward()
            else:
                loss.backward()

            total_loss += loss.item() * grad_accum_steps

            if is_last_accum:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=1.0
                )

                optimizer.step()

                optimizer.zero_grad()

                global_step += 1

                if is_main and global_step % args.save_steps == 0:
                    _save_checkpoint(
                        model,
                        processor,
                        save_path,
                        global_step,
                        args.model_path
                    )

            if is_main:
                progress.set_postfix({
                    "loss": f"{loss.item() * grad_accum_steps:.4f}"
                })

            # ========= 修复 OOM：主动释放显存 =========
            del outputs
            del loss
            del labels
            del inputs

            if batch_idx % 10 == 0:
                torch.cuda.empty_cache()

        avg_loss = torch.tensor(total_loss / num_batches).to(device)

        import torch.distributed as dist

        dist.all_reduce(avg_loss, op=dist.ReduceOp.AVG)

        if is_main:
            print(f"Epoch {epoch+1} 训练平均 Loss: {avg_loss.item():.4f}")

        # ========= epoch 结束释放显存 =========
        import gc

        gc.collect()

        torch.cuda.empty_cache()

        torch.cuda.synchronize(rank)

        torch.cuda.reset_peak_memory_stats(rank)

    # ========== 保存最终模型 ==========
    if is_main:
        print(f"\n保存最终模型到: {save_path}")

        _save_checkpoint(
            model,
            processor,
            save_path,
            "final",
            args.model_path
        )

        print("训练完成！")

    cleanup()


def _save_checkpoint(model, processor, output_dir, step, base_model_path):
    """保存 checkpoint，复制必要的 HF 文件"""

    save_dir = os.path.join(output_dir, f"checkpoint-{step}")

    os.makedirs(save_dir, exist_ok=True)

    # 保存模型权重
    model.module.save_pretrained(save_dir)

    processor.save_pretrained(save_dir)

    # 复制必要的配置文件
    required_files = [
        "config.json",
        "generation_config.json",
        "preprocessor_config.json",
        "processor_config.json",
        "tokenizer_config.json",
        "tokenizer.json",
        "special_tokens_map.json",
        "chat_template.json",
        "merges.txt",
        "vocab.json",
    ]

    for fn in required_files:
        src = os.path.join(base_model_path, fn)

        if os.path.exists(src):
            shutil.copy2(src, os.path.join(save_dir, fn))

    if step == "final":
        print(f"最终模型保存: {save_dir}")
    else:
        print(f"Checkpoint saved: {save_dir}")


def test_inference(args):
    """测试微调后的模型"""

    print("\n" + "=" * 60)
    print("测试微调后模型推理")
    print("=" * 60)

    use_bf16 = (
        torch.cuda.is_available()
        and torch.cuda.get_device_capability(0)[0] >= 8
    )

    dtype = torch.bfloat16 if use_bf16 else torch.float16

    asr_wrapper = Qwen3ASRModel.from_pretrained(
        args.output_dir,
        dtype=dtype,
        device_map="auto",
    )

    model = asr_wrapper.model
    processor = asr_wrapper.processor

    model.eval()

    test_audio_path = "/data/dataset/tibetan_dataset/processed_merge_all/Amdo/wavs/1__ARBD.wav"

    if os.path.exists(test_audio_path):
        audio = load_audio(test_audio_path)

        prefix_msgs = build_prefix_messages("", audio)

        prefix_text = processor.apply_chat_template(
            [prefix_msgs],
            add_generation_prompt=True,
            tokenize=False
        )[0]

        inputs = processor(
            text=[prefix_text],
            audio=[audio],
            return_tensors="pt",
            padding=True,
        ).to("cuda:0" if torch.cuda.is_available() else "cpu")

        with torch.no_grad():
            generated_ids = model.generate(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                input_features=inputs["input_features"],
                feature_attention_mask=inputs["feature_attention_mask"],
                max_new_tokens=128,
                do_sample=False,
            )

        text = processor.tokenizer.decode(
            generated_ids[0],
            skip_special_tokens=True
        )

        print(f"识别结果: {text}")

    else:
        print(f"测试音频不存在: {test_audio_path}")


def parse_args():
    p = argparse.ArgumentParser("藏语 ASR 全参数微调")

    p.add_argument(
        "--model_path",
        type=str,
        default="/root/niuqiufei/Qwen3-ASR-0.6B"
    )

    p.add_argument(
        "--output_dir",
        type=str,
        default="./tibetan_asr_finetuned"
    )

    p.add_argument(
        "--data_fraction",
        type=float,
        default=0.1
    )

    p.add_argument(
        "--batch_size",
        type=int,
        default=1
    )

    p.add_argument(
        "--grad_acc",
        type=int,
        default=4
    )

    p.add_argument(
        "--lr",
        type=float,
        default=2e-5
    )

    p.add_argument(
        "--epochs",
        type=int,
        default=1
    )

    p.add_argument(
        "--save_steps",
        type=int,
        default=500
    )

    p.add_argument(
        "--test_only",
        action="store_true"
    )

    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if args.test_only:
        test_inference(args)

    else:
        print(f"\n{'=' * 60}")

        if args.data_fraction < 1.0:
            print(f"使用 {args.data_fraction * 100:.0f}% 数据测试训练流程")
        else:
            print("使用全量数据正式训练")

        print(f"{'=' * 60}\n")

        import torch.multiprocessing as mp

        mp.spawn(
            run,
            args=(WORLD_SIZE, args),
            nprocs=WORLD_SIZE,
            join=True
        )

        if args.data_fraction < 1.0:
            print(
                "\n训练测试完成！如需正式训练请运行: "
                "python finetune_tibetan.py --data_fraction 1.0"
            )
        else:
            test_inference(args)
