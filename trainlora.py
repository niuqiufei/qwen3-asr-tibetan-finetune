# finetune_lora_tibetan.py
import pandas as pd
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.utils.data import Dataset
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim import AdamW
from peft import LoraConfig, get_peft_model, TaskType
from qwen_asr import Qwen3ASRModel
from tqdm import tqdm
import librosa
import os
import json
import gc

# ========== 显存碎片修复 ==========
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True,max_split_size_mb:512"

# ========== 限制使用 0,1,2 号 GPU ==========
os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2"
WORLD_SIZE = 3  # 使用 3 张 GPU

# ========== 数据比例配置 ==========
DATA_FRACTION = 0.1  # 使用 20% 数据（约 3 万条）

# ==================== 0. DDP 初始化 ====================
def setup(rank, world_size):
    """初始化分布式环境"""
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12362'
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)

def cleanup():
    """销毁分布式环境"""
    dist.destroy_process_group()

# ==================== 1. 扩展藏语词表 ====================
def extend_tokenizer_for_tibetan(processor, tibetan_texts=None):
    """
    扩展 tokenizer 以支持藏文字符
    藏文 Unicode 范围: U+0F00 - U+0FFF
    """
    tokenizer = processor.tokenizer
    
    # 收集所有藏文字符
    tibetan_chars = set()
    
    # 如果提供了藏语文本，从中提取字符
    if tibetan_texts:
        for text in tibetan_texts:
            if isinstance(text, str):
                for char in text:
                    if '\u0F00' <= char <= '\u0FFF':
                        tibetan_chars.add(char)
    
    # 如果没有提供文本，添加常用藏文字符
    if not tibetan_chars:
        for code in range(0x0F00, 0x0F80):
            tibetan_chars.add(chr(code))
    
    print(f"发现 {len(tibetan_chars)} 个藏文字符")
    
    # 添加新 token
    new_tokens = list(tibetan_chars)
    num_added = tokenizer.add_tokens(new_tokens)
    print(f"成功添加 {num_added} 个新 token")
    
    return tokenizer

# ==================== 2. 数据集 ====================
class TibetanASRDataset(Dataset):
    def __init__(self, df, sr=16000):
        self.df = df.reset_index(drop=True)
        self.sr = sr
    
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        audio, _ = librosa.load(row['audio'], sr=self.sr)
        return {"audio": audio, "text": row['text']}

# ==================== 3. 整理函数 ====================
def collate_fn(batch, processor, device):
    audios = [item["audio"] for item in batch]
    texts = [item["text"] for item in batch]
    
    inputs = processor(
        text=texts,
        audio=audios,
        sampling_rate=16000,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=512,
    )
    
    return {k: v.to(device) if isinstance(v, torch.Tensor) else v 
            for k, v in inputs.items()}

# ==================== 4. 训练函数 ====================
def run(rank, world_size, data_fraction=DATA_FRACTION):
    """每个 GPU 上运行的训练函数"""
    setup(rank, world_size)
    
    device = torch.device(f"cuda:{rank}")
    is_main = (rank == 0)
    
    if is_main:
        print("=" * 60)
        print("藏语 ASR 微调训练")
        print("=" * 60)
        print(f"设备: {device}")
        print(f"总 GPU 数量: {world_size}")
        print(f"使用数据比例: {data_fraction * 100}%")
    
    # ========== 加载数据 ==========
    csv_path = "/data/dataset/tibetan_dataset/processed_merge_all/Amdo/qwen3_asr_train.csv"
    df = pd.read_csv(csv_path)[['audio', 'text']]
    
    total_samples = len(df)
    if is_main:
        print(f"总数据量: {total_samples}")
    
    # 使用指定比例的数据
    if data_fraction < 1.0:
        df = df.sample(frac=data_fraction, random_state=42)
        if is_main:
            print(f"实际使用数据量: {len(df)} ({data_fraction * 100:.0f}%)")
    
    # 分割训练集和验证集（90% 训练，10% 验证）
    train_df = df.sample(frac=0.9, random_state=42)
    val_df = df.drop(train_df.index)
    
    if is_main:
        print(f"训练数据量: {len(train_df)}")
        print(f"验证数据量: {len(val_df)}")
    
    # ========== 加载模型 ==========
    if is_main:
        print("\n加载模型...")
    
    qwen_model = Qwen3ASRModel.from_pretrained("/root/niuqiufei/Qwen3-ASR-0.6B")
    processor = qwen_model.processor
    model = qwen_model.model.thinker
    
    # ========== 扩展藏语词表 ==========
    if is_main:
        print("\n扩展藏语词表...")
    
    # 收集所有藏语文本
    all_texts = train_df['text'].tolist() + val_df['text'].tolist()
    tokenizer = extend_tokenizer_for_tibetan(processor, all_texts)
    
    # 调整模型 embedding 层大小
    model.resize_token_embeddings(len(tokenizer))
    if is_main:
        print(f"Embedding 层已扩展到 {len(tokenizer)}")
    
    model = model.to(device)
    
    # ========== 配置 LoRA ==========
    if is_main:
        print("\n配置 LoRA...")
    
    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    
    model = get_peft_model(model, lora_config)
    model = DDP(model, device_ids=[rank], find_unused_parameters=True)
    
    if is_main:
        model.module.print_trainable_parameters()
    
    # ========== 创建数据集 ==========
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
    
    # ========== 优化器和训练配置 ==========
    optimizer = AdamW(model.parameters(), lr=5e-5)
    model.train()
    
    batch_size = 1
    grad_accum_steps = 2
    scaler = torch.cuda.amp.GradScaler()
    autocast = torch.cuda.amp.autocast
    
    num_epochs = 1
    save_path = "./tibetan_asr_lora"
    
    if is_main:
        print(f"\nbatch_size per GPU: {batch_size}")
        print(f"梯度累积步数: {grad_accum_steps}")
        print(f"等效总 batch_size: {batch_size * grad_accum_steps * world_size}")
        print(f"训练轮数: {num_epochs}")
        print("\n开始训练...")
    
    for epoch in range(num_epochs):
        train_sampler.set_epoch(epoch)
        
        # ========== 训练阶段 ==========
        total_loss = 0
        train_indices = list(train_sampler)
        num_batches = (len(train_indices) + batch_size - 1) // batch_size
        
        progress = tqdm(range(num_batches), desc=f"Epoch {epoch+1} 训练") if is_main else range(num_batches)
        
        optimizer.zero_grad()
        
        for batch_idx in progress:
            start = batch_idx * batch_size
            end = min(start + batch_size, len(train_indices))
            indices = train_indices[start:end]
            batch_data = [train_dataset[i] for i in indices]
            
            inputs = collate_fn(batch_data, processor, device)
            labels = inputs['input_ids'].clone()
            
            with autocast():
                outputs = model(
                    input_ids=inputs['input_ids'],
                    attention_mask=inputs['attention_mask'],
                    input_features=inputs['input_features'],
                    feature_attention_mask=inputs['feature_attention_mask'],
                    labels=labels,
                )
                loss = outputs.loss / grad_accum_steps
            
            is_last_accum = ((batch_idx + 1) % grad_accum_steps == 0) or ((batch_idx + 1) == num_batches)
            
            if is_last_accum:
                scaler.scale(loss).backward()
            else:
                with model.no_sync():
                    scaler.scale(loss).backward()
            
            total_loss += loss.item() * grad_accum_steps
            
            if is_last_accum:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
            
            if is_main:
                progress.set_postfix({"loss": f"{loss.item() * grad_accum_steps:.4f}"})
        
        avg_train_loss = torch.tensor(total_loss / num_batches).to(device)
        dist.all_reduce(avg_train_loss, op=dist.ReduceOp.AVG)
        
        if is_main:
            print(f"Epoch {epoch+1} 训练平均 Loss: {avg_train_loss.item():.4f}")
        
        # ========== 清理显存 ==========
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize(rank)
        
        # ========== 验证阶段 ==========
        if len(val_dataset) > 0:
            model.eval()
            val_total_loss = 0
            val_indices = list(val_sampler)
            num_val_batches = (len(val_indices) + batch_size - 1) // batch_size
            
            val_progress = tqdm(range(num_val_batches), desc=f"Epoch {epoch+1} 验证") if is_main else range(num_val_batches)
            
            with torch.no_grad():
                for batch_idx in val_progress:
                    start = batch_idx * batch_size
                    end = min(start + batch_size, len(val_indices))
                    indices = val_indices[start:end]
                    batch_data = [val_dataset[i] for i in indices]
                    
                    inputs = collate_fn(batch_data, processor, device)
                    labels = inputs['input_ids'].clone()
                    
                    with autocast():
                        outputs = model(
                            input_ids=inputs['input_ids'],
                            attention_mask=inputs['attention_mask'],
                            input_features=inputs['input_features'],
                            feature_attention_mask=inputs['feature_attention_mask'],
                            labels=labels,
                        )
                    
                    val_total_loss += outputs.loss.item()
                    if is_main:
                        val_progress.set_postfix({"val_loss": f"{outputs.loss.item():.4f}"})
            
            avg_val_loss = torch.tensor(val_total_loss / num_val_batches).to(device)
            dist.all_reduce(avg_val_loss, op=dist.ReduceOp.AVG)
            
            if is_main:
                print(f"Epoch {epoch+1} 验证平均 Loss: {avg_val_loss.item():.4f}")
            
            model.train()
            
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize(rank)
    
    # ========== 保存模型 ==========
    if is_main:
        print(f"\n保存模型到: {save_path}")
        
        gc.collect()
        torch.cuda.empty_cache()
        
        model_to_save = model.module
        model_to_save.save_pretrained(save_path)
        processor.save_pretrained(save_path)
        
        config = {
            "model_path": "/root/niuqiufei/Qwen3-ASR-0.6B",
            "lora_r": 8,
            "lora_alpha": 16,
            "lora_dropout": 0.05,
            "learning_rate": 5e-5,
            "num_epochs": num_epochs,
            "batch_size_per_gpu": batch_size,
            "gradient_accumulation_steps": grad_accum_steps,
            "effective_batch_size": batch_size * grad_accum_steps * world_size,
            "world_size": world_size,
            "data_fraction": data_fraction,
            "train_samples": len(train_dataset),
            "val_samples": len(val_dataset),
            "target_modules": ["q_proj", "v_proj", "k_proj", "o_proj"],
            "tibetan_tokenizer_extended": True,
            "vocab_size": len(tokenizer),
        }
        with open(f"{save_path}/training_config.json", "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2, ensure_ascii=False)
        
        print("训练完成！")
    
    cleanup()

# ==================== 5. 推理测试函数 ====================
def test_inference():
    """测试微调后的模型推理"""
    print("\n" + "=" * 60)
    print("测试微调后模型推理")
    print("=" * 60)
    
    from peft import PeftModel
    
    model_path = "/root/niuqiufei/Qwen3-ASR-0.6B"
    lora_path = "./tibetan_asr_lora"
    
    if not os.path.exists(f"{lora_path}/adapter_model.bin"):
        print(f"LoRA 模型不存在: {lora_path}")
        return
    
    # 加载基础模型
    qwen_model = Qwen3ASRModel.from_pretrained(model_path)
    base_model = qwen_model.model.thinker
    processor = qwen_model.processor
    
    # 加载 LoRA
    model = PeftModel.from_pretrained(base_model, lora_path)
    
    # 尝试使用 GPU
    if torch.cuda.is_available():
        model = model.to("cuda:0")
        device = "cuda:0"
    else:
        device = "cpu"
    
    model.eval()
    
    # 测试音频
    test_audio_path = "/data/dataset/tibetan_dataset/processed_merge_all/Amdo/wavs/1__ARBD.wav"
    
    if os.path.exists(test_audio_path):
        audio, sr = librosa.load(test_audio_path, sr=16000)
        
        inputs = processor(
            audio,
            sampling_rate=16000,
            return_tensors="pt",
            padding=True,
        ).to(device)
        
        with torch.no_grad():
            generated_ids = model.generate(
                input_features=inputs.input_features,
                max_new_tokens=128,
                do_sample=False,
            )
        
        text = processor.tokenizer.decode(generated_ids[0], skip_special_tokens=True)
        print(f"识别结果: {text}")
    else:
        print(f"测试音频不存在: {test_audio_path}")

# ==================== 6. 主函数 ====================
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--full_data", action="store_true",
                        help="使用全量数据训练（默认使用 20% 数据）")
    parser.add_argument("--test_only", action="store_true",
                        help="仅测试推理，不训练")
    args = parser.parse_args()
    
    if args.test_only:
        test_inference()
    else:
        data_fraction = 1.0 if args.full_data else DATA_FRACTION
        
        print("\n" + "=" * 60)
        if data_fraction < 1.0:
            print(f"使用 {data_fraction * 100:.0f}% 数据测试训练流程")
        else:
            print("使用全量数据正式训练")
        print("=" * 60 + "\n")
        
        mp.spawn(run, args=(WORLD_SIZE, data_fraction), nprocs=WORLD_SIZE, join=True)
        
        # 训练完成后进行推理测试
        if data_fraction < 1.0:
            print("\n训练测试完成！如需正式训练请运行: python finetune_lora_tibetan.py --full_data")
        else:
            test_inference()