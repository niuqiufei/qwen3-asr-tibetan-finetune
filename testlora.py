# test_tibetan_asr.py
import torch
import librosa
import os
import argparse
from peft import PeftModel
from qwen_asr import Qwen3ASRModel


def find_lora_path(lora_path: str):
    """自动查找 LoRA 权重文件（支持 .bin 和 .safetensors）"""
    weight_files = ["adapter_model.safetensors", "adapter_model.bin"]
    for wf in weight_files:
        if os.path.exists(os.path.join(lora_path, wf)):
            return lora_path
    abs_path = os.path.abspath(lora_path)
    for wf in weight_files:
        if os.path.exists(os.path.join(abs_path, wf)):
            return abs_path
    return None


def test_tibetan_asr(
    audio_path: str,
    base_model_path: str = "/root/niuqiufei/Qwen3-ASR-0.6B",
    lora_path: str = "./tibetan_asr_lora",
    device: str = "cuda:0"
):
    real_lora_path = find_lora_path(lora_path)
    if real_lora_path is None:
        raise FileNotFoundError(f"LoRA 模型不存在: {lora_path}")
    
    print(f"使用 LoRA 路径: {real_lora_path}")
    
    # ========== 加载模型（和训练代码完全一致） ==========
    print("加载基础模型...")
    qwen_model = Qwen3ASRModel.from_pretrained(base_model_path)
    processor = qwen_model.processor
    model = qwen_model.model.thinker  # 和训练代码一样取 thinker
    
    # ========== 扩展藏语词表（和训练一致） ==========
    # 加载 tokenizer 配置（如果有 added_tokens.json）
    tokenizer = processor.tokenizer
    added_tokens_path = os.path.join(real_lora_path, "added_tokens.json")
    if os.path.exists(added_tokens_path):
        print("加载扩展的藏语词表...")
        # tokenizer 已经随 processor 加载，embedding 需要调整
        pass  # 如果训练时扩展了词表，这里需要确保模型 embedding 大小匹配
    
    # 调整 embedding 层大小（和训练代码一致）
    model.resize_token_embeddings(len(tokenizer))
    print(f"Embedding 层大小: {len(tokenizer)}")
    
    # ========== 加载 LoRA（和训练一致） ==========
    print("加载 LoRA 权重...")
    model = PeftModel.from_pretrained(model, real_lora_path)
    
    if torch.cuda.is_available():
        model = model.to(device)
        print(f"使用 GPU: {device}")
    else:
        device = "cpu"
        print("使用 CPU")
    
    model.eval()
    
    # ========== 加载音频 ==========
    print(f"加载音频: {audio_path}")
    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"音频文件不存在: {audio_path}")
    
    audio, sr = librosa.load(audio_path, sr=16000)
    
    # ========== 构造输入（和训练代码 collate_fn 完全一致） ==========
    # 训练时 text 是真实文本，推理时需要给一个 prompt 让模型生成
    # 根据 Qwen3ASR 模板，可能需要特定的 prompt 格式
    prompt_text = "Transcribe the audio:"  # 或者空字符串，或者根据模板调整
    
    inputs = processor(
        text=[prompt_text],  # 列表形式，和训练一致
        audio=[audio],       # 列表形式，和训练一致
        sampling_rate=16000,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=512,
    )
    
    # 移动到设备
    inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v 
              for k, v in inputs.items()}
    
    print("开始推理...")
    with torch.no_grad():
        # ========== 生成（参考训练 forward，但用 generate） ==========
        generated_ids = model.generate(
            input_ids=inputs['input_ids'],
            attention_mask=inputs['attention_mask'],
            input_features=inputs['input_features'],
            feature_attention_mask=inputs['feature_attention_mask'],
            max_new_tokens=128,
            do_sample=False,
        )
    
    text = processor.tokenizer.decode(generated_ids[0], skip_special_tokens=True)
    print(f"\n识别结果: {text}")
    return text


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="藏语 ASR 推理测试")
    parser.add_argument("--audio", type=str,
                       default="/data/dataset/tibetan_dataset/processed_merge_all/Amdo/wavs/processed_merge__processed_Mutil_Dialect__Amdo__1__ARBD.wav")
    parser.add_argument("--base_model", type=str, default="/root/niuqiufei/Qwen3-ASR-0.6B")
    parser.add_argument("--lora", type=str, default="./tibetan_asr_lora")
    parser.add_argument("--device", type=str, default="cuda:0")
    
    args = parser.parse_args()
    
    test_tibetan_asr(
        audio_path=args.audio,
        base_model_path=args.base_model,
        lora_path=args.lora,
        device=args.device
    )