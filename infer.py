# inference.py
import torch
import librosa
from qwen_asr import Qwen3ASRModel


def load_audio(path, sr=16000):
    wav, _ = librosa.load(path, sr=sr, mono=True)
    return wav


model_path = "./tibetan_asr_finetuned/checkpoint-final"
audio_path = "/data/dataset/tibetan_dataset/processed_merge_all/Amdo/wavs/processed_merge__processed_Mutil_Dialect__Amdo__阿坝牧区_yxjc_A1850.wav"
device = "cuda:0"

# 加载模型
print("加载模型...")
asr_wrapper = Qwen3ASRModel.from_pretrained(model_path, device_map=None)
model = asr_wrapper.model
processor = asr_wrapper.processor
model = model.to(device)

# 加载音频
print("加载音频...")
audio = load_audio(audio_path)

# 构造 prompt
msgs = [
    {"role": "system", "content": ""},
    {"role": "user", "content": [{"type": "audio", "audio": audio}]},
]
prompt = processor.apply_chat_template([msgs], add_generation_prompt=True, tokenize=False)[0]

# 处理输入
inputs = processor(text=[prompt], audio=[audio], return_tensors="pt", padding=True)
inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}

# 推理
print("开始推理...")
model.eval()
with torch.no_grad():
    out = model.generate(
        input_ids=inputs["input_ids"],
        attention_mask=inputs["attention_mask"],
        input_features=inputs["input_features"],
        feature_attention_mask=inputs["feature_attention_mask"],
        max_new_tokens=128,
        do_sample=False,
    )

# 关键修复：取 .sequences 获取生成的 token IDs
generated_ids = out.sequences if hasattr(out, 'sequences') else out

# 解码
text = processor.tokenizer.decode(generated_ids[0], skip_special_tokens=True)
print(f"\n结果: {text}")