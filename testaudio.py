from qwen_asr import Qwen3ASRModel

model_path = "/root/niuqiufei/Qwen3-ASR-0.6B"

print("正在加载模型...")
model = Qwen3ASRModel.from_pretrained(model_path)
print("模型加载完成！")

audio_file = "/data/dataset/tibetan_dataset/processed_Mutil_Dialect/Amdo/wavs/1__ARBD.wav"

print(f"正在识别: {audio_file}")
result = model.transcribe(audio_file)

# 直接打印原始结果查看格式
print(f"原始结果: {result}")

# 如果是列表，打印第一个元素
if isinstance(result, list):
    print(f"第一个元素: {result[0]}")
    print(f"识别文本: {result[0].get('text', result[0]) if isinstance(result[0], dict) else result[0]}")