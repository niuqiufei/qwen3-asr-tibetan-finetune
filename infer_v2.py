# test_with_qwen.py
import torch
import librosa
import pandas as pd
from qwen_asr import Qwen3ASRModel
from tqdm import tqdm
import os


def load_audio(path, sr=16000):
    """加载音频文件"""
    wav, _ = librosa.load(path, sr=sr, mono=True)
    return wav


def main():
    # 设置参数
    model_path = "./tibetan_asr_finetuned/checkpoint-final"
    csv_file = "/data/dataset/tibetan_dataset/processed_merge_all/Kham/test_split.csv"
    output_csv = "asr_results_50.csv"  # CSV输出
    output_txt = "test_results.txt"    # TXT输出，供cer.py使用
    max_samples = 50
    device = "cuda:0"
    
    # 加载模型
    print("加载模型...")
    asr_wrapper = Qwen3ASRModel.from_pretrained(model_path, device_map=None)
    model = asr_wrapper.model
    processor = asr_wrapper.processor
    model = model.to(device)
    model.eval()
    print(f"模型加载完成，使用设备: {device}")
    
    # 读取CSV，只取前max_samples条
    print(f"读取CSV文件: {csv_file}")
    df = pd.read_csv(csv_file)
    df = df.head(max_samples)
    print(f"将处理 {len(df)} 条数据")
    
    # 清空输出文件
    with open(output_txt, 'w', encoding='utf-8') as f:
        f.write("")
    
    # 处理所有音频
    transcriptions = []
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="推理进度"):
        audio_path = row.get('absolute_audio_path')
        reference_text = row.get('text', '')
        
        # 检查音频文件是否存在
        if not os.path.exists(audio_path):
            print(f"\n音频文件不存在: {audio_path}")
            transcription = "[ERROR: file not found]"
            transcriptions.append(transcription)
            # 写入TXT
            with open(output_txt, 'a', encoding='utf-8') as f:
                f.write(f"REF: {reference_text}\n")
                f.write(f"HYP: {transcription}\n")
                f.write("\n")
            continue
        
        try:
            # 加载音频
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
            with torch.no_grad():
                out = model.generate(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs["attention_mask"],
                    input_features=inputs["input_features"],
                    feature_attention_mask=inputs["feature_attention_mask"],
                    max_new_tokens=256,
                    do_sample=False,
                )
            
            # 解码
            generated_ids = out.sequences if hasattr(out, 'sequences') else out
            full_output = processor.tokenizer.decode(generated_ids[0], skip_special_tokens=True)
            
            # 清理预测文本（移除prompt部分）
            if full_output.startswith(prompt):
                transcription = full_output[len(prompt):].strip()
            else:
                transcription = full_output.strip()
            
            transcriptions.append(transcription)
            
            # 写入TXT文件（供cer.py使用）
            with open(output_txt, 'a', encoding='utf-8') as f:
                f.write(f"REF: {reference_text}\n")
                f.write(f"HYP: {transcription}\n")
                f.write("\n")
            
        except Exception as e:
            print(f"\n处理出错 {audio_path}: {e}")
            transcription = f"[ERROR: {str(e)}]"
            transcriptions.append(transcription)
            with open(output_txt, 'a', encoding='utf-8') as f:
                f.write(f"REF: {reference_text}\n")
                f.write(f"HYP: {transcription}\n")
                f.write("\n")
    
    # 保存CSV结果
    df['asr_transcription'] = transcriptions
    # 选择要保存的列
    cols_to_save = ['audio_file', 'text', 'asr_transcription', 'source_dialect']
    existing_cols = [c for c in cols_to_save if c in df.columns]
    df[existing_cols].to_csv(output_csv, index=False, encoding='utf-8-sig')
    
    print(f"\n完成！结果已保存:")
    print(f"  CSV: {output_csv}")
    print(f"  TXT: {output_txt}")
    print(f"处理了 {len(df)} 条数据")
    print(f"\n可以用以下命令计算CER: python cer.py --ref_hyp_file {output_txt}")
    
    # 打印前几条结果
    print("\n前5条预测结果:")
    for i in range(min(5, len(df))):
        print(f"\n参考: {df.iloc[i]['text']}")
        print(f"预测: {df.iloc[i]['asr_transcription']}")


if __name__ == "__main__":
    main()