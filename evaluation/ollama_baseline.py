"""
ollama_baseline.py - 基于Ollama本地LLM的诈骗检测Baseline

用法:
    # 完整测试集预测
    python evaluation/ollama_baseline.py
    
    # 指定模型
    python evaluation/ollama_baseline.py --model qwen3.5:9b
    
    # 限制数量(调试)
    python evaluation/ollama_baseline.py --limit 100
    
    # 指定输入输出
    python evaluation/ollama_baseline.py --input data/test.csv --output results.csv

注意:
    - 需要先启动Ollama服务: ollama serve
    - 确保模型已下载: ollama pull qwen3.5:9b
"""

import argparse
import json
from pathlib import Path
import pandas as pd
import numpy as np
from ollama import chat
from sklearn.metrics import accuracy_score, f1_score, classification_report
from tqdm import tqdm


PROMPT_TEMPLATE = """请判断以下对话是否为诈骗电话。只回答"是"或"否"，不要解释原因。

对话内容:
{dialogue}

是否为诈骗:"""


def load_data(input_path: str, limit: int = None) -> pd.DataFrame:
    """加载测试集数据"""
    df = pd.read_csv(input_path)
    
    # 将字符串"True"/"False"转换为布尔值，NaN转为False
    df["is_fraud"] = df["is_fraud"].map({"True": True, "False": False, True: True, False: False}).fillna(False).astype(bool)
    
    if limit:
        df = df.head(limit)
    
    return df[["specific_dialogue_content", "is_fraud"]]


def predict_single(dialogue: str, model: str) -> bool:
    """单条对话预测"""
    prompt = PROMPT_TEMPLATE.format(dialogue=dialogue)
    
    response = chat(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        stream=False,
        think=False,
        options={
            "temperature": 0.1
        }
    )
    
    answer = response.message.content.strip()
    if answer == "是":
        return True
    elif answer == "否":
        return False
    else:
        raise ValueError(f"Invalid answer: {answer}")


def predict_batch(df: pd.DataFrame, model: str) -> np.ndarray:
    """批量预测"""
    predictions = []
    
    for dialogue in tqdm(df["specific_dialogue_content"], desc="Predicting"):
        pred = predict_single(dialogue, model)
        predictions.append(pred)
    
    return np.array(predictions)


def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """评估预测结果"""
    # 打印类别分布诊断
    print(f"\n[诊断] 真实标签分布: 非诈骗={sum(y_true==False)}, 诈骗={sum(y_true==True)}")
    print(f"[诊断] 预测结果分布: 非诈骗={sum(y_pred==False)}, 诈骗={sum(y_pred==True)}")
    
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1_macro": f1_score(y_true, y_pred, average="macro"),
        "f1_micro": f1_score(y_true, y_pred, average="micro"),
        "report": classification_report(y_true, y_pred, target_names=["非诈骗", "诈骗"])
    }


def save_results(df: pd.DataFrame, predictions: np.ndarray, output_path: str):
    """保存预测结果"""
    result_df = df.copy()
    del result_df["specific_dialogue_content"]
    result_df["prediction"] = predictions
    result_df["correct"] = result_df["is_fraud"] == result_df["prediction"]
    result_df.to_csv(output_path, index=False, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Ollama Baseline for Fraud Detection")
    parser.add_argument("--model", type=str, default="qwen3.5:9b", help="Ollama model name")
    parser.add_argument("--input", type=str, default="data/测试集结果.csv", help="Input CSV path")
    parser.add_argument("--output", type=str, default="ollama_predictions.csv", help="Output CSV path")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of samples")
    args = parser.parse_args()
    
    print(f"[Model] {args.model}")
    print(f"[Input] {args.input}")
    
    # 加载数据
    df = load_data(args.input, args.limit)
    print(f"[Data] {len(df)} samples loaded")
    
    # 批量预测
    predictions = predict_batch(df, args.model)
    
    # 评估
    y_true = df["is_fraud"].values
    metrics = evaluate(y_true, predictions)
    
    print(f"\n[Results]")
    print(f"  Accuracy: {metrics['accuracy']:.4f}")
    print(f"  F1-Macro: {metrics['f1_macro']:.4f}")
    print(f"  F1-Micro: {metrics['f1_micro']:.4f}")
    print(f"\n{metrics['report']}")
    
    # 保存结果
    save_results(df, predictions, args.output)
    print(f"[Saved] {args.output}")


if __name__ == "__main__":
    main()
