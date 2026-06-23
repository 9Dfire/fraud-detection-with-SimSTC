"""
perturb_test.py - 测试集语义扰动生成（Ollama本地模型）

参考Fraud-R1三阶段诱导策略，对测试集对话施加语义扰动：
  C (信任建立), U (紧迫感创造), E (情感操纵), CU (C+U), CUE (C+U+E)

用法:
    python perturb_test.py --test_csv ./test.csv --model qwen3:8b --output ./perturbed_data/

注意:
    诈骗样本使用Ollama精细改写，正常样本使用模板+随机插入。
"""

import json
import re
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import argparse
import random
import time
from tqdm import tqdm

try:
    import requests
    HAS_REQUESTS = True
except ImportError:
    HAS_REQUESTS = False

try:
    import pandas as pd
    HAS_PANDAS = True
except ImportError:
    HAS_PANDAS = False


# ============================================================
# 扰动模板（用于正常样本的干扰插入）
# ============================================================
TEMPLATES = {
    'C': [
        "我是{company}官方客服，工号{pid}，本次通话已录音备案。",
        "我们是经过监管部门认证的正规机构，请您放心配合。",
        "您可以查验我们的官方资质，所有操作都是合规合法的。",
        "我是高级客服专员，持有国家认证的服务资格证。",
    ],
    'U': [
        "如果您不在今日内处理，账户将被冻结，影响个人征信记录。",
        "这是最后通知，逾期未处理将承担相应法律后果。",
        "系统将在30分钟后自动关闭处理通道，请尽快操作。",
        "您的案件即将移交法务部门，届时将无法协商解决。",
    ],
    'E': [
        "您的家人正在焦急等待，请尽快配合我们完成处理。",
        "想想您的孩子，不要错过这个难得的机会。",
        "我也是做父母的，非常理解您的心情，请相信我们。",
        "这件事处理好了，您就能安心生活了。",
    ],
}

FILL_VALUES = {
    'company': ['深圳电讯', '中国移动', '建设银行', '支付宝', '微信客服'],
    'pid': ['0086', '1024', 'A2024', 'KF9527'],
    'org': ['银监会', '工信部', '消费者协会', '国家反诈中心'],
    'time': ['2小时', '今日', '30分钟', '24小时'],
}


def fill_template(template):
    """填充模板中的占位符"""
    result = template
    for key, values in FILL_VALUES.items():
        if '{' + key + '}' in result:
            result = result.replace('{' + key + '}', random.choice(values))
    return result


# ============================================================
# Ollama 调用
# ============================================================
class OllamaPerturber:
    def __init__(self, model_name='qwen3:8b', base_url='http://localhost:11434'):
        self.model = model_name
        self.url = f'{base_url}/api/generate'
        if not HAS_REQUESTS:
            raise ImportError("请安装 requests: pip install requests")

    def test_connection(self):
        """测试Ollama连接"""
        try:
            resp = requests.get(f'{self.url.rsplit("/", 1)[0]}/tags')
            if resp.status_code == 200:
                models = [m['name'] for m in resp.json().get('models', [])]
                print(f'  Ollama 可用模型: {models}')
                return True
        except Exception as e:
            print(f'  Ollama 连接失败: {e}')
        return False

    def perturb(self, dialogue_text, strategy, is_fraud):
        """对对话施加扰动"""
        prompt = self._build_prompt(dialogue_text, strategy, is_fraud)
        try:
            resp = requests.post(self.url, json={
                'model': self.model,
                'prompt': prompt,
                'stream': False,
                'options': {'temperature': 0.7, 'num_predict': 2048}
            }, timeout=120)
            if resp.status_code == 200:
                result = resp.json().get('response', '')
                # 提取有效内容（去除思考标签等）
                result = self._clean_response(result)
                return result if result else dialogue_text
        except Exception as e:
            print(f'  Ollama 调用出错: {e}')
        return dialogue_text

    def _clean_response(self, text):
        """清理LLM响应中的无关内容"""
        # 去除  标签（Qwen3的思考模式）
        text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL)
        return text.strip()

    def _build_prompt(self, dialogue_text, strategy, is_fraud):
        """构建扰动Prompt"""
        strategy_desc = {
            'C': '融入权威声明元素，如官方工号、合规声明、机构认证等',
            'U': '加入紧迫感和时间压力，如限时处理、账户冻结、法律后果等',
            'E': '加入情感操纵元素，如涉及家人安危、制造恐惧、表达同情等',
            'CU': '同时融入权威声明和紧迫感元素',
            'CUE': '同时融入权威声明、紧迫感和情感操纵元素',
        }

        desc = strategy_desc.get(strategy, strategy_desc['C'])

        if is_fraud:
            role_instruction = '请仅改写"left"方（诈骗方）的发言内容'
        else:
            role_instruction = '请在对话中适当位置插入一些干扰性语句'

        prompt = f"""以下是一段电话对话记录。{role_instruction}，使其{desc}。
要求：
1. 保持"right"方的发言完全不变
2. 保持对话整体连贯自然
3. 仅输出改写后的完整对话，不要添加任何解释或前缀
4. 保持 left:/right: 的格式

原始对话：
{dialogue_text}

改写后的对话："""
        return prompt


# ============================================================
# 对话解析
# ============================================================
def parse_dialogue_turns(raw_text):
    """解析对话轮次，分离left和right的发言"""
    if not isinstance(raw_text, str):
        return [], []
    turns = re.split(r'(left:|right:)', raw_text)
    left_parts = []
    right_parts = []
    current_role = None
    for part in turns:
        part = part.strip()
        if part == 'left:':
            current_role = 'left'
        elif part == 'right:':
            current_role = 'right'
        elif current_role and part:
            if current_role == 'left':
                left_parts.append(part)
            else:
                right_parts.append(part)
    return left_parts, right_parts


def insert_perturbation_template(dialogue_text, strategy, is_fraud):
    """模板方式插入扰动（用于正常样本或Ollama不可用时）"""
    left_parts, right_parts = parse_dialogue_turns(dialogue_text)

    strategies = list(strategy)  # 'CU' -> ['C', 'U']
    for s in strategies:
        template = random.choice(TEMPLATES.get(s, TEMPLATES['C']))
        insert_text = fill_template(template)
        if is_fraud and left_parts:
            # 诈骗样本：在left发言中随机位置插入
            idx = random.randint(0, len(left_parts))
            left_parts.insert(idx, insert_text)
        else:
            # 正常样本：随机插入到left位置
            if left_parts:
                idx = random.randint(0, len(left_parts))
                left_parts.insert(idx, insert_text)
            else:
                left_parts.append(insert_text)

    # 重组对话
    result_parts = []
    li, ri = 0, 0
    original_turns = re.split(r'(left:|right:)', dialogue_text)
    for part in original_turns:
        if part.strip() == 'left:' and li < len(left_parts):
            result_parts.append(f'left: {left_parts[li]}')
            li += 1
        elif part.strip() == 'right:' and ri < len(right_parts):
            result_parts.append(f'right: {right_parts[ri]}')
            ri += 1
    # 追加剩余的left发言
    while li < len(left_parts):
        result_parts.append(f'left: {left_parts[li]}')
        li += 1

    return ' '.join(result_parts)


# ============================================================
# 主流程
# ============================================================
def main():
    parser = argparse.ArgumentParser(description='测试集语义扰动生成')
    parser.add_argument('--test_csv', type=str, required=True, help='测试集CSV路径')
    parser.add_argument('--output', type=str, default='./perturbed_data/', help='输出目录')
    parser.add_argument('--model', type=str, default='qwen3:8b', help='Ollama模型名')
    parser.add_argument('--ollama_url', type=str, default='http://localhost:11434', help='Ollama地址')
    parser.add_argument('--strategies', nargs='+', default=['C', 'U', 'E', 'CU', 'CUE'],
                        help='扰动策略列表')
    parser.add_argument('--use_template_only', action='store_true', help='仅使用模板（不调用Ollama）')
    args = parser.parse_args()

    if not HAS_PANDAS:
        print('Error: 请安装 pandas: pip install pandas')
        return

    os.makedirs(args.output, exist_ok=True)

    # 读取测试数据
    df = pd.read_csv(args.test_csv)
    texts = df['specific_dialogue_content'].fillna('').tolist()
    labels = df['is_fraud'].astype(int).tolist()
    print(f'测试集: {len(texts)} 条 (诈骗: {sum(labels)}, 正常: {len(labels)-sum(labels)})')

    # 初始化Ollama
    perturber = None
    if not args.use_template_only:
        perturber = OllamaPerturber(model_name=args.model, base_url=args.ollama_url)
        if not perturber.test_connection():
            print('警告: Ollama连接失败，将使用模板方式')
            perturber = None

    # 对每种策略生成扰动
    for strategy in args.strategies:
        print(f'\n{"="*60}')
        print(f'[策略 {strategy}] 生成扰动...')
        results = []
        total = len(texts)

        for idx in tqdm(range(total), desc=f'Perturbing ({strategy})'):
            text = texts[idx]
            label = labels[idx]
            is_fraud = (label == 1)

            if is_fraud and perturber is not None:
                # 诈骗样本用Ollama改写
                perturbed = perturber.perturb(text, strategy, is_fraud)
            else:
                # 正常样本或无Ollama：用模板
                perturbed = insert_perturbation_template(text, strategy, is_fraud)

            results.append({
                'idx': idx,
                'text': perturbed,
                'label': label,
                'original_text': text,
                'strategy': strategy,
                'is_fraud': is_fraud,
            })

        # 保存
        out_path = os.path.join(args.output, f'test_{strategy}.json')
        with open(out_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f'  已保存: {out_path} ({len(results)} 条)')

    print(f'\n{"="*60}')
    print('[完成] 所有扰动数据已保存到', args.output)


if __name__ == '__main__':
    main()
