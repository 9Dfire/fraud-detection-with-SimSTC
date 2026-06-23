"""
plot_results.py - 鲁棒性实验结果可视化

用法:
    python plot_results.py --results ./robustness_results.json --output ./figures/

生成图表:
    1. 性能衰减柱状图 (PD by strategy)
    2. 混淆矩阵热力图 (baseline vs perturbed)
    3. 各策略指标对比表
"""

import json
import argparse
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

import matplotlib
matplotlib.use('Agg')  # 非交互模式
import matplotlib.pyplot as plt

# 中文字体支持
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def plot_pd_bar(results, strategies, output_dir):
    """性能衰减率柱状图"""
    pd_acc = []
    pd_f1 = []
    labels = []
    for s in strategies:
        if s in results:
            pd_acc.append(results[s].get('pd_acc', 0))
            pd_f1.append(results[s].get('pd_f1', 0))
            labels.append(s)

    if not labels:
        return

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))
    bars1 = ax.bar(x - width/2, pd_acc, width, label='PD (Accuracy)', color='#e74c3c', alpha=0.85)
    bars2 = ax.bar(x + width/2, pd_f1, width, label='PD (F1-Macro)', color='#3498db', alpha=0.85)

    ax.set_xlabel('扰动策略', fontsize=13)
    ax.set_ylabel('性能衰减率 (%)', fontsize=13)
    ax.set_title('各扰动策略下的模型性能衰减', fontsize=15)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend(fontsize=11)
    ax.grid(axis='y', alpha=0.3)

    # 数值标签
    for bar in bars1:
        h = bar.get_height()
        ax.annotate(f'{h:.1f}%', xy=(bar.get_x() + bar.get_width()/2, h),
                    xytext=(0, 3), textcoords='offset points', ha='center', fontsize=10)
    for bar in bars2:
        h = bar.get_height()
        ax.annotate(f'{h:.1f}%', xy=(bar.get_x() + bar.get_width()/2, h),
                    xytext=(0, 3), textcoords='offset points', ha='center', fontsize=10)

    plt.tight_layout()
    path = os.path.join(output_dir, 'pd_bar_chart.png')
    plt.savefig(path, dpi=150)
    plt.close()
    print(f'  已保存: {path}')


def plot_metrics_comparison(results, strategies, output_dir):
    """Accuracy和F1对比柱状图"""
    accs = [results['baseline']['acc']]
    f1s = [results['baseline']['f1_macro']]
    labels = ['Baseline']

    for s in strategies:
        if s in results:
            accs.append(results[s]['acc'])
            f1s.append(results[s].get('f1_macro', 0))
            labels.append(s)

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(12, 6))
    bars1 = ax.bar(x - width/2, accs, width, label='Accuracy', color='#2ecc71', alpha=0.85)
    bars2 = ax.bar(x + width/2, f1s, width, label='F1-Macro', color='#9b59b6', alpha=0.85)

    ax.set_xlabel('测试集', fontsize=13)
    ax.set_ylabel('指标值', fontsize=13)
    ax.set_title('基线 vs 扰动测试集: 模型性能对比', fontsize=15)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend(fontsize=11)
    ax.grid(axis='y', alpha=0.3)
    ax.set_ylim(0, 1.05)

    for bar in bars1:
        h = bar.get_height()
        ax.annotate(f'{h:.3f}', xy=(bar.get_x() + bar.get_width()/2, h),
                    xytext=(0, 3), textcoords='offset points', ha='center', fontsize=9)
    for bar in bars2:
        h = bar.get_height()
        ax.annotate(f'{h:.3f}', xy=(bar.get_x() + bar.get_width()/2, h),
                    xytext=(0, 3), textcoords='offset points', ha='center', fontsize=9)

    plt.tight_layout()
    path = os.path.join(output_dir, 'metrics_comparison.png')
    plt.savefig(path, dpi=150)
    plt.close()
    print(f'  已保存: {path}')


def plot_confusion_matrices(results, strategies, output_dir):
    """混淆矩阵热力图"""
    try:
        import seaborn as sns
    except ImportError:
        print('  seaborn 未安装，跳过混淆矩阵图')
        return

    n_plots = 1 + min(len([s for s in strategies if s in results]), 5)
    fig, axes = plt.subplots(1, n_plots, figsize=(5 * n_plots, 4.5))
    if n_plots == 1:
        axes = [axes]

    class_names = ['正常', '诈骗']

    # 基线
    cm_base = np.array(results['baseline']['confusion_matrix'])
    sns.heatmap(cm_base, annot=True, fmt='d', cmap='Blues', ax=axes[0],
                xticklabels=class_names, yticklabels=class_names)
    axes[0].set_title('Baseline')
    axes[0].set_ylabel('真实标签')
    axes[0].set_xlabel('预测标签')

    # 扰动策略
    idx = 1
    for s in strategies:
        if s in results and idx < n_plots:
            cm = np.array(results[s]['confusion_matrix'])
            sns.heatmap(cm, annot=True, fmt='d', cmap='Oranges', ax=axes[idx],
                        xticklabels=class_names, yticklabels=class_names)
            axes[idx].set_title(f'{s}')
            axes[idx].set_ylabel('真实标签')
            axes[idx].set_xlabel('预测标签')
            idx += 1

    plt.suptitle('混淆矩阵对比: Baseline vs 扰动策略', fontsize=14, y=1.02)
    plt.tight_layout()
    path = os.path.join(output_dir, 'confusion_matrices.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'  已保存: {path}')


def plot_lfr_bar(results, strategies, output_dir):
    """标签翻转率柱状图"""
    lfrs = []
    labels = []
    for s in strategies:
        if s in results:
            lfrs.append(results[s].get('lfr', 0) * 100)
            labels.append(s)

    if not labels:
        return

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ['#e74c3c', '#f39c12', '#2ecc71', '#3498db', '#9b59b6']
    bars = ax.bar(labels, lfrs, color=colors[:len(labels)], alpha=0.85)

    ax.set_xlabel('扰动策略', fontsize=13)
    ax.set_ylabel('标签翻转率 (%)', fontsize=13)
    ax.set_title('各策略下的标签翻转率 (LFR)', fontsize=15)
    ax.grid(axis='y', alpha=0.3)

    for bar in bars:
        h = bar.get_height()
        ax.annotate(f'{h:.1f}%', xy=(bar.get_x() + bar.get_width()/2, h),
                    xytext=(0, 3), textcoords='offset points', ha='center', fontsize=11)

    plt.tight_layout()
    path = os.path.join(output_dir, 'lfr_bar.png')
    plt.savefig(path, dpi=150)
    plt.close()
    print(f'  已保存: {path}')


def main():
    parser = argparse.ArgumentParser(description='鲁棒性实验结果可视化')
    parser.add_argument('--results', type=str, default='./robustness_results.json')
    parser.add_argument('--output', type=str, default='./figures/')
    parser.add_argument('--strategies', nargs='+', default=['C', 'U', 'E', 'CU', 'CUE'])
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)

    results = json.load(open(args.results, 'r'))
    print(f'[Loaded] {args.results}')
    print(f'  策略: {list(results.keys())}')

    print('\n[生成图表]')
    plot_pd_bar(results, args.strategies, args.output)
    plot_metrics_comparison(results, args.strategies, args.output)
    plot_confusion_matrices(results, args.strategies, args.output)
    plot_lfr_bar(results, args.strategies, args.output)

    print(f'\n[完成] 所有图表已保存到 {args.output}')


if __name__ == '__main__':
    main()
