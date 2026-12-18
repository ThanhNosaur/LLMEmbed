"""Vẽ lại biểu đồ accuracy trong README từ các file kết quả trong results/rerun/.

python results/figures/make_charts.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = Path(__file__).resolve().parent
RERUN = HERE.parent / 'rerun'
DATASETS = {'sst2': 'SST-2', 'mr': 'MR', 'agnews': 'AGNews', 'r8': 'R8', 'r52': 'R52'}
PAPER = {'sst2': 95.76, 'mr': 95.49, 'agnews': 95.83, 'r8': 98.22, 'r52': 95.68}
# Bảng màu mặc định đã kiểm tra mù màu (dataviz skill), màu xám chỉ dùng cho mốc bài báo.
GRAY, BLUE, ORANGE, AQUA = '#8a8a8a', '#257de0', '#f47230', '#00b894'
TEXT, MUTED, GRID = '#191919', '#666666', '#e6e6e6'


def load():
    rows = {}
    for d in DATASETS:
        e = json.loads((RERUN / f'llmembed_{d}_results.json').read_text(encoding='utf-8'))
        v = json.loads((RERUN / f'llm2vec_{d}_results.json').read_text(encoding='utf-8'))
        rows[d] = {'Bài báo': PAPER[d], 'LLMEmbed (chạy lại)': 100 * e['mean']['accuracy'],
                   'LLM2Vec + bộ phân loại LLMEmbed': 100 * v['llmembed_head_mean']['accuracy'],
                   'LLM2Vec + LR': 100 * v['logistic_regression']['accuracy']}
    return rows


def style(ax):
    for s in ('top', 'right', 'left'):
        ax.spines[s].set_visible(False)
    ax.spines['bottom'].set_color('#bbbbbb')
    ax.tick_params(colors=MUTED, length=0)
    ax.yaxis.grid(True, color=GRID, linewidth=1)
    ax.set_axisbelow(True)


def overview(rows):
    series = [('Bài báo', GRAY, 'D'), ('LLMEmbed (chạy lại)', BLUE, 'o'),
              ('LLM2Vec + bộ phân loại LLMEmbed', ORANGE, '^'), ('LLM2Vec + LR', AQUA, 's')]
    cols = list(DATASETS) + ['avg']
    fig, ax = plt.subplots(figsize=(12.5, 4.8), dpi=170)
    style(ax)
    width = 0.2
    def value(name, d):
        return sum(rows[k][name] for k in DATASETS) / len(DATASETS) if d == 'avg' else rows[d][name]

    for i, (name, color, marker) in enumerate(series):
        for j, d in enumerate(cols):
            y = value(name, d)
            x = j + (i - (len(series) - 1) / 2) * width
            ax.scatter(x, y, s=70, color=color, marker=marker, edgecolor='white', linewidth=1.5, zorder=3)
            ax.annotate(f'{y:.2f}', (x, y), textcoords='offset points', xytext=(0, 8 if i % 2 == 0 else -15),
                        ha='center', fontsize=7.5, color=TEXT)
    for j in range(1, len(cols)):
        ax.axvline(j - 0.5, color='#999999' if j == len(cols) - 1 else GRID, linewidth=1, zorder=1)
    ax.set_xticks(range(len(cols)), [*DATASETS.values(), 'Trung bình'], fontsize=11, color=TEXT)
    ax.set_xlim(-0.5, len(cols) - 0.5)
    ax.set_ylim(70, 100.5)
    ax.set_ylabel('Accuracy (%)', color=MUTED)
    handles = [Line2D([], [], linestyle='', marker=m, color=c, markersize=8, label=n) for n, c, m in series]
    ax.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, 1.13), ncol=4, frameon=False, fontsize=10)
    fig.tight_layout()
    fig.savefig(HERE / 'chart_5datasets_overview.png')
    plt.close(fig)


if __name__ == '__main__':
    data = load()
    overview(data)
