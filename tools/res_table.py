import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

GIFT=[73.16, 73.16, 65.21, 65.16, 83.73, 82.35, 83.07, 82.94]
SIMSTC=[73.51, 73.49, 66.52, 66.36, 85.14, 83.94, 84.07, 83.98]
GPT=[81.23, 80.02, 87.43, 86.62, 66.50, 63.48, 81.29, 81.16]

import matplotlib.pyplot as plt
import numpy as np

x = np.arange(8)          # 组的索引
width = 0.25                   # 柱宽

# 画图
plt.bar(x - width, GIFT, width, label='GIFT')
plt.bar(x,        SIMSTC, width, label='SimSTC')
plt.bar(x + width, GPT, width, label='GPT-3.5')

# 装饰
plt.xticks(x, ['Twitter ACC', 'Twitter F1', 'MR ACC', 'MR F1', 'Snippets ACC', 'Snippets F1', 'StackOverflow ACC', 'StackOverflow F1'])  # 也可直接用原始类别名
plt.ylim(60,90)
plt.legend()
plt.show()