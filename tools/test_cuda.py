import torch
print(torch.cuda.is_available())  # 应为 True
print(torch.cuda.get_device_capability())  # 应显示 (12, 0) 或你显卡的算力