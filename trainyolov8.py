import torch
import torch.nn as nn
from ultralytics import YOLO,settings

# 定义 CBAM 模块
class CBAM(nn.Module):
    def __init__(self, c1, reduction_ratio=16):
        super().__init__()
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c1, c1 // reduction_ratio, 1),
            nn.ReLU(),
            nn.Conv2d(c1 // reduction_ratio, c1, 1),
            nn.Sigmoid()
        )
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(c1, 1, kernel_size=7, padding=3),
            nn.Sigmoid()
        )

    def forward(self, x):
        channel = self.channel_attention(x) * x
        spatial = self.spatial_attention(channel) * channel
        return spatial

# 动态插入 CBAM 的包装器
def add_cbam_to_model(model):
    for name, module in model.named_children():
        # 在特定模块后插入 CBAM（这里选择 C2f 模块）
        if isinstance(module, nn.ModuleList):  # YOLOv8 的 backbone/head 是 ModuleList
            for i, layer in enumerate(module):
                if hasattr(layer, 'cv2'):  # 检测是否是 C2f 模块（根据实际结构调整）
                    # 创建带有 CBAM 的新模块
                    new_layer = nn.Sequential(layer, CBAM(layer.cv2.conv.out_channels))
                    module[i] = new_layer
        # 递归处理子模块
        add_cbam_to_model(module)

settings.update({
    'weights_dir': 'D:\pycharm\yolo\yolov8\yolo11n.pt',
})
# 加载原始模型
model = YOLO('yolov8n.pt')  # 或 'yolov8n.yaml'

# 插入 CBAM

add_cbam_to_model(model.model)
if __name__ == '__main__':
    # 训练（CBAM 会自动生效）
    results = model.train(
        data='../all/datasets-7/data.yaml',
        epochs=100,
        imgsz=640,
        batch=16,
        device='cpu'
    )

    # 保存模型（自动保存到 runs/detect/train/weights/best.pt）
    # 或手动保存为自定义名称
    torch.save(model.model.state_dict(), 'yolov8n_cbam_custom.pt')
