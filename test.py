import cv2
import torch
from pathlib import Path


# --- 1. 加载本地训练好的模型 ---
def load_custom_model(weights_path):
    """从本地加载自定义训练的YOLOv5模型"""
    # 方法1：使用ultralytics官方API（推荐）
    from ultralytics import YOLO
    model = YOLO(weights_path)

    # 方法2：使用torch.hub（兼容旧版YOLOv5）
    # model = torch.hub.load('./yolov5', 'custom', path=weights_path, source='local')

    return model


# --- 2. 视频预处理（适配非标准输入）---
def preprocess_video(video_path, target_size=(640, 640)):
    """将AVI视频转换为模型输入格式"""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"无法打开视频文件: {video_path}")

    # 获取视频属性
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # 创建输出视频
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    out_path = str(Path(video_path).with_name(f"output_{Path(video_path).name}"))
    out = cv2.VideoWriter(out_path, fourcc, fps, (width, height))

    return cap, out, (width, height)


# --- 3. 主推理流程 ---
def run_inference(model, video_path):
    # 初始化视频处理
    cap, out, (width, height) = preprocess_video(video_path)

    # 逐帧处理
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # 推理（新版ultralytics API）
        results = model(frame, imgsz=640)  # 自动调整输入尺寸

        # 获取检测结果（新版API结构）
        for result in results:
            # 绘制检测框和标签
            annotated_frame = result.plot()  # 自动绘制结果

            # 输出处理后的帧
            out.write(annotated_frame)

            # 实时显示（可选）
            cv2.imshow('YOLOv5 Inference', annotated_frame)
            if cv2.waitKey(1) == ord('q'):
                break

    # 释放资源
    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print(f"结果已保存至: {Path(video_path).parent / f'output_{Path(video_path).name}'}")


# --- 4. 执行 ---
if __name__ == "__main__":
    # 配置路径
    model_path = "D:\pycharm\yolo\dc_algo_service-develop/new train/runs/detect/train3/weights/best.pt"  # 替换为你的模型路径
    video_path = "D:\pycharm\yolo\dc_algo_service-develop/vedio/2.avi"  # 替换为你的AVI视频路径

    # 加载模型并运行推理
    model = load_custom_model(model_path)
    run_inference(model, video_path)