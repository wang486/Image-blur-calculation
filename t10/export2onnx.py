import torch
import torchvision.models as models
import infer


if __name__ == "__main__":
    # 加载预训练模型并设为评估模式
    model = infer.loadResnet18("best_blur_model_0808.pth")


    # 生成虚拟输入（假设输入尺寸为224x224 gray图像）
    dummy_input = torch.randn(1, 1, 224, 224)

    # 导出为ONNX格式
    torch.onnx.export(
        model,
        dummy_input,
        "best_blur_model_250808.onnx",
        export_params=True,
        opset_version=11,  # 确保与OpenCV兼容
        input_names=['input'],
        output_names=['output']
    )