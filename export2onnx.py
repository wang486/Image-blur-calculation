import torch
import torchvision.models as models
import infer


if __name__ == "__main__":
    # 加载预训练模型并设为评估模式
    model = infer.loadResnet18("T3_410_AFModel_250718.pth")


    # 生成虚拟输入（假设输入尺寸为224x224 gray图像）
    dummy_input = torch.randn(1, 1, 512, 512)

    # 导出为ONNX格式
    torch.onnx.export(
        model,
        dummy_input,
        "T3_410_AFModel_250718.onnx",
        export_params=True,
        opset_version=11,  # 确保与OpenCV兼容
        input_names=['input'],
        output_names=['output']
    )