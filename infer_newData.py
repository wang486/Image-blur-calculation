import torch
from torchvision import transforms, models
from PIL import Image
import os
import cv2
import matplotlib.pyplot as plt
from torch import nn
from natsort import natsorted
import numpy as np
import shutil
import sys

# 设置控制台输出编码
if sys.platform.startswith('win'):
    import locale
    # 设置控制台编码为UTF-8
    os.environ['PYTHONIOENCODING'] = 'utf-8'
    # 设置matplotlib支持中文
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
    plt.rcParams['axes.unicode_minus'] = False


# 定义数据预处理
# transform = transforms.Compose([
#     # transforms.Resize((1024, 1024)),
#     transforms.Resize((224, 224)),
#     transforms.ToTensor(),
#     # transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
#     transforms.Normalize(mean=[0.456], std=[0.224])
#     # transforms.Normalize(mean=[0.0], std=[1.0])
# ])

def opencv_preprocess(image_path):
    # 处理中文路径编码问题
    if sys.platform.startswith('win'):
        # 在Windows上使用UTF-8编码处理路径
        image_path = os.path.abspath(image_path)
        # 确保路径使用正确的编码
        image_path = image_path.encode('utf-8').decode('utf-8')
    
    # 使用OpenCV读取灰度图 (单通道)
    image = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
    
    if image is None:
        raise FileNotFoundError(f"无法读取图像文件: {image_path}")
    
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # 调整尺寸为1024x1024
    resized = cv2.resize(gray, (512, 512))
    
    # 转换为float32并归一化到[0, 1]
    normalized = resized.astype(np.float32) / 255.0
    
    # 执行标准化: (image - mean) / std
    mean = 0.456
    std = 0.224
    normalized = (normalized - mean) / std
    
    # 添加通道维度 (H, W) -> (1, H, W) -> (1, 1, H, W)
    tensor = torch.from_numpy(normalized).unsqueeze(0).unsqueeze(0)
    
    # 移至指定设备
    return tensor

def loadResnet18(model_path):
    # 加载模型
    model = models.resnet18(weights=None)
    num_ftrs = model.fc.in_features
    # model.fc = torch.nn.Linear(num_ftrs, 1)
    model.fc = nn.Sequential(
        nn.Linear(num_ftrs, 1),
        nn.Sigmoid()  # 添加Sigmoid激活层
    )

    # 修改第一层卷积：输入通道从3改为1
    original_conv1 = model.conv1
    model.conv1 = nn.Conv2d(
        in_channels=1,  # 修改为单通道输入
        out_channels=original_conv1.out_channels,
        kernel_size=original_conv1.kernel_size,
        stride=original_conv1.stride,
        padding=original_conv1.padding,
        bias=original_conv1.bias
    )

    model.load_state_dict(torch.load(model_path, weights_only=True))
    
    model.eval()

    return model


def loadResnet50(model_path):
    # 加载模型
    model = models.resnet50(weights=None)
    num_ftrs = model.fc.in_features
    # model.fc = torch.nn.Linear(num_ftrs, 1)
    model.fc = nn.Sequential(
        nn.Linear(num_ftrs, 1),
        nn.Sigmoid()  # 添加Sigmoid激活层
    )

    # 修改第一层卷积：输入通道从3改为1
    original_conv1 = model.conv1
    model.conv1 = nn.Conv2d(
        in_channels=1,  # 修改为单通道输入
        out_channels=original_conv1.out_channels,
        kernel_size=original_conv1.kernel_size,
        stride=original_conv1.stride,
        padding=original_conv1.padding,
        bias=original_conv1.bias
    )

    model.load_state_dict(torch.load(model_path, weights_only=True))
    
    model.eval()

    return model


def predictBlur(image_path, model):

    # 设备选择
    device = torch.device("cpu")
    # device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.to(device)

    # 加载图像并预处理
    # image = Image.open(image_path).convert('L')
    # image = transform(image).unsqueeze(0).to(device)
    image = opencv_preprocess(image_path).to(device)
    # numpy_array = np.array(image)
    # numpy_array.tofile("py_preprocess.bin")

    # 进行推理
    with torch.no_grad():
        # output = torch.sigmoid(model(image))
        output = model(image)
        blur_prediction = output.item()

    return blur_prediction


if __name__ == "__main__":
    # 设置父目录路径
    parent_dir = "D:\\new_data\\0724_50X\\"
    
    # 确保路径编码正确
    if sys.platform.startswith('win'):
        parent_dir = os.path.abspath(parent_dir)
    
    # 创建结果保存文件
    result_file_path = "D:\\new_data\\newDataTotal.txt"
    results = []  # 用于存储所有推理结果
    
    # 获取所有子目录
    subdirs = [d for d in os.listdir(parent_dir) if os.path.isdir(os.path.join(parent_dir, d))]
    
    # 遍历每个子目录
    for subdir in subdirs:
        subdir_path = os.path.join(parent_dir, subdir)
        
        # 检查是否存在A方向和Q方向文件夹
        direction_folders = ['A', 'Q']
        
        for direction in direction_folders:
            direction_path = os.path.join(subdir_path, direction)
            
            # 检查方向文件夹是否存在
            if not os.path.exists(direction_path):
                print(f"警告: {direction_path} 不存在，跳过")
                continue
                
            print(f"处理: {direction_path}")
            
            # 创建保存文件夹
            save_folder = os.path.join(direction_path, "sharpness08到02新+旧")
            os.makedirs(save_folder, exist_ok=True)
            
            x = []
            y = []
            model = loadResnet18("T3_410_AFModel_250718.pth")
            # model = loadResnet50("best_blur_model.pth")

            # 获取.bmp文件列表
            img_list = os.listdir(direction_path)
            image_files = [f for f in img_list if f.lower().endswith('.bmp')]
            # 按文件名排序
            image_files = natsorted(image_files)
            
            for i, img_name in enumerate(image_files):
                img_path = os.path.join(direction_path, img_name)
                
                try:
                    prediction = predictBlur(img_path, model)
                    print(f"{img_path} {prediction}")
                    x.append(i)
                    y.append(prediction)
                    
                    # 保存结果到列表
                    results.append(f"{img_path} {prediction}")
                    
                except Exception as e:
                    print(f"处理图像失败 {img_path}: {str(e)}")
                    continue

            # 绘制连线图
            plt.figure(figsize=(10, 6))
            plt.plot(x, y, marker='o')

            # 添加标题和坐标轴标签
            plt.title(f'clarity graph - {subdir} - {direction}')
            plt.xlabel('data number')
            plt.ylabel('score')

            # 显示网格线
            plt.grid(True)

            # 保存图像到输出文件夹
            plt.savefig(os.path.join(save_folder, "clarity_graph.png"))
            plt.close()  # 关闭图形以释放内存
    
    # 保存所有结果到txt文件
    with open(result_file_path, 'w', encoding='utf-8') as f:
        for result in results:
            f.write(result + '\n')
    
    print(f"所有推理结果已保存到: {result_file_path}")
    print(f"总共处理了 {len(results)} 个图像文件")
    