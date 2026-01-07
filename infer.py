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


# 定义数据预处理
transform = transforms.Compose([
    # transforms.Resize((1024, 1024)),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    # transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    transforms.Normalize(mean=[0.456], std=[0.224])
    # transforms.Normalize(mean=[0.0], std=[1.0])
])

# def opencv_preprocess(image_path):
#     # 使用OpenCV读取灰度图 (单通道)
#     image = cv2.imread(image_path)
#
#     if image is None:
#         raise FileNotFoundError(f"Image not found at {image_path}")
#
#     gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
#
#
#     # 调整尺寸为1024x1024
#     resized = cv2.resize(gray, (512, 512))
#
#     # 转换为float32并归一化到[0, 1]
#     normalized = resized.astype(np.float32) / 255.0
#
#     # 执行标准化: (image - mean) / std
#     mean = 0.456
#     std = 0.224
#     normalized = (normalized - mean) / std
#
#     # 添加通道维度 (H, W) -> (1, H, W) -> (1, 1, H, W)
#     tensor = torch.from_numpy(normalized).unsqueeze(0).unsqueeze(0)
#
#     # 移至指定设备
#     return tensor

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
    image = Image.open(image_path).convert('L')
    image = transform(image).unsqueeze(0).to(device)
    # image = opencv_preprocess(image_path).to(device)
    # numpy_array = np.array(image)
    # numpy_array.tofile("py_preprocess.bin")

    # 进行推理
    with torch.no_grad():
        # output = torch.sigmoid(model(image))
        output = model(image)
        blur_prediction = output.item()

    return blur_prediction


if __name__ == "__main__":

    # img_group = [
    #     'TY5456B0Q7C63',
    #     'TY5456B09MB3N',
    #     'TY5456B09SB1P',
    #     'TY5456B14FA13',
    #     'TY5456C0B6A41',
    #     'TY5456C0FFA31',
    #     'TY5456C0KLB3E',
    #     'TY5456C0PDC71',
    #     'TY5456C0VED5N',
    #     'TY5456C02QC53',
    #     'TY5456E0B1A24',
    #     'TY5456E0CAC61',
    #     'TY5456E0CAC72',
    #     'TY5456E0HAB3J',
    #     'TY545650AQD5F',
    # ]
    img_group = [
        'TY5456W0BDA38',
        'TY5456W01PB3N',
        'TY545730BGD8M',
        'TY545730HKC59',
        'TY5457203AD8Q',
    ]
    for n in range(len(img_group) ):
        img_folder = "E:\\0805\\" + img_group[n] + '\\'
        save_folder = img_folder + "sharpness08-02+3暗数据组"
        os.makedirs(save_folder, exist_ok=True)
        x = []
        y = []
        model = loadResnet18("T3_410_AFModel_250718.pth")
        # model = loadResnet50("best_blur_model.pth")

        img_list = os.listdir(img_folder)
        image_files = [f for f in img_list if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
        # 按文件名排序
        image_files = natsorted(image_files)
        for i, img_name in enumerate(image_files):

            img_path = os.path.join(img_folder, img_name)
            img_save_path = os.path.join(save_folder, img_name)
            prediction = predictBlur(img_path, model)
            # if prediction < 0.9:
            #     shutil.move(img_path, "F:\\Proj_AutoFocus\\code\\blurEstimate\data\\T10_data_train_250526\\blur\\")
            # prediction = np.exp(prediction-0.6)
            print(f"{img_path} {prediction}")
            x.append(i)
            y.append(prediction)

            img = cv2.imread(img_path)
            cv2.putText(img, f'{prediction:.6f}', 
                                (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            cv2.imwrite(img_save_path, img)

            # add Pseudo Label
            # f = open("../data/t10_pointSample/pseudo_label.txt", "w")
            # line = img_path + " " + str(prediction) + "\n"
            # f.write(line)
            # break

        # 绘制连线图
        plt.plot(x, y, marker='o')

        # 添加标题和坐标轴标签
        plt.title('clarity graph')
        plt.xlabel('data number')
        plt.ylabel('score')

        # 显示网格线
        plt.grid(True)

        # 保存图像到 output 文件夹
        plt.savefig(os.path.join(save_folder, "clarity_graph.png"))

        # 清除当前图形，为下一次循环做准备
        plt.clf()

        # 显示图形
        # plt.show()

    