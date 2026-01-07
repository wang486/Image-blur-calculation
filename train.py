import os
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from torch import nn, optim
from torch.optim import lr_scheduler
from PIL import Image
import cv2
import numpy as np

# 自定义数据集类
class BlurDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        annotations_file = open(root_dir, "r")
        self.transform = transform
        self.annotations = annotations_file.readlines()

    def __len__(self):
        return len(self.annotations)

    def __getitem__(self, idx):
        annotation_list = self.annotations[idx].split(" ")
        if len(annotation_list) != 2:
            raise TypeError("label txt type error!")
        img_name = os.path.normpath(annotation_list[0].strip())
        
        # 检查文件是否存在
        if not os.path.exists(img_name):
            print(f"Warning: Image file not found: {img_name}")
            # 返回一个默认图像或跳过这个样本
            # 这里我们创建一个全零图像作为占位符
            default_image = torch.zeros(1, 512, 512, dtype=torch.float32)
            blur_label = float(annotation_list[1].strip())
            label = torch.tensor(blur_label, dtype=torch.float32)
            return default_image, label
        
        # image = Image.open(img_name).convert('L')  # C++用opencv推理，这里需要适配
        # if self.transform:
        #     image = self.transform(image)
        try:
            image = opencv_preprocess(img_name)
        except Exception as e:
            print(f"Error processing image {img_name}: {e}")
            # 返回默认图像
            default_image = torch.zeros(1, 512, 512, dtype=torch.float32)
            blur_label = float(annotation_list[1].strip())
            label = torch.tensor(blur_label, dtype=torch.float32)
            return default_image, label
        
        # 假设模糊度标签存储在文件名中，需根据实际情况修改
        blur_label = float(annotation_list[1].strip())
        label = torch.tensor(blur_label, dtype=torch.float32)
        return image, label

def opencv_preprocess(image_path):
    # 使用OpenCV读取灰度图 (单通道)
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Image not found at {image_path}")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # 调整尺寸为512x512
    resized = cv2.resize(gray, (512, 512))
    
    # 转换为float32并归一化到[0, 1]
    normalized = resized.astype(np.float32) / 255.0
    
    # 执行标准化: (image - mean) / std
    mean = 0.456
    std = 0.224
    normalized = (normalized - mean) / std
    
    # 添加通道维度 (H, W) -> (1, H, W)
    tensor = torch.from_numpy(normalized).unsqueeze(0)
    
    return tensor

# def dataTransform():
#     return transforms.Compose([
#         # transforms.Resize((1024, 1024)),
#         transforms.Resize((224, 224)),
#         transforms.ToTensor(),
#         # transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
#         transforms.Normalize(mean=[0.456], std=[0.224]),
#         # transforms.Normalize(mean=[0.0], std=[1.0]),
#         # transforms.Normalize(mean=[0.0, 0.0, 0.0], std=[1, 1, 1])
#         # transforms.ColorJitter(brightness=0.3)
#     ])

def createRegResnet18():
    model = models.resnet18(weights=None)
    # use resnet18 official pretrained
    # model.load_state_dict(torch.load("resnet18_pretrained.pth"))
    num_ftrs = model.fc.in_features
    # model.fc = nn.Linear(num_ftrs, 1)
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
    # 初始化新卷积层权重（可选）
    # nn.init.kaiming_normal_(model.conv1.weight, mode='fan_out', nonlinearity='relu')

    # use resnet18 custom pretrained
    model.load_state_dict(torch.load("T3_410_AFModel_250718.pth", weights_only=True))

    return model


def createRegResnet50():
    model = models.resnet50(weights=True)
    # use resnet18 official pretrained
    # model.load_state_dict(torch.load("resnet18_pretrained.pth"))
    num_ftrs = model.fc.in_features
    # model.fc = nn.Linear(num_ftrs, 1)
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
    # 初始化新卷积层权重（可选）
    nn.init.kaiming_normal_(model.conv1.weight, mode='fan_out', nonlinearity='relu')

    # use resnet18 custom pretrained
    # model.load_state_dict(torch.load(""))

    return model


def processTrain():

    # params setting
    # train_data_folder = "../data/t10_pointSample/combined_all_label_useLaplacian.txt"
    # val_data_folder = "../data/t10_pointSample/combined_all_label_useLaplacian.txt"
    # train_data_folder = "../data/T10_data_train_250526/label.txt"
    # val_data_folder = "../data/T10_data_train_250526/label.txt"
    # train_data_folder = "../data/t10_pointSample/combined_all_label.txt"
    # val_data_folder = "../data/t10_pointSample/combined_all_label.txt"
    # test_data_folder = "../data/JOP_20250421_125706_213_LR08"
    train_data_folder = "newDataTotal.txt"
    # val_data_folder = "F:\\Proj_T3T5Cell\\train_data\\t3\\Autofocus\\0716\\labels_new.txt"
    batch_size = 64 #32
    num_epochs = 20 #50
    learning_rate = 0.001 # 0.01
    lr_step_size = 10

    # 数据预处理
    # transform = dataTransform()

    # 创建数据集和数据加载器
    # train_dataset = BlurDataset(root_dir=train_data_folder, transform=transform)
    train_dataset = BlurDataset(root_dir=train_data_folder)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, num_workers=0, shuffle=True)

    # val_dataset = BlurDataset(root_dir=val_data_folder, transform=transform)
    # val_loader = DataLoader(val_dataset, batch_size=batch_size, num_workers=16, shuffle=False)

    # test_dataset = BlurDataset(root_dir=test_data_folder, transform=transform)
    # test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    # 构建模型
    model = createRegResnet18()
    # model = createRegResnet50()

    # 定义损失函数和优化器
    criterion = nn.MSELoss()
    optimizer = optim.SGD(model.parameters(), lr=learning_rate, momentum=0.9)
    # 定义学习率调度器
    scheduler = lr_scheduler.StepLR(optimizer, step_size=lr_step_size, gamma=0.1)

    # 设备选择
    print(torch.cuda.is_available())
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    # device = torch.device("cpu")
    model.to(device)

    # 训练模型
    # best_val_loss = float('inf')
    best_train_loss = float('inf')
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        for i, (images, labels) in enumerate(train_loader):
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()

            outputs = model(images).squeeze()
            # # 打印预测值和真实标签的形状
            # print(f"Output shape: {outputs.shape}")
            # print(f"Labels shape: {labels.shape}")
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

            print(f'Epoch {epoch + 1}, Iter {(i + 1) * batch_size}/{(len(train_loader) * batch_size)}, Lr {optimizer.param_groups[0]["lr"]}, Train Loss: {running_loss / (i + 1)}')

        print(f'Epoch {epoch + 1} finished, Train Loss: {running_loss / len(train_loader)}')

        # 在验证集上评估模型
        # model.eval()
        # val_loss = 0.0
        # with torch.no_grad():
        #     for images, labels in val_loader:
        #         images, labels = images.to(device), labels.to(device)
        #         outputs = model(images).squeeze()
        #         loss = criterion(outputs, labels)
        #         val_loss += loss.item()

        # print(f'Epoch {epoch + 1}, Validation Loss: {val_loss / len(val_loader)}')

        # 更新学习率
        scheduler.step()

        # 保存最佳模型
        # if val_loss < best_val_loss:
        #     best_val_loss = val_loss
        #     torch.save(model.state_dict(), 'best_blur_model.pth')
        if running_loss < best_train_loss:
            best_train_loss = running_loss
            torch.save(model.state_dict(), 'T3_410_AFModel_250718.pth')

    # # 在测试集上评估最终模型
    # model.load_state_dict(torch.load('best_blur_model.pth'))
    # model.eval()
    # test_loss = 0.0
    # with torch.no_grad():
    #     for images, labels in test_loader:
    #         images, labels = images.to(device), labels.to(device)
    #         outputs = model(images).squeeze()
    #         loss = criterion(outputs, labels)
    #         test_loss += loss.item()

    # print(f'Test Loss: {test_loss / len(test_loader)}')    


if __name__ == "__main__":
    processTrain()