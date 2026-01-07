import os
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from torch import nn, optim
from torch.optim import lr_scheduler
from PIL import Image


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
        image = Image.open(img_name).convert('L')  # C++用open cv推理，这里需要适配
        if image is None:
            raise FileNotFoundError(f"{img_name} is not found!")
        # 假设模糊度标签存储在文件名中，需根据实际情况修改
        blur_label = float(annotation_list[1].strip())
        if self.transform:
            image = self.transform(image)
        label = torch.tensor(blur_label, dtype=torch.float32)
        return image, label


def dataTransform():
    return transforms.Compose([
        # transforms.Resize((1360, 1016)),
        # transforms.Resize((680, 510)),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        # transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        transforms.Normalize(mean=[0.456], std=[0.224]),
        # transforms.Normalize(mean=[0.0], std=[1.0]),
        # transforms.Normalize(mean=[0.0, 0.0, 0.0], std=[1, 1, 1])
        # transforms.ColorJitter(brightness=0.3)
    ])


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
    model.load_state_dict(torch.load("best_blur_model_250430_pretrained.pth", weights_only=True))
    #model.load_state_dict(torch.load("resnet18_pretrained.pth", weights_only=True))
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
    train_data_folder = "train_image_path.txt"
    val_data_folder = "../data/FocusPictures_250508_train/gen_train_data_250522.txt"
    # train_data_folder = "../data/t10_pointSample/combined_all_label.txt"
    # val_data_folder = "../data/t10_pointSample/combined_all_label.txt"
    # test_data_folder = "../data/JOP_20250421_125706_213_LR08"
    batch_size = 32
    num_epochs = 10 # 50
    learning_rate = 0.01 # 0.01
    lr_step_size = 3

    # 数据预处理
    transform = dataTransform()

    # 创建数据集和数据加载器
    train_dataset = BlurDataset(root_dir=train_data_folder, transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, num_workers=16, shuffle=True)

    # val_dataset = BlurDataset(root_dir=val_data_folder, transform=transform)
    # val_loader = DataLoader(val_dataset, batch_size=batch_size, num_workers=16, shuffle=False)

    # test_dataset = BlurDataset(root_dir=tes t_data_folder, transform=transform)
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
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    #device = torch.device("cpu")
    model.to(device)

    # 训练模型
    best_val_loss = float('inf')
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
            torch.save(model.state_dict(), 'best_blur_model_0808.pth')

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