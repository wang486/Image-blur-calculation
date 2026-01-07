import os
import cv2
import numpy as np
import train


template_folder = "../data/FocusPictures_250508_train/noBlur"


def generate_blurred_image_label(img, min_var, max_var, if_visualize=False):

    blurred, guassian_label = generate_guassian_label(img)
    if min_var != -1 and max_var != -1 and guassian_label != 1.0:
        laplacian_label = generate_laplacian_label(blurred, min_var, max_var)
        label = 0.8 * guassian_label + 0.2 * laplacian_label
        print("using laplacian\n")
    else:
        label = guassian_label
    if if_visualize:
        cv2.imshow(f"no blurred score: {label}", blurred)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    return blurred, label  # 返回图像和回归标签


def generate_guassian_label(img, sigma_range=(0, 80)):
    sigma = np.random.uniform(*sigma_range)  # 随机生成sigma值
    kernel_size = int(6*sigma) // 2 * 2 + 1  # 根据sigma计算核大小
    if kernel_size == 1:
        guassian_label = 1.0
        return img, guassian_label
    blurred = cv2.GaussianBlur(img, (kernel_size, kernel_size), sigma)
    
    normalized_sigma = (sigma - sigma_range[0]) / (sigma_range[1] - sigma_range[0])  # 标签线性分布
    guassian_label = 1 - normalized_sigma

    # 以sigma为4定义清晰模糊边界
    # print("current sigma value is: ", sigma)
    # if sigma <= 4:
    #     normalized_sigma = (sigma - sigma_range[0]) / (4 - sigma_range[0])
    #     guassian_label = 1 - normalized_sigma
    #     guassian_label = 0.3 * guassian_label + 0.7
    # else:
    #     normalized_sigma = (sigma - 4) / (sigma_range[1] - 4)
    #     guassian_label = 1 - normalized_sigma
    #     guassian_label = 0.5 * guassian_label
    return blurred, guassian_label
    # return blurred, np.power(guassian_label, 2) / (np.power(guassian_label, 2) + np.power(1-guassian_label, 2)) if guassian_label <= 0.4 else guassian_label


# 是否考虑标签为gaussian生成和实际laplacian统计加权
def generate_laplacian_label(image, min_var, max_var):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    # 校准到0-1范围（需基于训练集统计）
    normalized_score = (laplacian_var - min_var) / (max_var - min_var)

    return np.clip(normalized_score, 0, 1)  # 标签范围[0,1]

# must confirm have no blurest and blurest data
def cal_train_data_laplacian_var(template_folder):
    min_var = 99999999
    max_var = -1

    img_list = os.listdir(template_folder)
    for img_name in img_list:
        img_path = os.path.join(template_folder, img_name)
        img = cv2.imread(img_path)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()

        min_var = min(min_var, laplacian_var)
        max_var = max(max_var, laplacian_var)

    return min_var, max_var


def generate_blur_label(img_folder, label_folder, if_useLaplacian, if_visualize):

    if if_useLaplacian:
        min_var, max_var = cal_train_data_laplacian_var(template_folder)
        print("Add labels by guassian blur and laplacian cacluation...\n")
        print(f"laplacian cacluation min_var: {min_var} max_var: {max_var}")
    else:
        min_var = -1
        max_var = -1
        print("Add labels by guassian blur...\n")
    
    data_num = 0
    img_list = os.listdir(img_folder)
    generate_rate = 10
    f = open(label_folder, "w")
    for img_name in img_list:
        img_path = os.path.join(img_folder, img_name)
        img = cv2.imread(img_path)
        # if label original as score 1.0
        # must make original no blur
        line = img_path + " " + str(1) + "\n"
        for _ in range(1):
            f.write(line)
            data_num += 1
        for _ in range(generate_rate):
            data, label = generate_blurred_image_label(img, min_var, max_var, if_visualize=if_visualize)
            if if_visualize:
                continue
            data_name = f"label{str(round(label, 5))}_" + img_name
            data_path = os.path.join(img_folder, data_name)
            line = data_path + " " + str(label) + "\n"
            f.write(line)
            data_num += 1
            # # 清晰时要采样 80/4=20倍，避免样本不均衡
            # if label >= 0.7:
            #     for _ in range(20):
            #         f.write(line)
            #         data_num += 1
            # else:
            #     f.write(line)
            #     data_num += 1
            cv2.imwrite(data_path, data)
            
    print(f"generate total data number is {data_num} in " + label_folder)


if __name__ == "__main__":
    # train 250430
    # img_folder = "../data/t10_pointSample/combined_all_tain_val"
    # label_folder = "../data/t10_pointSample/combined_all_label.txt"
    # label_folder_useLaplacian = "../data/t10_pointSample/combined_all_label_useLaplacian.txt"

    # train 250512 add e^x as label
    img_folder = "D:/T10_autorepair/picture/0807/550F11/550F11_1.0"
    label_folder = "D:/T10_autorepair/picture/0807/550F11/test.txt"

    generate_blur_label(img_folder, label_folder, if_useLaplacian=False, if_visualize=False)
    # train 250509
    # img_folder = "../data/FocusPictures_250508_train/genetated_train_data"
    # label_folder = "../data/FocusPictures_250508_train/generated_train_data_label_v2.txt"
    # laplacian统计有问题，应该统计最清楚和最模糊的
    # 但是在生成训练集前就统计了，统计的都是清晰原图，需修改逻辑
    # generate_blur_label(img_folder, label_folder, if_useLaplacian=True, if_visualize=False)

    # train.processTrain()


        

    