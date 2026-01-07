import os
import matplotlib.pyplot as plt

def split_data():
    label_txt = "../data/FocusPictures_250508_train/generated_train_data_label_v4.txt"
    new_label_txt = "../data/FocusPictures_250508_train/generated_train_data_label_v6.txt"
    f1 = open(label_txt, "r")
    f2 = open(new_label_txt, "w")

    for line in f1.readlines():
        img_path = line.split(" ")[0].strip()
        gt = float(line.split(" ")[1].strip())
        if "FocusPictures_250508_train" in img_path and gt >= 0.8:
            new_line = line
            f2.write(new_line)
        elif "t10_pointSample" in img_path and gt < 0.5:
            new_line = line
            f2.write(new_line)

def plot_infer_result():
    f = open("cplusplus_infer_result.txt", "r")
    lines = f.readlines()
    x = []
    y = []
    for i, line in enumerate(lines):
        score = float(line.strip())
        x.append(i)
        y.append(score)

        # add Pseudo Label
        # f = open("../data/t10_pointSample/pseudo_label.txt", "w")
        # line = img_path + " " + str(prediction) + "\n"
        # f.write(line)

    # 绘制连线图
    plt.plot(x, y, marker='o')

    # 添加标题和坐标轴标签
    plt.title('clarity graph')
    plt.xlabel('data number')
    plt.ylabel('score')

    # 显示网格线
    plt.grid(True)

    # 显示图形
    plt.show()


if __name__ == "__main__":
    plot_infer_result()