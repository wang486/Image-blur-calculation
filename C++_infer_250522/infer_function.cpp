int calculateBlurScore(const std::string imgPath, const std::string modelPath, float& score, float score_threshold)
{	
	// 读取输入图像
    cv::Mat ori_image = cv::imread(imgPath);
	if (ori_image.empty()) 
	{
		std::cerr << "Failed to read image: " << imgPath << std::endl;
        return ERR_FAILURE;
    }
	if (ori_image.channels() == 3) 
	{
        cv::cvtColor(ori_image, ori_image, cv::COLOR_BGR2GRAY);
    }
	cv::Mat image;
	// cv::resize(ori_image, image, cv::Size(224, 224), 0, 0, cv::INTER_LINEAR);
	image = PillowResize::resize(ori_image, cv::Size(224, 224), PillowResize::INTERPOLATION_BILINEAR);

	image.convertTo(image, CV_32F, 1.0 / 255.0);
	image = (image - 0.456f) / 0.224f;
	// // compare python and C++ result
	// std::ofstream fout("cpp_preprocess.bin", std::ios::binary);
	// fout.write((char*)image.data, image.total() * image.elemSize());

	// 预处理：调整尺寸、归一化、BGR转RGB
    cv::Mat blob;
    cv::dnn::blobFromImage(
        image, 
        blob, 
        1.0,          // 缩放因子
        cv::Size(),   // 目标尺寸
        cv::Scalar(), // 均值（ImageNet pretrained）
        false,        // 交换RGB通道（BGR→RGB）
        false,        // 裁剪
		CV_32F                         
    );
	if (blob.dims != 4 || blob.size[0] != 1 || blob.size[1] != 1 || blob.size[2] != 224 || blob.size[3] != 224) 
	{
        std::cerr << "Invalid blob shape: " << blob.size << std::endl;
        return ERR_FAILURE;
    }

	// 加载ONNX模型
    cv::dnn::Net net = cv::dnn::readNetFromONNX(modelPath);
	if (net.empty()) 
	{
        std::cerr << "Failed to load model." << std::endl;
        return ERR_FAILURE;
    }
	// 输入Blob到网络
    net.setInput(blob);
    // 执行推理
    cv::Mat output = net.forward();

	// 解析输出
	score = output.ptr<float>()[0];
	if (score < 0.0 && score > 1.0)
	{
		return ERR_FAILURE;
	}
	// 设定阈值划分图片清晰边界，用于粗细调，使清晰变化梯度更大，模糊变化梯度更小，若需要放在算法外部处理更合适，建议阈值为0.5
	// score = std::exp(score - score_threshold);

	return ERR_SUCCESS;
}