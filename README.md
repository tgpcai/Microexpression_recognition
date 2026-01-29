# Microexpression_recognition
基于DNN实现实时分辨人脸微表情

推荐环境：Python 3.9-3.11 + OpenCV + TensorFlow 2.x（使用 tf.compat.v1 兼容 TF1 代码）

demo.py 调用系统摄像头完成实时识别人脸微表情（如需自定义 emoji 目录，可传入 emoji_dir 参数）

main.py 包含训练模型、测试模型的接口

model.py DNN算法的实现（已适配 TF2 的兼容模式）

utils.py 对数据集合的预处理

model这个文件夹包含我已经训练好的模型

你可以自己通过训练数据进行模型的训练，或者可以直接读取我已经训练好的模型

安装示例：
```
pip install tensorflow==2.15 opencv-python numpy pandas pillow matplotlib
```

数据集的下载地址：https://www.kaggle.com/c/challenges-in-representation-learning-facial-expression-recognition-challenge/data

由于中科院微表情数据集不好公众，所以有需要请私信我！
