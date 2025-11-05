from tools.single_class_tool import YOLORK

if __name__ == '__main__':
    model=YOLORK('/home/orangepi/yolo/post/1016-v8n-relu.rknn',npu='auto')
    # model.image('/home/orangepi/yolo/post/man.jpg')
    # model.video('/home/orangepi/yolo/post/10.mp4')
    model.count('/home/orangepi/yolo/post/10.mp4')


