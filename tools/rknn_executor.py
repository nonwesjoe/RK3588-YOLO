from rknn.api import RKNN


class RKNN_model_container():
    def __init__(self, model_path, target=None, device_id=None,core_mask='auto') -> None:
        rknn = RKNN()
        # chose npu
        if core_mask=='npu_0':
            npu=RKNN.NPU_CORE_0
        elif core_mask=='npu_1':
            npu=RKNN.NPU_CORE_1
        elif core_mask=='npu_2':
            npu=RKNN.NPU_CORE_2
        elif core_mask=='npu_all':
            npu=RKNN.NPU_CORE_ALL
        else:
            npu=RKNN.NPU_CORE_AUTO
        # Direct Load RKNN Model
        rknn.load_rknn(model_path)

        print('--> Init runtime environment')
        if target==None:
            ret = rknn.init_runtime()
        else:
            ret = rknn.init_runtime(target=target, device_id=device_id,core_mask=npu)
        if ret != 0:
            print('Init runtime environment failed')
            exit(ret)
        print('done')
        
        self.rknn = rknn

    # def __del__(self):
    #     self.release()

    def run(self, inputs):
        if self.rknn is None:
            print("ERROR: rknn has been released")
            return []

        if isinstance(inputs, list) or isinstance(inputs, tuple):
            pass
        else:
            inputs = [inputs]

        result = self.rknn.inference(inputs=inputs)
    
        return result

    def release(self):
        self.rknn.release()
        self.rknn = None