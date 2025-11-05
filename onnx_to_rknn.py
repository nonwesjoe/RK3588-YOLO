from rknn.api import RKNN

DATASET_PATH = 'images.txt'
OUTPUT_PATH = 'best.rknn'
DEFAULT_QUANT = True
ONNX_PATH='best.onnx'
PLATFORM='rk3588'
DO_QUANT=True

# Create RKNN object
rknn = RKNN(verbose=False)
rknn.config(mean_values=[[0, 0, 0]], std_values=[
                [255, 255, 255]], target_platform=PLATFORM)

# Load model
print('--> Loading model')
ret = rknn.load_onnx(model=ONNX_PATH)

# Build model
print('--> Building model')
ret = rknn.build(do_quantization=DO_QUANT, dataset=DATASET_PATH)

# Export rknn model
print('--> Export rknn model')
ret = rknn.export_rknn(OUTPUT_PATH)

# Release
rknn.release()
