## 量化

为了感知量化，不得不将tinynn与mmseg结合起来，整体思路是通过tinynn重构整个模型M，然后将M看做一个新的backbone，neck/head forward都不做任何操作。最后通过配置QAT hook来实现感知量化训练。

不足：每换一个模型都需要重构模型然后改写成backbone，略有麻烦，不过一般模型不需要经常变换

### 量化步骤

1）训练fp32模型，例如projects/pcd_seg/configs/hrw18_fcn_occupancy.py

2）QAT 模型，projects/pcd_seg/configs/hrw18_fcn_occupancy_qat.py

QAT config需要指定fp32 weight作为pretrain，hook，新的模型backbone与neck/head

3）通过projects/pcd_seg/scripts/ptq.py中接口导出量化tflite

## 量化RKNN模型导出步骤

模型转换路线 pytorch->QAT->tflite->onnx->rknn

tflite转onnx: tf2onnx

python -m tf2onnx.convert --opset 11 --tflite qat_int8_woUp.tflite --output qat_woUp.onnx

note: 尝试过直接pytorch->onnx->rknn，发现多出一些胶水算子影响速度 :(
