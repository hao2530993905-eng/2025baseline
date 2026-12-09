"""复用相同 CUDA 运算，减少 Python 逐个启动 GPU 内核的开销。"""

import torch
from torch import nn


class CudaGraphModel(nn.Module):
    """按输入形状缓存 CUDA Graph；不融合算子，不改变模型计算精度。"""

    def __init__(self, model):
        super().__init__()
        self.model = model
        self.graphs = {}
        # 同一模型的图按顺序重放，共享临时显存，避免不同尾批各占一份工作区。
        self.pool = torch.cuda.graph_pool_handle()
        self.capture_stream = torch.cuda.Stream()
        self.eval()

    @torch.inference_mode()
    def forward(self, images):
        key = (tuple(images.shape), images.dtype, images.device)
        if key not in self.graphs:
            inputs = torch.empty_like(images)
            stream = self.capture_stream
            stream.wait_stream(torch.cuda.current_stream())
            # 先在独立流预热原模型，完成 cuBLAS、cuDNN 等运行库的初始化。
            with torch.cuda.stream(stream):
                inputs.copy_(images)
                for _ in range(3):
                    self.model(inputs)
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream, pool=self.pool):
                outputs = self.model(inputs)
            self.graphs[key] = graph, inputs, outputs

        graph, inputs, outputs = self.graphs[key]
        inputs.copy_(images)
        graph.replay()
        # 返回独立结果，防止下一次重放覆盖前一帧输出，也允许检测后处理原地修改。
        if isinstance(outputs, torch.Tensor):
            return outputs.clone()
        return {name: value.clone() for name, value in outputs.items()}
