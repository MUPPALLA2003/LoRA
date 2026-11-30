import torch.nn as nn
from src.base_layer import LoRABaseLayer 

class TestLayer(nn.Linear,LoRABaseLayer):

    def __init__(self,i=4,o=4,bias=True,rank=4,alpha=16,p=0.0,rs=False):

        nn.Linear.__init__(self,i,o,bias=bias)
        LoRABaseLayer.__init__(self,rank,alpha,p,rs)