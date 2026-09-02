import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from .base_layer import LoRABaseLayer

class LoRAConv2D(nn.Conv2d,LoRABaseLayer):

    def __init__(self,in_channels:int,out_channels:int,kernel_size:int,stride:int,padding:int,bias:bool,rank:int,lora_alpha:int,lora_dropout:float,use_rslora:bool,**kwargs) -> None:

        nn.Conv2d.__init__(self,
                           in_channels=in_channels, 
                           out_channels=out_channels, 
                           kernel_size=kernel_size, 
                           stride=stride, 
                           padding=padding, 
                           bias=bias, 
                           **kwargs)

        LoRABaseLayer.__init__(self,
                               rank=rank, 
                               lora_alpha=lora_alpha, 
                               lora_dropout=lora_dropout, 
                               use_rslora=use_rslora)

        assert rank > 0, "Rank must be greater than zero"

        self.weight.requires_grad = False

        self.lora_A = nn.Parameter(torch.zeros(rank,self.in_channels,*self.kernel_size))
        self.lora_B = nn.Parameter(torch.zeros(rank,self.out_channels))

        self._initialize_weights(self.lora_A)

    def _initialize_weights(self,layer:nn.Parameter) -> None:
    
        nn.init.kaiming_uniform_(layer,a=math.sqrt(5))

    def _merge_weights(self):

        lora_A_flatten = self.lora_A.flatten(1)
        lora_weight = self.lora_B.T @ lora_A_flatten
        lora_weight = lora_weight.reshape(self.out_channels,self.in_channels,*self.kernel_size)

        merged_weight = self.weight.data + lora_weight
        state_dict = {"weight" : merged_weight}

        if self.bias is not None:

            state_dict["bias"] = self.bias.data

        merged_conv = nn.conv2d(self.in_channels, 
                                self.out_channels,
                                kernel_size=self.kernel_size, 
                                stride=self.stride, 
                                padding=self.padding,
                                bias=True if self.bias is not None else False,
                                dilation=self.dilation,
                                groups=self.groups)

        merged_conv.load_state_dict(state_dict)

        return merged_conv

    def forward(self,x:torch.Tensor) -> torch.Tensor:

        original_out = F.conv2d(input=x, 
                                weight=self.weight, 
                                bias=self.bias,
                                stride=self.stride, 
                                padding=self.padding,
                                dilation=self.dilation,
                                groups=self.groups)

        lora_A_output = F.conv2d(input=x, 
                                weight=self.lora_A, 
                                bias=None,
                                stride=self.stride, 
                                padding=self.padding,
                                dilation=self.dilation,
                                groups=self.groups)

        lora_A_output = lora_A_output.permute(0,2,3,1)
        lora_output = (self.lora_drop(lora_A_output) @ self.lora_B) * self.scaling
        lora_output = lora_output.permute(0,3,1,2)
        output = original_out + lora_output

        return output

         

   