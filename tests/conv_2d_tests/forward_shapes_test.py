import torch
import torch.nn as nn
import torch.nn.functional as F
from src.lora_conv2d import LoRAConv2D

def test_conv_forward_shapes():
    N,C_in,C_out,R,K,S,P = 2,3,5,4,3,2,1
    H,W = 16,12                                    
    H_out = (H + 2 * P - K) // S + 1               
    W_out = (W + 2 * P - K) // S + 1                
    layer = LoRAConv2D(C_in,C_out,K,S,P,True,R,16,0.0,False)
    nn.init.normal_(layer.lora_B)
    x = torch.randn(N,C_in,H,W)
    out = layer(x)
    base = F.conv2d(x,layer.weight,layer.bias,stride=S,padding=P)
    a_out = F.conv2d(x,layer.lora_A,None,stride=S,padding=P)
    a_perm = a_out.permute(0,2,3,1)
    b_out = a_perm @ layer.lora_B
    b_perm = b_out.permute(0,3,1,2)

    print(f"input x : {tuple(x.shape)}")
    print(f"base conv : {tuple(base.shape)}")
    print(f"lora_A conv : {tuple(a_out.shape)}")
    print(f"permute -> NHWC : {tuple(a_perm.shape)}")
    print(f"@ lora_B : {tuple(b_out.shape)}")
    print(f"permute -> NCHW  : {tuple(b_perm.shape)}")
    print(f"final output : {tuple(out.shape)}")

    assert layer.weight.shape == (C_out,C_in,K,K)
    assert layer.lora_A.shape == (R,C_in,K,K)
    assert layer.lora_B.shape == (R,C_out)
    assert base.shape == (N,C_out,H_out,W_out)
    assert a_out.shape == (N,R,H_out,W_out)
    assert a_perm.shape == (N,H_out,W_out,R)
    assert b_out.shape == (N,H_out,W_out,C_out)
    assert b_perm.shape == base.shape
    assert out.shape == base.shape == (N,C_out,H_out,W_out)

if __name__ == "__main__":

    test_conv_forward_shapes()
    print("PASS")