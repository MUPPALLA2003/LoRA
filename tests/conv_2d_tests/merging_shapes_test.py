import torch.nn as nn
from src.lora_conv2d import LoRAConv2D

def test_conv_merge_shapes():
    
    C_in,C_out,R,K,S,P = 256,384,8,4,1,0
    layer = LoRAConv2D(C_in,C_out,K,S,P,True,R,16,0.0,False)
    nn.init.normal_(layer.lora_B)
    ref = nn.Conv2d(C_in,C_out,K,S,P)
    a_flat = layer.lora_A.flatten(1)
    delta = layer.lora_B.T @ a_flat
    delta_4d = delta.reshape(C_out,C_in,K,K)
    merged = layer._merge_weights()

    print(f"lora_A : {tuple(layer.lora_A.shape)}")
    print(f"lora_A.flatten(1) : {tuple(a_flat.shape)}")
    print(f"lora_B.T : {tuple(layer.lora_B.T.shape)}")
    print(f"B.T @ A_flat : {tuple(delta.shape)}")
    print(f"reshape -> 4D : {tuple(delta_4d.shape)}")
    print(f"base weight : {tuple(layer.weight.shape)}")
    print(f"merged weight : {tuple(merged.weight.shape)}")
    print(f"nn.Conv2d weight: {tuple(ref.weight.shape)}")

    assert a_flat.shape == (R,C_in * K * K)
    assert delta.shape == (C_out,C_in * K * K)
    assert delta_4d.shape == layer.weight.shape == (C_out,C_in,K,K)
    assert merged.weight.shape == ref.weight.shape
    assert merged.bias.shape == ref.bias.shape == (C_out,)

if __name__ == "__main__":

    test_conv_merge_shapes()
    print("PASS")