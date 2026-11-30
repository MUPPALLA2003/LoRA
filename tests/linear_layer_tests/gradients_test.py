import torch
import torch.nn as nn
from src.lora_linear import LoRALinearLayer  

def model(i=8,o=6,bias=True,rank=4,alpha=16,p=0.0,rs=False):

    return LoRALinearLayer(i,o,bias,rank,alpha,p,rs)

def test_pretrained_weights():

    for bias in (True, False):

        pretrained_layer = nn.Linear(8,6,bias=bias)
        layer = model(bias=bias)
        layer._load_pretrained_weights(pretrained_layer.state_dict())
        x = torch.randn(3,8)

        assert torch.allclose(layer(x),pretrained_layer(x),atol=1e-6)

def test_trainable_params():

    for bias in (True,False):

        layer = model(bias=bias)
        trainable = {n for n, p in layer.named_parameters() if p.requires_grad}

        assert trainable == {"lora_A","lora_B"}

if __name__ == "__main__":

    test_pretrained_weights()
    test_trainable_params()