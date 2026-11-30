import torch
import torch.nn as nn
from tests.base_layer_tests.test_layer import TestLayer

def test_load_weight_and_bias():

    pretrained_layer = nn.Linear(4,4)
    layer = TestLayer()
    layer._load_pretrained_weights(pretrained_layer.state_dict())
    x = torch.randn(2,4)
    
    assert torch.equal(layer.bias,pretrained_layer.bias)
    assert torch.allclose(layer(x),pretrained_layer(x))

if __name__ == "__main__":

    test_load_weight_and_bias()

    print("Weights Loading Works") 
    print("Bias Loading Works")