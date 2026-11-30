import torch
import torch.nn as nn
from tests.base_layer_tests.test_layer import TestLayer

def test_load_weight():

    pretrained_layer = nn.Linear(4,4,bias=False)
    layer = TestLayer(bias=False)
    x = torch.randn(2,4)

    assert not torch.allclose(layer(x),pretrained_layer(x))

    layer._load_pretrained_weights({"weight":pretrained_layer.weight.data.clone()})
    
    assert torch.allclose(layer(x),pretrained_layer(x))

if __name__ == "__main__":

    test_load_weight()

    print("Weights Loading Works")  