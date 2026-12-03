import torch.nn as nn
from src.lora_linear import LoRALinearLayer 

def test_load_pretrained_weights():

    old = nn.Linear(4,4)
    new = LoRALinearLayer(in_features=4,out_features=4,bias=True,
                          rank=2,lora_alpha=4,lora_p=0.0,use_rslora=False)

    new._load_pretrained_weights(old.state_dict())  

    assert (new.weight == old.weight).all()
    assert (new.bias == old.bias).all()
    assert (new.lora_B == 0).all()

if __name__ == "__main__":

    test_load_pretrained_weights()
    print("Weights and biases are successfully loaded")