import torch.nn as nn
from src.lora_linear import LoRALinearLayer 

def test_merged_weight_dimensions():

    I,O,r = 8, 6, 4                      
    merged = LoRALinearLayer(I,O,True,r,16,0.0,False)._merge_weights()
    print(merged.weight.shape)

    assert merged.weight.shape == nn.Linear(I,O).weight.shape   
    

if __name__ == "__main__":

    test_merged_weight_dimensions()
    print("PASS")