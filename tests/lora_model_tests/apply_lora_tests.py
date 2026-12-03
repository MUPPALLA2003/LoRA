import torch.nn as nn
from src.lora_model import LoRAModel  
from src.lora_linear import LoRALinearLayer 

class Net(nn.Module):

    def __init__(self):

        super().__init__()
        self.q_proj = nn.Linear(4,4)
        self.classifier_proj = nn.Linear(4,4)

def apply_lora_test():

    m = LoRAModel(Net(),rank=2,lora_alpha=4,lora_p=0.0,use_rslora=False,
                  target_modules="proj",exclude_modules="classifier",bias="none")

    assert isinstance(m.model.q_proj,LoRALinearLayer)
    assert not isinstance(m.model.classifier_proj,LoRALinearLayer)

if __name__ == "__main__":

    apply_lora_test()
    print("passed")  


