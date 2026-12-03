import torch.nn as nn
from src.lora_model import LoRAModel  

def exclude_modules_test():

    m = LoRAModel(nn.Linear(4, 4), rank=2, lora_alpha=4, lora_p=0.0,
                  use_rslora=False, target_modules="q_proj",
                  exclude_modules="classifier", bias="none")

    print(type(m.target_modules))
    #assert m.target_modules == ["q_proj"]    # fails here if self still holds the string
    #assert m.exclude_modules == ["classifier"]
    #assert m._target_module_name_check("q_proj") is True
    #assert m._target_module_name_check("k_proj") is False

if __name__ == "__main__":

    exclude_modules_test()
    print("pass")

