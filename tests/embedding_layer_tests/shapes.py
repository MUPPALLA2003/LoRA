import torch.nn as nn
from src.lora_embedding import LoRAEmbedding  

def test_embedding_shapes():

    vocab,dim,r = 20,8,4                    
    layer = LoRAEmbedding(vocab,dim,r,16,0.0,False)
    pretrained_layer = nn.Embedding(vocab,dim)
    print(pretrained_layer.weight.shape)
    print(layer.lora_A.shape)
    print(layer.lora_B.shape)
    print(layer._merge_weights().weight.shape)

    assert layer.weight.shape == pretrained_layer.weight.shape == (vocab,dim)
    assert layer.lora_A.shape == (vocab,r)
    assert layer.lora_B.shape == (r,dim)
    assert (layer.lora_A @ layer.lora_B).shape == pretrained_layer.weight.shape
    assert layer._merge_weights().weight.shape == pretrained_layer.weight.shape

if __name__ == "__main__":

    test_embedding_shapes()
    print("PASS")