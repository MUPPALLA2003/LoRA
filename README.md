LoRA from Scratch

A research-grade implementation of LoRA in pure PyTorch.
Low-rank adapters, rsLoRA scaling and weight merging, all written by hand.

No peft. Validated by fine-tuning BERT on IMDB sentiment: 93.3% test accuracy while training only rank-8 adapters, up from 51.2% for the frozen baseline.

Features
Component	Description
LoRA adapters	Trainable low-rank A / B matrices alongside frozen linear layers
rsLoRA scaling	Rank-stabilized scaling, alpha / sqrt(r)
Merging	Folds adapters back into the base weights, with verified equivalence
Tests	Unit tests for adapter layers and merge correctness
Results

BERT fine-tuned on IMDB sentiment classification.

Model	Test accuracy	Test loss
Frozen baseline (no fine-tuning)	51.18%	0.6915
LoRA	93.30%	0.2262
LoRA, adapters merged	93.30%	0.2262

Merged and unmerged models give the same accuracy, which confirms the merge logic. For comparison, QLoRA reaches 92.72% with a 4-bit base.

Training loss

LoRA training loss

Loss drops sharply in the first few hundred steps and settles near 0.1.

Training configuration
Setting	Value
Base model	BERT
Dataset	IMDB
LoRA rank (r)	8
LoRA alpha	8
Scaling	rsLoRA
Bias	none
Batch size	16
Epochs	3 (4,689 steps)
Repository structure
text
LoRA/
├── configs/        Experiment configs
├── src/            Core implementation (adapters, merging)
├── training/       Training and evaluation scripts
├── utils/          Helpers
├── tests/          Unit tests
├── pyproject.toml
├── requirements.txt
└── LICENSE
Getting started

Install:

bash
git clone https://github.com/MUPPALLA2003/LoRA.git
cd LoRA
pip install -r requirements.txt

Train:

bash
python -m training.train --config configs/bert_config.yaml

Run tests:

bash
pytest tests/
How it works
Freeze. The pretrained weight W is frozen.
Adapt. A trainable low-rank update ΔW = (alpha / sqrt(r)) · B A is added, with A ∈ R^{r×k} and B ∈ R^{d×r}. Only A and B receive gradients.
Forward. y = W x + ΔW x.
Merge. After training, W' = W + ΔW, so inference has zero adapter overhead.
Model weights

Trained adapter and merged weights are on Hugging Face: KOMAL07/bert-imdb-sentiment-lora-from-scratch

Companion project: MUPPALLA2003/QLoRA

References
Hu et al., LoRA: Low-Rank Adaptation of Large Language Models (2021)
Kalajdzievski, A Rank Stabilization Scaling Factor for Fine-Tuning with LoRA (2023)
License

Released under the MIT License.