<div align="center">

<h1>BioCodec</h1>

<h3>Neural Codecs as Biosignal Tokenizers</h3>

[![arXiv](https://img.shields.io/badge/arXiv-2510.09095-b31b1b)](https://arxiv.org/abs/2510.09095)
[![Paper](https://img.shields.io/badge/Paper-PDF-b31b1b)](https://arxiv.org/pdf/2510.09095)
[![Weights](https://img.shields.io/badge/Hugging%20Face-Weights-f59e0b)](https://huggingface.co/braindecode/biocodec-pretrained)
[![License](https://img.shields.io/badge/License-MIT-3b82f6)](LICENSE)

Kleanthis Avramidis &nbsp; Tiantian Feng &nbsp; Woojae Jeong &nbsp; Jihwan Lee<br>
Wenhui Cui &nbsp; Richard M. Leahy &nbsp; Shrikanth Narayanan

University of Southern California

<img src="assets/overview.png" width="700" alt="BioCodec overview: pre-training and fine-tuning">

</div>

BioCodec is a representation learning framework inspired by neural codecs that captures low-level signal characteristics in the form of discrete tokens. It is pre-trained on thousands of EEG hours and used across clinical diagnostic tasks, sleep physiology, and speech and motor imagery decoding.

## Installation

We recommend a conda environment with ``Python >= 3.12`` :

```bash
conda create -n biocodec python=3.12
conda activate biocodec
```

Clone the repository and install the dependencies:

```bash
git clone https://github.com/klean2050/BioCodec-release.git BioCodec
cd BioCodec
pip install -r requirements.txt
```

## Usage

You can run BioCodec on a random sample:

```bash
python -m biocodec.model
```

## Acknowledgements

In this study we made use of the following repositories:

* [encodec-pytorch](https://github.com/ZhikangNiu/encodec-pytorch)

## Citation

If you use BioCodec in your work, please consider citing the original study:
```
@article{avramidis2025neural,
  title={Neural Codecs as Biosignal Tokenizers},
  author={Avramidis, Kleanthis and Feng, Tiantian and Jeong, Woojae and Lee, Jihwan and Cui, Wenhui and Leahy, Richard M and Narayanan, Shrikanth},
  journal={arXiv preprint arXiv:2510.09095},
  year={2025}
}
```
