## Branch-Conflict-Aware Optimization via Gradient Compatibility for CLIP-Based Weakly Supervised Video Anomaly Detection

## Abstract

Recent CLIP-based weakly supervised video anomaly detection methods improve temporal anomaly localization by combining visual anomaly scoring with text-guided semantic alignment. However, these two objectives are usually optimized with fixed weights, which can be sub-optimal under video-level supervision because binary anomaly discrimination and category-aware alignment may emphasize different temporal evidence.

To address this issue, we propose **Branch-Conflict-Aware Optimization via Gradient Compatibility for CLIP-Based Weakly Supervised Video Anomaly Detection (BCAO-VAD)**. BCAO-VAD measures the gradient compatibility between the visual anomaly scoring branch and the text-guided alignment branch on shared trainable video-adaptation parameters, and dynamically reweights the alignment objective to reduce harmful branch interference. In addition, we introduce a controllable metric-aware ranking regularization module, including top-K anomaly ranking and hard-normal suppression, to improve the ordering of high-confidence anomaly responses.

Experiments on **XD-Violence** and **UCF-Crime** show that BCAO-VAD improves the reproduced CLIP-based baseline from **84.80% to 85.70% AP** on XD-Violence and obtains **88.13% AUC** on UCF-Crime.

![Framework](figures/framework.png)

## Environment

The code is developed and tested with PyTorch.

A typical environment can be created as follows:

```bash
conda create -n bcao-vad python=3.8 -y
conda activate bcao-vad
pip install -r requirements.txt
```


## Data Preparation

### Features

We use pre-extracted CLIP features following the CLIP-based WSVAD setting.  
Please download the XD-Violence and UCF-Crime features from the official VadCLIP repository or prepare them with the same feature extraction protocol.

- VadCLIP repository: https://github.com/nwpu-zxr/VadCLIP

After downloading the features, place them under:

```text
database/
```

A recommended structure is:

```text
database/
├── XD-Violence/
│   └── ...
└── UCF-Crime/
    └── ...
```

### Directory Structure

After downloading the features, please organize the repository as follows:

```text
BCAO-VAD/
├── src/
├── tools/
├── list/
├── database/
├── model/
├── figures/
├── README.md
└── LICENSE
```

Please update the feature paths in the CSV files located in the `list/` directory, for example:

```text
list/xd_CLIP_rgb.csv
list/xd_CLIP_rgbtest.csv
list/ucf_CLIP_rgb.csv
list/ucf_CLIP_rgbtest.csv
```

Make sure the feature paths and annotations match your local directory.

## Training

Before training, please check the dataset paths in `src/xd_option.py` and `src/ucf_option.py`.

### XD-Violence

```bash
python xd_train.py
```

### UCF-Crime

```bash
python ucf_train.py
```

## Testing

We will provide pretrained model weights to reproduce the reported results.

1. Download the `.pth` files from https://pan.quark.cn/s/8e074b62aae4.
2. Place the downloaded weights into the `model/` folder.

Evaluate on XD-Violence:

```bash
python xd_test.py
```

Evaluate on UCF-Crime:

```bash
python ucf_test.py 
```



## Results

| Method       | UCF-Crime (AUC/%) | XD-Violence (AP/%) |
|:-------------| :---: | :---: |
| **BCAO-VAD** | **88.13** | **85.70** |


## Acknowledgement

We thank the authors of the following repositories and projects for their valuable work:

- [VadCLIP](https://github.com/nwpu-zxr/VadCLIP)
- [CLIP](https://github.com/openai/CLIP)

## Citation

If you find this repository useful for your research, please consider citing our paper:

```bibtex
@article{bcao_vad_2026,
  title   = {Branch-Conflict-Aware Optimization for CLIP-Based Weakly Supervised Video Anomaly Detection},
  author  = {},
  journal = {},
  year    = {2026}
}
```

The citation entry will be updated after publication.
