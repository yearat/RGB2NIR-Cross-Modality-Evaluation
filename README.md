
# **Evaluating Cross-Modality Generalization in Deep RGB-to-NIR Image Translation**
> Md Yearat Hossain, David Ayala Cabrera, Soumyabrata Dev 

## Summary

Near-infrared (NIR) imaging is widely used in environmental monitoring and vegetation analysis, but dedicated NIR sensors are costly and difficult to deploy compared to standard RGB cameras. Deep learning based visible to NIR translation offers a low-cost alternative, yet most models are trained on narrow, domain-specific datasets, leaving their cross-modality robustness largely unexplored. In this work, we investigate how well RGB-to-NIR models generalize by training them on two distinct datasets, an aerial crop dataset and a satellite dataset, and evaluating their performance across modalities. Our results show that models trained on a single dataset perform best within their own domain, while training on a combined dataset improves generalization and produces more robust NIR predictions across diverse imagery.

## Setup
- Make Conda Environment

```bash
conda  create  -n  LYT_Torch  python=3.9  -y
conda  activate  LYT_Torch
```

- Install Dependencies

```bash

conda  install  pytorch  torchvision  torchaudio  pytorch-cuda=11.8  -c  pytorch  -c  nvidia
pip  install  matplotlib  scikit-learn  scikit-image  opencv-python  yacs  joblib  natsort  h5py  tqdm  tensorboard
pip  install  einops  gdown  addict  future  lmdb  numpy  pyyaml  requests  scipy  yapf  lpips  thop  timm

```

### Prepare Datasets


<summary>

<b>Datasets should be organized as follows:</b>

</summary>

  

```

|--dataset

| |--Canola

| | |--Train

| | | |--RGB

| | | | ...

| | | |--NIR

| | | | ...

| | |--Test

| | | |--RGB

| | | | ...

| | | |--NIR

| | | | ...

```
### Test

You can test the model using the following commands. Pre-trained weights are available at ```trained_weights``` folder. GT Mean evaluation is <b>disabled</b> in our experiments but can be activated by setting the boolean flag ```gt_mean=True``` in the ```compute_psnr()``` method under the ```test.py``` file.


  

```bash

python  test_fix.py

```

  

**Note:** Please modify the dataset and trained weight paths in ```test_fix.py``` as per your requirements.
