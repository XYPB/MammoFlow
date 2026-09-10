# Mammography Stable Diffusion 3.5 Fine-tuning

## Environment Setup

```bash
conda create -n diffuser python=3.10 -y
conda install pytorch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 pytorch-cuda=12.4 -c pytorch -c nvidia
pip install cuda-toolkit=12.4 -c nvidia

git clone https://github.com/huggingface/diffusers
cd diffusers
pip install -e .


pip install accelerate==1.11.0 transformers==4.57.1 ftfy tensorboard datasets==4.3.0
pip install peft==0.17.1 argostranslate==1.9.6 googletrans==4.0.2 textblob==0.17.1
pip install scikit-learn pydicom bitsandbytes==0.48.1 prodigyopt==1.1.2 
pip install nltk textaugment
pip install opencv-python
pip install wandb
pip install timm

hf auth login
```


## Fix Accelerate Error:

See issue here: [url](https://github.com/huggingface/accelerate/issues/3911)

Fix:
```bash
vim /home/yd344/.conda/envs/diffuser/lib/python3.10/site-packages/accelerate/utils/launch.py
```

Change line 26:
```python
from . import parse_flag_from_env
from ..commands.config.config_args import SageMakerConfig
```

Change line 165:
```python
    if parse_flag_from_env(current_env["ACCELERATE_USE_CPU"], False):
        current_env["KMP_AFFINITY"] = "granularity=fine,compact,1,0"
        current_env["KMP_BLOCKTIME"] = str(1)
```



## Evaluation

```bash
python cut_mammo.py path/to/dataset1

python -m pytorch_fid path/to/dataset1 path/to/dataset2

python compute_frd.py --image_folder1 path/to/dataset1 --image_folder2 path/to/dataset2
```


## TODO

- [x] Implement the inference script for sd3.5
- [x] Implement the stepwise logging for sd3.5
- [ ] Implement RSNA-mammo dataset 
- [ ] Think about the evaluation for mammography quality
- [ ] Implement multiview constraint for mammography generation