# VSDiffusion

VSDiffusion: Taming Ill-Posed Shadow Generation via Visibility-Constrained Diffusion

## Dataset

DESOBAv2 can be downloaded from [Baidu_Cloud] or [Dropbox]. Place the downloaded dataset in the `desobav2` folder.

## Our VSDiffusion

![Our VSDiffusion](image.png)

## Environment

```bash
conda create -n VSDiffusion python=3.10
pip install -r requirements.txt
conda activate VSDiffusion
```

## Training

`mask_generation.py` is used for Coarse Mfs Prediction.

```bash
python train.py -p train -c config/shadow_train.json
```

The training process can be monitored with TensorBoard.

## Inference

```bash
python infer_5.py -p val -c config/shadow_val.json
```

## More

Post-processing files are located in the `postprocess` folder, and evaluation uses the `ea.py` file.

