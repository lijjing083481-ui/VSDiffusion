# VSDiffusion

VSDiffusion: Taming Ill-Posed Shadow Generation via Visibility-Constrained Diffusion

## Dataset

DESOBAv2 can be downloaded from [[Baidu_Cloud]](https://pan.baidu.com/s/1Ghy9FzAJslZtdaynYbbLrQ?pwd=m8qb) or [[Dropbox]](https://www.dropbox.com/scl/fo/f71dg98aszqxtn2qs3l1c/ALS7dpAe3dBPbYbRaq10mnY?rlkey=6cm1vcma91yn06ziy3v4cxzxg&st=73ui9b1n&dl=0). Place the downloaded dataset in the `desobav2` folder.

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

