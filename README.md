# PRAC-CD

Official PyTorch implementation of

> **PRAC-CD: Parameter-Efficient Adaptation of a Pretrained RWKV Encoder With
> Cross-Scale Consensus Filtering for Remote Sensing Change Detection**
> Dongen Guo, Peibo Shang, Jiahao Wang, Jingyun Zhang, Minghao Li, and Ziqi Jia
> *IEEE Transactions on Geoscience and Remote Sensing* (submitted)

![architecture](figures/architecture.png)

---

## 1. What is PRAC-CD

PRAC-CD keeps a pretrained **RWKV-UNet-S** as a shared Siamese encoder and adds
only a small task-specific head:

| Component | Design | Learnable params |
|---|---|---|
| Shared encoder | pretrained RWKV-UNet-S, fine-tuned end to end | 9.62 M (94.11%) |
| SE / CE exchange | **parameter-free**, swap at a fixed ratio `p = 1/2` | 0 |
| CSCF | cross-scale consensus weighting by pairwise cosine similarity | 0.2586 M (2.53%) |
| Fusion block | 1x1 fusion after each stage pair | 1.15% |
| Decoder + output | iRWKV up-blocks + 1x1 conv | 2.21% |

* SE (spatial exchange) is applied **after stage 2**.
* CE (channel exchange) is applied **after stage 3 and after stage 4**.
* CSCF fuses three scales (`H/8, H/4, H/2`), projects them to 32 channels,
  computes pairwise cosine consensus weights, and re-projects back.

Total: **10.22 M parameters, 17.27 GFLOPs** at `256 x 256` bitemporal input.

---

## 2. Results

Single-seed training (seed 3407), unified protocol, `256 x 256` inputs.

| Dataset | F1 (%) | IoU (%) |
|---|---:|---:|
| LEVIR-CD | 92.06 | 85.29 |
| WHU-CD   | 94.72 | 89.96 |
| SYSU-CD  | 84.37 | 72.97 |

Comparison numbers in the paper are quoted from the original publications or
their public implementations; see the paper for the full table.

---

## 3. Repository structure

```
PRAC-CD/
├── train.py                     # training entry
├── test.py                      # evaluation entry
├── requirements.txt
├── configs/
│   ├── prac_cd_levircd.py
│   ├── prac_cd_whucd.py
│   ├── prac_cd_sysucd.py
│   └── _base_/default_runtime.py
├── models/
│   ├── prac_cd.py               # RWKV_UNet + SE/CE + CSCF
│   └── cuda/                    # custom WKV CUDA kernel
│       ├── wkv_op.cpp
│       └── wkv_cuda.cu
├── datasets/lists/              # train/val/test file lists (LEVIR, WHU, SYSU)
├── figures/                     # architecture figures (paper Fig. 1-3)
│   └── source/                  # editable PPTX / vector PDF of the figures
└── work_dirs/                   # created at run time (not tracked)
```

---

## 4. Installation

```bash
conda create -n pracd python=3.9 -y
conda activate pracd

# PyTorch matching your CUDA toolkit, e.g.
pip install torch==1.13.1 torchvision==0.14.1 --extra-index-url https://download.pytorch.org/whl/cu117

# Open-CD framework (provides datasets, heads, metrics, runners)
git clone https://github.com/likyoo/open-cd.git
cd open-cd
pip install -v -e .
cd ..

pip install -r requirements.txt
```

**Note** the custom WKV operator in `models/cuda/` is compiled by
`torch.utils.cpp_extension.load` on first import, so a CUDA toolkit (`nvcc`)
must be available. Compilation happens once and is cached by PyTorch.

---

## 5. Data preparation

Download the three public benchmarks and arrange them as follows.

### LEVIR-CD

* Project page: <https://justchenhao.github.io/LEVIR/>
* 637 pairs of 1024x1024 images, split into 7120 / 1024 / 2048 patches
  (`datasets/lists/levir/`).

```
data/LEVIRCD/
├── train/{A,B,label}/
├── val/{A,B,label}/
├── test/{A,B,label}/
└── list/{train,val,test}.txt
```

### WHU-CD

* Ji et al., "Fully Convolutional Networks for Multisource Building Extraction
  From an Open Aerial and Satellite Imagery Data Set", *IEEE TGRS*, 2019.
* 6096 / 760 / 760 patches (`datasets/lists/whu/`).

```
data/WHU/
├── A/
├── B/
├── label/
└── list/{train,val,test}.txt
```

### SYSU-CD

* Repository: <https://github.com/liumency/SYSU-CD>
* 20000 pairs, official 6:2:2 split (12000 / 4000 / 4000).

```
data/SYSU/
├── train/{A,B,label}/
├── val/{A,B,label}/
├── test/{A,B,label}/
└── list/{train,val,test}.txt
```

Copy the bundled lists into the dataset folders:

```bash
mkdir -p data/LEVIRCD/list data/WHU/list data/SYSU/list
cp datasets/lists/levir/*.txt data/LEVIRCD/list/
cp datasets/lists/whu/*.txt   data/WHU/list/
cp datasets/lists/sysu/*.txt  data/SYSU/list/
```

SYSU-CD lists (12000 / 4000 / 4000) are included in `datasets/lists/sysu/`.
They contain the bare file names, e.g. `00000.png`.

If a dataset lives outside the repository, edit the single `data_root` line at
the top of the corresponding config (it is shared by the train/val/test
dataloaders); no other path needs to change.

---

## 6. Pretrained weights

**Weights are not distributed with this repository.**

PRAC-CD starts from the official **RWKV-UNet-S** encoder weights:

* Code: <https://github.com/juntaoJianggavin/RWKV-UNet>
* Pretrained encoder weights: Google Drive folder linked in that repository's
  README ("Download weights").

Place the S-size encoder weights at:

```
pretrained/net_S.pth
```

Use the **S** variant. The three sizes are distributed as separate files and
are not interchangeable:

| File | Size | Use |
|---|---|---|
| `net_S.pth` | ~56.6 MB | **required by this repository** (`stem_dim=24`, `embed_dims=[32,64,128,192]`) |
| `net_B.pth` | ~92.5 MB | Base variant, incompatible with the S encoder |
| `net_T.pth` | ~21.0 MB | Tiny variant |

Loading a file whose parameter shapes do not match raises an error, so a wrong
file cannot silently pass through.

To train without pretrained weights (for ablation only):

```bash
python train.py configs/prac_cd_levircd.py \
    --cfg-options model.backbone.pretrained_path=None
```

---

## 7. Training

Every config is self-contained and uses paths relative to the repository root.

```bash
python train.py configs/prac_cd_levircd.py
python train.py configs/prac_cd_whucd.py
python train.py configs/prac_cd_sysucd.py
```

Default protocol: AdamW, lr `1e-3`, weight decay `0.01`, batch size 8,
60000 iterations, linear warm-up (1000 iters) + cosine decay to `1e-6`,
seed 3407. Logs and checkpoints are written to `work_dirs/<dataset>/`.

Multi-GPU (PyTorch >= 1.10):

```bash
torchrun --nproc_per_node=4 train.py configs/prac_cd_levircd.py
```

---

## 8. Evaluation

```bash
python test.py configs/prac_cd_levircd.py work_dirs/levircd/best_mIoU_iter_XXXXX.pth
python test.py configs/prac_cd_whucd.py  work_dirs/whucd/best_mIoU_iter_XXXXX.pth
python test.py configs/prac_cd_sysucd.py work_dirs/sysucd/best_mIoU_iter_XXXXX.pth
```

Metrics (`mFscore`, `mIoU`) follow the Open-CD evaluator, i.e. the changed
class is evaluated against the binary label map.

---


## 9. Figures

`figures/architecture.png` is the complete three-panel figure
(a) overall architecture, (b) SE/CE exchange, (c) CSCF.
`figures/fig1_architecture.png`, `fig2_sece.png` and `fig3_cscf.png` are the
individual panels used in the manuscript.
Editable sources (`figures/source/*.pptx`, `*.pdf`) are provided so that the
figures can be re-exported at higher resolution for production.

---

## 10. Citation

```bibtex
@article{guo2026pracd,
  title   = {PRAC-CD: Parameter-Efficient Adaptation of a Pretrained RWKV
             Encoder With Cross-Scale Consensus Filtering for Remote Sensing
             Change Detection},
  author  = {Guo, Dongen and Shang, Peibo and Wang, Jiahao and Zhang, Jingyun
             and Li, Minghao and Jia, Ziqi},
  journal = {IEEE Transactions on Geoscience and Remote Sensing},
  year    = {2026},
  note    = {Under review}
}
```

---

## 11. Acknowledgements

This work was supported in part by the National Natural Science Foundation of
China under Grant 62502242, in part by the Science and Technology Research
Project of Henan Province under Grants 252102210019, 262102211069 and
262102311248, in part by the Doctoral Research Start-up Fund Project at Nanyang
Institute of Technology under Grant NGBJ-2023-32, and in part by the
Interdisciplinary Sciences Project of Nanyang Institute of Technology under
Grant NGJC-2022-01.

The RWKV-UNet encoder and the Open-CD framework are used under their
respective licenses.

---

## 12. License

MIT License. See [LICENSE](LICENSE).
