# Scaling Laws for CT Vision–Language Pretraining

Code for pretraining a 3D ViT on CT volumes with a CLIP objective against frozen Qwen3-Embedding-8B report embeddings, and for evaluating the pretrained encoders with linear probes.

![Compute-optimal frontier](assets/frontier.png)

*Compute-optimal frontier: linear-probe AUC, averaged over the CT-RATE and Merlin validation sets, against training compute for all 51 pretraining experiments.*

## 📦 Model weights

Please contact the authors regarding distribution of model weights.

## 🗂️ Repository

```
configs/                  one yaml per model size and patch size (base.yaml is the template)
data_operations/
    nifti_to_pt.py        NIfTI volume -> .pt (LPS, 3 x 1 x 1 mm, float16 HU)
    text_embedding.py     report -> frozen Qwen3-Embedding-8B embedding
model/                    3D ViT vision tower, report projection, CLIP loss
dataset.py                training dataset (HU clip, crop/pad, augmentation)
sampler.py                patient-disjoint batch sampler
trainer.py                training loop (fixed samples-seen schedule, validation loss, resume)
train.py                  training entry point
linear_probe.py           linear-probe evaluation of a pretrained encoder
```

## 🩻 Data preparation

Convert each CT volume and embed each report. The `.pt` file is written next to the NIfTI, and the report embedding next to the `.pt`.

```python
from data_operations.nifti_to_pt import nifti_to_pt
from data_operations.text_embedding import text_embedding

pt_path = nifti_to_pt("volume.nii.gz")
emb_paths = text_embedding(reports, pt_paths)
```

Training and validation manifests are `.xlsx` files with one row per volume:

| column | content |
|---|---|
| `pt_path` | path to the volume `.pt` |
| `subject_key` | patient identifier; no batch contains two volumes from one patient |
| `corpus` | source dataset name |
| `text_emb_path` | path to the report embedding `.pt` |

The validation manifest holds one volume per subject (up to 1,000 subjects per cohort in the paper), disjoint from every training subset.

## 🏋️ Training

Set `output_path`, `train_manifest` and `val_loss_manifest` in a config, then:

```bash
accelerate launch --num_processes 4 train.py --config configs/base_p16x16x16.yaml
```

`training.batch_size` is per GPU: 64 on 4 GPUs gives the global batch of 256 used for every model in the paper. The contrastive loss depends on the batch size, so validation losses are comparable only at the same global batch.

Model size and patch size are set by the config file (`micro`, `tiny`, `small`, `base`, `large`, `huge`; patch sizes 32³, 16³, 8×16×16, 4×16×16). Dataset size is set by the manifest passed as `train_manifest`, and training length by `training.samples_seen`. Validation loss is computed at five evenly spaced points of the schedule, and the final checkpoint is written to `<output_path>/<name>/weights/model_final.pth`.

## 📈 Linear-probe evaluation

Set the paths at the top of `linear_probe.py` (run config, checkpoint, train, val and optional test tables), then:

```bash
python linear_probe.py
```

The tables (`.csv` or `.xlsx`) hold a `pt_path` column and one 0/1 column per task, with -1 for a missing label. For CT-RATE, which has several reconstructions per study, set `STUDY_COL = "study"` to keep one volume per study, as in the paper. The regularization strength is selected on validation AUC and the selected probe is also scored on the test table when `TEST_PATH` is set. The script prints the AUC per task and the mean AUC.

## 🙏 Acknowledgements

We thank the patient-participants of the Penn Medicine BioBank who consented to research use of their data, and the creators of the following datasets and open-source projects for making this work possible.

Pretraining data:
- [Penn Medicine BioBank](https://pmbb.med.upenn.edu/)
- [CT-RATE](https://huggingface.co/datasets/ibrahimhamamci/CT-RATE)
- [Merlin](https://github.com/StanfordMIMI/Merlin)
- [INSPECT](https://github.com/som-shahlab/INSPECT_public)
- [CancerVerse](https://huggingface.co/datasets/BodyMaps/CancerVerse)

Linear-probe evaluation only:
- [RAD-ChestCT](https://zenodo.org/records/6406114)

We also thank the developers of the following code and models, which inspired and supported this work:
- [timm](https://github.com/huggingface/pytorch-image-models): EVA vision transformer layers the 3D encoder is built on
- [EVA](https://github.com/baaivision/EVA): vision transformer architecture
- [OpenCLIP](https://github.com/mlfoundations/open_clip): CLIP loss and distributed feature gathering
- [Qwen3-Embedding-8B](https://huggingface.co/Qwen/Qwen3-Embedding-8B): frozen report encoder
- [Pillar-0](https://github.com/YalaLab/pillar-0): cached frozen-text-encoder recipe
