# ESM3ΔG & SaProtΔG — Protein Stability Prediction

<p align="center">
  <img src="logo.png" alt="ESM3dG logo" width="480"/>
</p>

Fine-tuned ESM3 and SaProt models for predicting per-residue protein stability (ΔG) and mutational effects (ΔΔG) directly from structure files (PDB/CIF).

## Models

| Model | Base | Parameters | Weights |
|---|---|---|---|
| **ESM3ΔG** | ESM3 (EvolutionaryScale) | LoRA r=4 + stability head | [Yehlin/absolute-stability](https://huggingface.co/Yehlin/absolute-stability) |
| **SaProtΔG** | SaProt 650M (Westlake) | LoRA r=4 + stability head | [Yehlin/absolute-stability](https://huggingface.co/Yehlin/absolute-stability) |

Both models are fine-tuned on a combined dataset of experimental ΔG and ΔΔG measurements (K50dG, DMSv4/v5/v7). Ensemble prediction over 3 checkpoints is recommended.

Augmented variants (`*_augmented_*.ckpt`) are trained with additional data augmentation.

## Choosing a model

| Task | Starting point |
|---|---|
| Small-domain ΔG and mutation ΔΔG | Base ESM3ΔG or SaProtΔG |
| Insertions and deletions | Base ESM3ΔG or SaProtΔG |
| Designed proteins and binder ranking | Base ESM3ΔG |
| Absolute ΔG for larger proteins | Consider augmented ESM3ΔG. |

Sigmoid is off by default. With it on, the model transforms each residue score before averaging.

## Installation

The commands below were tested on Linux with Python 3.10 and CPU PyTorch. For GPU use, choose PyTorch 2.3.1 wheels compatible with your CUDA driver.

```bash
conda create -n stability python=3.10 -y
conda activate stability
git clone https://github.com/yehlincho/absolute-stability-predictor.git
cd absolute-stability-predictor
python -m pip install . --extra-index-url https://download.pytorch.org/whl/cpu
python -m pip check
```

The package pins ESM 3.0.1 and Biotite 0.41.2.

> **ESM3 is a gated model.** Before loading it you must:
> 1. Accept the license at [huggingface.co/EvolutionaryScale/esm3-sm-open-v1](https://huggingface.co/EvolutionaryScale/esm3-sm-open-v1)
> 2. Log in with your HuggingFace token:
> ```bash
> huggingface-cli login
> ```

## Download Weights

```bash
bash download_weights.sh                    # public repo or already logged in
bash download_weights.sh --token hf_xxx     # supply token explicitly
```

Weights are also available directly on Hugging Face: [Yehlin/absolute-stability](https://huggingface.co/Yehlin/absolute-stability)

## CPU self-checks

After downloading the weights, run:

```bash
python examples/self_check.py --checkpoint /path/to/ESM3dG_weights_1_lora.ckpt
python examples/self_check_saprot.py --checkpoint /path/to/SaProtdG_weights_1_lora.ckpt --foldseek /path/to/foldseek
```

Each script checks three supplied structures against expected CPU predictions with the sigmoid off and on.

## Quick Start

### ESM3ΔG

```python
from ESM3dG import ESM3dG, ESM3dG_predict

# Base ensemble
WEIGHTS = [
    "esm3dg_weights/ESM3dG_weights_1_lora.ckpt",
    "esm3dg_weights/ESM3dG_weights_2_lora.ckpt",
    "esm3dg_weights/ESM3dG_weights_3_lora.ckpt",
]

models = [ESM3dG(w) for w in WEIGHTS]
preds = [ESM3dG_predict(m, "examples/nanobody_1zvh.cif", "A")[1][0] for m in models]
ensemble_avg = sum(preds) / len(preds)
print(f"Ensemble ΔG: {ensemble_avg:.2f} kcal/mol")
```

### SaProtΔG

```python
from SaProtdG import SaProtdG, SaProtdG_predict

# Base ensemble
WEIGHTS = [
    "saprotdg_weights/SaProtdG_weights_1_lora.ckpt",
    "saprotdg_weights/SaProtdG_weights_2_lora.ckpt",
    "saprotdg_weights/SaProtdG_weights_3_lora.ckpt",
]

models = [SaProtdG(w) for w in WEIGHTS]
preds = [SaProtdG_predict(m, "examples/nanobody_1zvh.cif", "A")[1][0] for m in models]
ensemble_avg = sum(preds) / len(preds)
print(f"Ensemble ΔG: {ensemble_avg:.2f} kcal/mol")
```

## Mutational Scanning (ΔΔG)

```python
ddg_scan, scaled_ddg_scan, sequence = ESM3dG_predict(
    model,
    pdb_path="examples/nanobody_1zvh.cif",
    chain_id="A",
    ddg_scanning=True,
)
# ddg_scan shape: (L, 20, 1, L) — all single-point mutations
```

## Complex Stability (Binder + Target) *(new)*

For a PDB/CIF containing both a binder and a target chain, `ESM3dG_predict_complex` returns the predicted ΔG of the full complex (ΔG_AB) as well as the individual chain values.

**In the paper, we rank binders by ΔG_AB — the predicted stability of the complex structure.**

`ESM3dG_predict_complex` returns `(dg_binder, dg_target, dg_AB)`. The paper metric is `dg_AB`.

Two example TrkA RFdiffusion binder structures (AF2-predicted complexes, chain A = binder, chain B = TrkA target) are provided in `examples/`:

| File | Experimentally tested |
|---|---|
| `examples/Trka_binder_AF2_10.pdb` | **Binder** |
| `examples/Trka_binder_AF2_11.pdb` | Non-binder |

```python
from ESM3dG import ESM3dG, ESM3dG_predict_complex

models = [ESM3dG(w) for w in WEIGHTS]

for pdb_path in ["examples/Trka_binder_AF2_10.pdb", "examples/Trka_binder_AF2_11.pdb"]:
    dg_AB_preds = []
    for model in models:
        _, _, dg_AB = ESM3dG_predict_complex(
            model, pdb_path, binder_chain='A', target_chain='B'
        )
        dg_AB_preds.append(dg_AB)
    ensemble_dg_AB = sum(dg_AB_preds) / len(dg_AB_preds)
    print(f"{pdb_path}  ΔG_AB: {ensemble_dg_AB:.2f} kcal/mol")
```

## Example Scripts

| Script | Description |
|---|---|
| `notebooks/SaProtdG.ipynb` | Interactive SaProt notebook |
| `notebooks/ESM3dG.ipynb` | Interactive ESM3 notebook |

## Structure Folding

Input structures can be predicted with:

- **ESMFold** via the ESM Atlas API:
  ```bash
  curl -X POST --data "SEQUENCE" https://api.esmatlas.com/foldSequence/v1/pdb/ -o data/output.pdb
  ```
  The `-o output.pdb` flag saves the structure to `output.pdb`. Without it, the PDB content is printed to the terminal only.
- **ColabFold / LocalColabFold**: follow the installation instructions at [YoshitakaMo/localcolabfold](https://github.com/YoshitakaMo/localcolabfold).

  Run:
  ```bash
  colabfold_batch myprotein.fasta data/
  ```

  Create a FASTA file:
  ```bash
  echo ">my_protein
  MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQTLGQHDFSAGEGLYTHMKALRPDEDRLSPLHSVYVDQWDWERVMGDGERQFSTLKSTVEAIWAGIKATEAAVSEEFGLAPFLPDQIHFVHSQELLSRYPDLDAKGRERAIAKDLGAVFLVGIGGKLSDGHRHDVRAPDYDDWSTPSELGHAGLNGDILVWNPVLEDAFELSSMGIRVDADTLKHQLALTGDEDRLELEWHQALLRGEMPQTIGGGIGQSRLTMLLLQLPHIGQVQAGVWPAAVRESVPSLL" > myprotein.fasta
  ```

## Citation

If you use this code or models, please cite:

```bibtex
@article{cho2026accurate,
  title={Accurate protein stability prediction for small domains using mega-scale experiments},
  author={Cho, Yehlin and Tsuboyama, Kotaro and Litberg, Theodore J and Jung, Michelle D and Obisesan, Adunoluwa and Wang, Qian and Phoumyvong, Claire M and Thibeault, Jane and Ovchinnikov, Sergey and Rocklin, Gabriel Jacob},
  journal={bioRxiv},
  pages={2026--05},
  year={2026},
  publisher={Cold Spring Harbor Laboratory}
}
```

## License

This project is licensed under the [MIT License](LICENSE).
