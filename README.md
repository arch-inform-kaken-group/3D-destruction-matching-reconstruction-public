# Jomon Pottery Reassembly with GARF (LoRA Fine-Tuning)

Fragment are generated from 85 Jomon pots, LoRA fine-tune of [**GARF**](https://arxiv.org/abs/2504.05400) on an RTX4070Ti (16GB VRAM),
test inference is run on 10 held-out pots, and render reconstruction videos.

## Visuals & Metrics

| Sampling Method </br> $\text{ }$ | RMSE(Rotation) $\downarrow$ </br> degree | RMSE(Translation) $\downarrow$ </br> $×10^{−2}$ | PA $\uparrow$ </br> % | Chamfer Distance $\downarrow$ </br> $×10^{−3}$ |
| :-- | :-- | :-- | :-- | :-- |
| Furthest Point | 5.44 | 2.33 | 0.97 | 0.66 |
| Weighted Poisson Disk | 5.25 | 2.11 | 0.99 | 0.78 |
| Poisson Disk | **3.33** | **1.46** | **1.00** | **0.58** |

*PA is the percentage of correctly assembled fragments, where the per-fragment chamfer distance is below 0.01*

### Poisson Disk Sampling

**9 of the held out potteries.**

<p align="center">
  <img src="media/poisson/collage_3x3.gif" alt="3x3 collage of Jomon pottery reassembly animations" width="72%" />
</p>

**Individual reassembly videos for poisson disk sampling**

<table align="center">
  <tr>
    <td width="33%">
      <video src="https://github.com/user-attachments/assets/c00da6dd-b0cf-4cd5-84c8-966efd6ca2ea" controls></video>
    </td>
    <td width="33%">
      <video src="https://github.com/user-attachments/assets/c9216f4f-7705-4d53-b45a-430b207d035f" controls></video>
    </td>
    <td width="33%">
      <video src="https://github.com/user-attachments/assets/fdb8c404-9ab9-4f0a-89bc-8a3343c2b941" controls></video>
    </td>
  </tr>
</table>

### Weighted Poisson Disk Sampling
<details>
<summary>Expand to see Gif</summary>
<p align="center">
  <img src="media/wpd/collage_3x3.gif" alt="3x3 collage of Jomon pottery reassembly animations" width="72%" />
</p>
</details>

### Furthest Point Sampling
<details>
<summary>Expand to see Gif</summary>
<p align="center">
  <img src="media/fps/collage_3x3.gif" alt="3x3 collage of Jomon pottery reassembly animations" width="72%" />
</p>
</details>

</br>

# Usage

## 1. Environment Setup

Install dependencies using `uv` and activate the environment:
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
cd GARF
uv sync                 # base deps
uv sync --extra post    # flash-attn, pytorch3d, torch-scatter, torch-cluster
source .venv/bin/activate
```
*Place the base `GARF.ckpt` in `GARF/output/`.*

## 2. Base Pipeline (LoRA Fine-Tuning & Inference)

Train the LoRA adapters on the 75 training pots and run inference on the 10 held-out pots.
```bash
cd GARF
chmod +x scripts/train_jomon.sh scripts/infer_jomon.sh

# Train LoRA (Outputs to logs/GARF-Jomon/<run>/checkpoints/last.ckpt)
bash scripts/train_jomon.sh      

# Run Flow-Matching Inference (Outputs to logs/GARF-Jomon/<run>/json_results/)
bash scripts/infer_jomon.sh      
```

## 3. Fragment Search Experiments (ANNCUR & MCTS)

Train and evaluate the fragment search models. This pipeline freezes the GARF PointTransformerV3 backbone and trains the search heads to guide assembly.

```bash
# Make search scripts executable
chmod +x scripts/train_search.sh scripts/eval_anncur.sh scripts/eval_mcts.sh scripts/viz_traces.sh

# 1. Train ANNCUR (Cross-Encoder) and MCTS (Tree Search) heads
bash scripts/train_search.sh

# 2. Evaluate Exp 1: ANNCUR (Search-then-Assemble)
# Ranks fragments against the reference, selects Top-K, and runs Flow Matching.
bash scripts/eval_anncur.sh

# 3. Evaluate Exp 2: MCTS (Tree Search + Consensus)
# Runs stochastic beam search, uses ANNCUR to prune, predicts first poses, 
# and isolates fragments via consensus voting before Flow Matching.
bash scripts/eval_mcts.sh
```
*Both evaluation scripts save full execution traces (scores, beam paths, poses) to the `traces/` directory.*

## 4. Search Trace Visualization

Visualize the MCTS beam search trees, progressive assembly animations, and final consensus results.
```bash
# Generates tree topology diagrams (PNG), assembly progress (GIF), and 3D rotations (MP4)
bash scripts/viz_traces.sh
```
*Outputs are saved to `viz_output/mcts/` and `viz_output/anncur/`.*

## 5. Animation & Collage Rendering (Optional)

Generate the final destructed meshes and render the 3x3 collage videos.
```bash
# 1. Destruct intact meshes into fragments
python src/destruct.py -i pottery -o fragmented_v1 -n 8 --num-samples 50000 --seed 42

# 2. Render MP4s and build the collage GIF
python src/render_local.py --jomon_data ./GARF/fragmented_v1 --results ./GARF/logs/GARF-Jomon/jomon_infer/version_0/json_results --out ./animations --device cuda
```
