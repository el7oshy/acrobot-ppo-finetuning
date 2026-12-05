# Acrobot-v1: Fine-Tuning a Pretrained PPO Agent

Fine-tuning the pretrained Stable-Baselines3 PPO agent on Gymnasium's Acrobot-v1, with an early-stopping callback that protects the best checkpoint, plus a small FastAPI page that compares the before and after agents and renders the result as a GIF.

**The problem.** Acrobot-v1 pays -1 for every step and nothing extra for finishing, so the only way to score well is to reach the goal in as few steps as possible, and a randomly initialised PPO agent learns that slowly and noisily. The question here was narrower: starting from a pretrained agent, can a short, conservative fine-tune make it more consistent without destroying what it already learned — and can that be measured instead of assumed?

**Inputs.** Gymnasium Acrobot-v1 (no dataset). Two model files: `ppo-Acrobot-v1.zip`, the pretrained agent from the Stable-Baselines3 Hugging Face Hub, and `best_acrobot_model.zip`, the best fine-tuned checkpoint.

**Approach.**
- Loaded the pretrained PPO agent, inspected its 64x64 MLP policy and value networks, and measured a baseline before changing anything.
- Fine-tuned it — this is fine-tuning a pretrained model, not training from scratch — with deliberately conservative settings: learning rate 1e-5, clip range 0.05, n_steps 1024, batch size 256, entropy coefficient 0.0005, 4 parallel environments.
- Wrote an `EarlyStoppingBestWeights` callback that evaluates on a schedule, saves the best checkpoint, and stops on a reward floor or a sharp regression, so a single bad update cannot overwrite a good model.
- Reloaded the best checkpoint, not the last one, for the final evaluation.
- Built a FastAPI page (`main.py`) that runs both agents, shows mean reward for each and the difference, and streams the fine-tuned agent playing as a GIF.

**Results** (20 evaluation episodes, deterministic policy):

| Model | Mean reward |
|---|---|
| Pretrained (`ppo-Acrobot-v1.zip`) | -89.35 ± 35.99 |
| Fine-tuned (best checkpoint) | -80.75 ± 23.52 |
| Difference | +8.60 |

Read honestly: about 8.6 reward better on average, and clearly lower variance (std 36.0 -> 23.5). The mean gain over 20 episodes is modest; the more reliable finding is the drop in variance, i.e. the agent fails less erratically.

**Run it**
```
pip install -r requirements.txt
python main.py     # then open http://localhost:8000
```
The training, early stopping and evaluation runs are in `Acrobot-v1-PPO_Fixed.ipynb`.

**Stack.** Python, Stable-Baselines3, Gymnasium, FastAPI, imageio, huggingface_sb3.
