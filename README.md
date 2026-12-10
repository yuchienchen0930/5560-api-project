# 5560 Applied Generative AI – Image and Text Generation API

A FastAPI app that serves:

- **Assignment 2:** a CNN trained on CIFAR-10 that returns the class of an uploaded image.
- **Assignment 3:** a GAN trained on MNIST that generates handwritten digits.
- **Assignment 4:** an Energy-Based Model and a Diffusion Model trained on CIFAR-10 that generate images.
- **Module 9 / Assignment 5:** GPT-2 fine-tuned on SQuAD for question answering, then post-trained with reinforcement learning to answer in a fixed format.

## Project structure

```
api/main.py                  FastAPI app
helper_lib/                  Helper library from the class activities
  model.py                   FCNN, CNN, EnhancedCNN, GAN, EBM (EnergyModel, Buffer, langevin_sampling),
                             Diffusion (UNet, SinusoidalEmbedding, DiffusionModel), get_model()
  trainer.py                 train_model(), train_gan(), train_ebm(), train_diffusion()
  generator.py               generate_samples(), generate_images(), generate_ebm_images(), generate_diffusion_images()
  data_loader.py             MNIST and CIFAR-10 data loaders (normalized to [-1, 1])
  evaluator.py               evaluate_model()
model/cnn_model.py           AssignmentCNN (CIFAR-10) and SimpleCNN (MNIST)
model/cifar_data.py          CIFAR-10 dataset loader
model/predict.py             Classifier preprocessing and inference
model/cifar10_cnn.pth        Trained CIFAR-10 CNN weights
model/mnist_cnn.pth          Trained MNIST CNN weights
model/gan_generator.pth      Trained GAN generator weights
model/ebm_cifar10.pth        Trained energy network weights
model/diffusion_cifar10.pth  Trained diffusion model (UNet, EMA UNet, normalizer)
5560 Assignment 2.ipynb      CNN: architecture, training, evaluation, theory answers
5560 Assignment 3.ipynb      GAN: architecture, training, generated samples, theory answers
5560 Assignment 4.ipynb      EBM + Diffusion: training curves, samples, theory answers
train_assignment4.py         Resumable training script for the EBM and the diffusion model
helper_lib/llm.py            GPT-2 QA template, SFT, rule-based format reward, GRPO-style policy gradient
5560 Assignment 5.ipynb      RL post-training of GPT-2: reward, training curves, evaluation, theory answers
train_assignment5.py         GPT-2 pipeline: SFT on SQuAD -> cold start -> RL -> evaluation
```

## Setup

```
pip install -r requirements.txt
```

All trained weights are included in `model/`, so the notebooks only need to be re-run to retrain.
Datasets are downloaded automatically to `data/`.

The Assignment 4 models take about 8–16 minutes per epoch on a CPU, so they are trained with a script that saves a
checkpoint after every epoch and resumes after an interruption:

```
python train_assignment4.py                     # EBM (3 epochs), then Diffusion (3 epochs)
python train_assignment4.py --model diffusion   # only one model
```

The fine-tuned GPT-2 models (about 500 MB each) are too large for GitHub, so they are not in the repository.
Create them (about 1.5 hours on a CPU) before using the text endpoints:

```
python train_assignment5.py
```

## Run the API

From the project root:

```
python -m uvicorn api.main:app --reload
```

Then open http://127.0.0.1:8000/docs to try it in the browser.

| Method | Endpoint | Input | Output |
|--------|----------|-------|--------|
| GET | `/` | – | health check |
| GET | `/classes` | – | the 10 CIFAR-10 classes |
| POST | `/predict` | image file (form field `file`) | predicted CIFAR-10 class, confidence, top 3 |
| POST | `/predict-digit` | image file (form field `file`) | predicted MNIST digit and confidence |
| GET | `/generate` | `num_samples` (1–100, default 16), optional `seed` | PNG grid of GAN-generated digits |
| GET | `/generate-diffusion` | `num_samples` (1–64, default 16), `steps` (default 20), optional `seed` | PNG grid of CIFAR-10-like images from the diffusion model |
| GET | `/generate-ebm` | `num_samples` (1–64, default 16), `steps` (Langevin steps, default 256), optional `seed` | PNG grid of CIFAR-10-like images from the energy model |
| POST | `/generate_with_llm` | JSON `context`, `question`, optional `max_new_tokens` | answer from GPT-2 fine-tuned on SQuAD (Module 9) |
| POST | `/generate_with_rl_llm` | same | answer from the RL post-trained model, plus `follows_format` |

### Classify an image

```
curl -X POST -F "file=@cat.png" http://127.0.0.1:8000/predict
```

```json
{
  "filename": "cat.png",
  "prediction": "cat",
  "class_index": 3,
  "confidence": 0.9689,
  "top_3": [
    {"class": "cat", "confidence": 0.9689},
    {"class": "dog", "confidence": 0.0299},
    {"class": "ship", "confidence": 0.0004}
  ]
}
```

### Generate digits

Open http://127.0.0.1:8000/generate?num_samples=16 in a browser, or:

```
curl -o digits.png "http://127.0.0.1:8000/generate?num_samples=16&seed=7"
```

## Assignment 2: CNN (`AssignmentCNN`)

| Layer | Output shape |
|-------|--------------|
| Input: RGB image | 64 × 64 × 3 |
| Conv2D 16 filters, 3×3, stride 1, padding 1 + ReLU | 64 × 64 × 16 |
| MaxPool2D 2×2, stride 2 | 32 × 32 × 16 |
| Conv2D 32 filters, 3×3, stride 1, padding 1 + ReLU | 32 × 32 × 32 |
| MaxPool2D 2×2, stride 2 | 16 × 16 × 32 |
| Flatten | 8192 |
| Fully connected 100 + ReLU | 100 |
| Fully connected 10 | 10 |

825,398 trainable parameters. Trained for 10 epochs with Adam (lr 0.001) on CIFAR-10 resized to 64×64:
**68.95% test accuracy**.

## Assignment 3: GAN (`helper_lib/model.py`)

**Generator** – noise (N, 100) → Linear to 7×7×128 → reshape → ConvTranspose2d 128→64 (k4, s2, p1) + BatchNorm + ReLU (14×14)
→ ConvTranspose2d 64→1 (k4, s2, p1) + Tanh (28×28).

**Discriminator** – image (1, 28, 28) → Conv2d 1→64 (k4, s2, p1) + LeakyReLU(0.2) (14×14)
→ Conv2d 64→128 (k4, s2, p1) + BatchNorm + LeakyReLU(0.2) (7×7) → Flatten → Linear → 1 logit.

Trained on MNIST for 15 epochs with BCE loss and Adam (lr 0.0002, β₁ 0.5).

## Assignment 4: Energy-Based Model and Diffusion Model (`helper_lib/model.py`)

Both follow the Module 8 practicals and are trained on CIFAR-10 (32×32, pixels in [-1, 1]).

**Energy-Based Model** – a CNN (4 stride-2 convolutions with swish, then 2 linear layers) maps an image to a scalar energy.
Training uses contrastive divergence (lower the energy of real images, raise it for model samples) plus an energy regularizer (α = 0.1).
Samples come from Langevin dynamics: gradient descent on the *input image* (`torch.autograd.grad` with respect to the input, weights fixed)
with step size 10 and noise 0.005, continued from a replay buffer. Trained for 3 epochs with Adam (lr 1e-4).

**Diffusion Model** – a UNet (3 down blocks 32→16→8→4, residual bottleneck, 3 up blocks with skip connections) predicts the noise in
`x_t = signal_rate(t)·x_0 + noise_rate(t)·ε`, conditioned on the noise variance through a sinusoidal embedding. Offset cosine schedule,
L1 loss, EMA of the weights (decay 0.999) tracked during training. Trained for 3 epochs with AdamW (lr 1e-3).
After such a short run the EMA still holds ~10% of the random initial weights (0.999^2343), so `sync_ema()` copies the final
weights into it before saving and generation uses them (validation L1 0.17 instead of 0.27).

Both models were trained on a CPU for only 3 epochs (EBM ≈ 8 min/epoch, diffusion ≈ 12–16 min/epoch). The diffusion model produces
blurry but recognizably CIFAR-10-like scenes; the EBM separates real images from noise by energy, but its Langevin samples are still noisy textures.

## Assignment 5: Post-training GPT-2 with RL (`helper_lib/llm.py`)

**Starting point (Module 9 Class Activity):** `openai-community/gpt2` fine-tuned for 1 epoch on 2,000 SQuAD examples
(`Context: … Question: … Answer: …<eos>`, AdamW lr 5e-5).

**Goal format:** every answer starts with *"That is a great question."*, contains the answer, and ends with
*"Let me know if you have any other questions."*

**Reward (rule-based, verifiable):** prefix match (0–1, partial credit per word) + suffix match (0–1) + gold answer present (0/1)
− 0.5 if the response is cut off.

**Algorithm (GRPO-style policy gradient, Module 11):** for each prompt, sample a group of 4 responses, use the group-relative
advantage `(r - mean) / std`, and minimize `-A · mean log π(token)` plus a KL penalty (β = 0.05) to the reference model.
80 steps × 4 prompts, AdamW lr 1e-5.

**Cold start:** the SFT model never samples the format, so every group has the same reward and the advantage is zero.
As in DeepSeek-R1, a tiny cold start (16 formatted examples, loss on the response only) makes the format appear in ~8% of samples;
RL then raises it from rewards alone.

**Results (100 held-out SQuAD validation questions, greedy decoding):**

| Model | Follows the format | Contains the gold answer |
|-------|-------------------:|-------------------------:|
| Module 9 SFT model | 0% | 47% |
| After cold start | 20% | 42% |
| After RL (80 steps, 35 min on CPU) | **100%** | 37% |

Example: *"That is a great question. The answer is 55 mph (89 km/h). Let me know if you have any other questions."*

## Notes for Windows / Anaconda

`helper_lib/__init__.py` and `model/cnn_model.py` set `KMP_DUPLICATE_LIB_OK=TRUE` before importing PyTorch, to avoid
the `OMP: Error #15` crash caused by Anaconda and PyTorch each loading their own OpenMP runtime.
