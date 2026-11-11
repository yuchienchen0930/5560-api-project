import copy
import math
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Fully Connected Neural Network (FCNN)
class FCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.fc = nn.Sequential(
            nn.Linear(28*28, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        x = self.flatten(x)
        return self.fc(x)

# Convolutional Neural Network (CNN)
class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.fc = nn.Sequential(
            nn.Linear(64*7*7, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)

# Enhanced CNN (with BatchNorm + Dropout)
class EnhancedCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.fc = nn.Sequential(
            nn.Linear(64*7*7, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 10)
        )

    def forward(self, x):
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)

# ---------- GAN (Module 6 / Assignment 3) ----------

# Generator: noise (N, 100) -> image (N, 1, 28, 28) in [-1, 1]
class Generator(nn.Module):
    def __init__(self, z_dim=100):
        super().__init__()
        self.z_dim = z_dim
        self.fc = nn.Linear(z_dim, 7 * 7 * 128)                                     # (N, 100) -> (N, 6272)
        self.deconv1 = nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1)  # 7x7 -> 14x14
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(True)
        self.deconv2 = nn.ConvTranspose2d(64, 1, kernel_size=4, stride=2, padding=1)    # 14x14 -> 28x28
        self.tanh = nn.Tanh()

    def forward(self, z):
        x = self.fc(z.view(z.size(0), -1))
        x = x.view(-1, 128, 7, 7)
        x = self.relu(self.bn1(self.deconv1(x)))
        return self.tanh(self.deconv2(x))

# Discriminator: image (N, 1, 28, 28) -> one logit per image (apply sigmoid for real/fake probability)
class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 64, kernel_size=4, stride=2, padding=1)    # 28x28 -> 14x14
        self.act1 = nn.LeakyReLU(0.2, inplace=True)
        self.conv2 = nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1)  # 14x14 -> 7x7
        self.bn2 = nn.BatchNorm2d(128)
        self.act2 = nn.LeakyReLU(0.2, inplace=True)
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(128 * 7 * 7, 1)

    def forward(self, x):
        x = self.act1(self.conv1(x))
        x = self.act2(self.bn2(self.conv2(x)))
        return self.fc(self.flatten(x))

# Wrapper so get_model("GAN") returns both networks as one module
class GAN(nn.Module):
    def __init__(self, z_dim=100):
        super().__init__()
        self.z_dim = z_dim
        self.generator = Generator(z_dim)
        self.discriminator = Discriminator()

    def forward(self, z):
        return self.generator(z)

# Factory function to get model by name
def get_model(model_name):
    if model_name == "FCNN":
        return FCNN()
    elif model_name == "CNN":
        return CNN()
    elif model_name == "EnhancedCNN":
        return EnhancedCNN()
    elif model_name == "GAN":
        return GAN()
    elif model_name == "Diffusion":
        return DiffusionModel(UNet(image_size=32, num_channels=3), offset_cosine_diffusion_schedule)
    elif model_name == "EBM":
        return EBM(EnergyModel(in_channels=3), alpha=0.1, steps=60, step_size=10, noise=0.005)
    else:
        raise ValueError(f"Unknown model name: {model_name}")


# ---------- Diffusion model (Module 8 Practical 2) ----------

class SinusoidalEmbedding(nn.Module):
    """Embeds the noise variance with sin/cos at 16 log-spaced frequencies between 1 and 1000."""
    def __init__(self, num_frequencies=16):
        super().__init__()
        self.num_frequencies = num_frequencies
        frequencies = torch.exp(torch.linspace(math.log(1.0), math.log(1000.0), num_frequencies))
        self.register_buffer("angular_speeds", 2.0 * math.pi * frequencies.view(1, 1, 1, -1))

    def forward(self, x):
        """x: (B, 1, 1, 1) -> (B, 1, 1, 2 * num_frequencies)"""
        x = x.expand(-1, 1, 1, self.num_frequencies)
        return torch.cat([torch.sin(self.angular_speeds * x), torch.cos(self.angular_speeds * x)], dim=-1)

def offset_cosine_diffusion_schedule(diffusion_times, min_signal_rate=0.02, max_signal_rate=0.95):
    """diffusion_times in [0, 1] -> (noise_rates, signal_rates) with noise_rate^2 + signal_rate^2 = 1."""
    start_angle = math.acos(max_signal_rate)
    end_angle = math.acos(min_signal_rate)
    diffusion_angles = start_angle + diffusion_times * (end_angle - start_angle)
    return torch.sin(diffusion_angles), torch.cos(diffusion_angles)

def swish(x):
    return x * torch.sigmoid(x)

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.proj = nn.Conv2d(in_channels, out_channels, kernel_size=1) if in_channels != out_channels else nn.Identity()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)

    def forward(self, x):
        residual = self.proj(x)
        x = swish(self.conv1(x))
        x = self.conv2(x)
        return x + residual

class DownBlock(nn.Module):
    """Residual blocks (outputs saved as skip connections) followed by 2x average-pool downsampling."""
    def __init__(self, width, block_depth, in_channels):
        super().__init__()
        self.blocks = nn.ModuleList()
        for _ in range(block_depth):
            self.blocks.append(ResidualBlock(in_channels, width))
            in_channels = width
        self.pool = nn.AvgPool2d(kernel_size=2)

    def forward(self, x, skips):
        for block in self.blocks:
            x = block(x)
            skips.append(x)
        return self.pool(x)

class UpBlock(nn.Module):
    """2x bilinear upsampling followed by residual blocks that consume the matching skip connections."""
    def __init__(self, width, block_depth, in_channels):
        super().__init__()
        self.blocks = nn.ModuleList()
        for _ in range(block_depth):
            self.blocks.append(ResidualBlock(in_channels + width, width))
            in_channels = width

    def forward(self, x, skips):
        x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
        for block in self.blocks:
            x = block(torch.cat([x, skips.pop()], dim=1))
        return x

class UNet(nn.Module):
    """Predicts the noise in a noisy image, conditioned on the noise variance (32x32 -> 16 -> 8 -> 4 bottleneck)."""
    def __init__(self, image_size=32, num_channels=3):
        super().__init__()
        self.image_size = image_size
        self.num_channels = num_channels
        self.initial = nn.Conv2d(num_channels, 32, kernel_size=1)
        self.embedding = SinusoidalEmbedding(num_frequencies=16)

        self.down1 = DownBlock(32, in_channels=64, block_depth=2)
        self.down2 = DownBlock(64, in_channels=32, block_depth=2)
        self.down3 = DownBlock(96, in_channels=64, block_depth=2)

        self.mid1 = ResidualBlock(96, 128)
        self.mid2 = ResidualBlock(128, 128)

        self.up1 = UpBlock(96, in_channels=128, block_depth=2)
        self.up2 = UpBlock(64, in_channels=96, block_depth=2)
        self.up3 = UpBlock(32, in_channels=64, block_depth=2)

        self.final = nn.Conv2d(32, num_channels, kernel_size=1)
        nn.init.zeros_(self.final.weight)

    def forward(self, noisy_images, noise_variances):
        skips = []
        x = self.initial(noisy_images)
        noise_emb = self.embedding(noise_variances)                       # (B, 1, 1, 32)
        noise_emb = F.interpolate(noise_emb.permute(0, 3, 1, 2), size=x.shape[-2:], mode='nearest')
        x = torch.cat([x, noise_emb], dim=1)                              # (B, 64, 32, 32)

        x = self.down1(x, skips)
        x = self.down2(x, skips)
        x = self.down3(x, skips)
        x = self.mid2(self.mid1(x))
        x = self.up1(x, skips)
        x = self.up2(x, skips)
        x = self.up3(x, skips)
        return self.final(x)

class DiffusionModel(nn.Module):
    """Trains the UNet to predict noise; generates images with an EMA copy of the UNet."""
    def __init__(self, network, schedule_fn, ema_decay=0.999):
        super().__init__()
        self.network = network
        self.ema_network = copy.deepcopy(network)
        self.ema_network.requires_grad_(False)
        self.ema_decay = ema_decay
        self.schedule_fn = schedule_fn
        # Per-channel normalization so training images have mean 0 and variance 1
        self.register_buffer("normalizer_mean", torch.zeros(1, network.num_channels, 1, 1))
        self.register_buffer("normalizer_std", torch.ones(1, network.num_channels, 1, 1))

    def set_normalizer(self, mean, std):
        self.normalizer_mean.copy_(torch.as_tensor(mean).view(1, -1, 1, 1))
        self.normalizer_std.copy_(torch.as_tensor(std).view(1, -1, 1, 1))

    @torch.no_grad()
    def sync_ema(self):
        """Copy the trained weights into the EMA network. With decay 0.999 the EMA needs several thousand
        steps to forget the random initialization (0.999^2343 ~ 10% after 3 CIFAR-10 epochs at batch 64),
        so after a short training run the final weights generate much better images."""
        self.ema_network.load_state_dict(self.network.state_dict())

    def denormalize(self, x):
        # Undo the per-channel normalization (back to [-1, 1]), then map to [0, 1] for display
        x = x * self.normalizer_std + self.normalizer_mean
        return torch.clamp((x + 1.0) / 2.0, 0.0, 1.0)

    def denoise(self, noisy_images, noise_rates, signal_rates, training):
        network = self.network if training else self.ema_network
        network.train(training)
        pred_noises = network(noisy_images, noise_rates ** 2)
        pred_images = (noisy_images - noise_rates * pred_noises) / signal_rates
        return pred_noises, pred_images

    def reverse_diffusion(self, initial_noise, diffusion_steps):
        step_size = 1.0 / diffusion_steps
        current_images = initial_noise
        for step in range(diffusion_steps):
            t = torch.ones((initial_noise.shape[0], 1, 1, 1), device=initial_noise.device) * (1 - step * step_size)
            noise_rates, signal_rates = self.schedule_fn(t)
            pred_noises, pred_images = self.denoise(current_images, noise_rates, signal_rates, training=False)
            next_noise_rates, next_signal_rates = self.schedule_fn(t - step_size)
            current_images = next_signal_rates * pred_images + next_noise_rates * pred_noises
        return pred_images

    @torch.no_grad()
    def generate(self, num_images, diffusion_steps=20, initial_noise=None):
        if initial_noise is None:
            n, size = self.network.num_channels, self.network.image_size
            initial_noise = torch.randn((num_images, n, size, size), device=self.normalizer_mean.device)
        return self.denormalize(self.reverse_diffusion(initial_noise, diffusion_steps))

    def train_step(self, images, optimizer, loss_fn):
        images = (images - self.normalizer_mean) / self.normalizer_std
        noises = torch.randn_like(images)
        diffusion_times = torch.rand((images.size(0), 1, 1, 1), device=images.device)
        noise_rates, signal_rates = self.schedule_fn(diffusion_times)
        noisy_images = signal_rates * images + noise_rates * noises

        pred_noises, _ = self.denoise(noisy_images, noise_rates, signal_rates, training=True)
        loss = loss_fn(pred_noises, noises)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        with torch.no_grad():
            for ema_param, param in zip(self.ema_network.parameters(), self.network.parameters()):
                ema_param.copy_(self.ema_decay * ema_param + (1. - self.ema_decay) * param)
        return loss.item()

    @torch.no_grad()
    def test_step(self, images, loss_fn):
        images = (images - self.normalizer_mean) / self.normalizer_std
        noises = torch.randn_like(images)
        diffusion_times = torch.rand((images.size(0), 1, 1, 1), device=images.device)
        noise_rates, signal_rates = self.schedule_fn(diffusion_times)
        noisy_images = signal_rates * images + noise_rates * noises
        pred_noises, _ = self.denoise(noisy_images, noise_rates, signal_rates, training=False)
        return loss_fn(pred_noises, noises).item()


# ---------- Energy-based model (Module 8 Practical 1) ----------

class EnergyModel(nn.Module):
    """CNN mapping a 32x32 image to a scalar energy E(x, w): low energy = realistic image."""
    def __init__(self, in_channels=3):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 16, kernel_size=5, stride=2, padding=2)  # 16x16
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1)           # 8x8
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1)           # 4x4
        self.conv4 = nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1)           # 2x2
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(64 * 2 * 2, 64)
        self.fc2 = nn.Linear(64, 1)

    def forward(self, x):
        x = swish(self.conv1(x))
        x = swish(self.conv2(x))
        x = swish(self.conv3(x))
        x = swish(self.conv4(x))
        x = swish(self.fc1(self.flatten(x)))
        return self.fc2(x)

def langevin_sampling(nn_energy_model, inp_imgs, steps, step_size, noise_std):
    """Langevin dynamics: gradient descent on the INPUT images to lower their energy (weights stay fixed)."""
    nn_energy_model.eval()
    for _ in range(steps):
        # Adding noise does not need to be tracked in the computational graph
        with torch.no_grad():
            inp_imgs = (inp_imgs + torch.randn_like(inp_imgs) * noise_std).clamp(-1.0, 1.0)
        inp_imgs.requires_grad_(True)

        energy = nn_energy_model(inp_imgs)
        # Gradient with respect to the input images (not the parameters); grad_outputs gives one gradient per image
        grads, = torch.autograd.grad(energy, inp_imgs, grad_outputs=torch.ones_like(energy))

        with torch.no_grad():
            inp_imgs = (inp_imgs - step_size * grads.clamp(-0.03, 0.03)).clamp(-1.0, 1.0)
    return inp_imgs.detach()

class Buffer:
    """Replay buffer of previous Langevin samples, so sampling does not restart from noise every step."""
    def __init__(self, model, device='cpu', channels=3, size=32, batch_size=128, max_size=8192):
        self.model, self.device = model, device
        self.shape, self.batch_size, self.max_size = (channels, size, size), batch_size, max_size
        self.examples = [torch.rand((1, *self.shape), device=device) * 2 - 1 for _ in range(batch_size)]

    def sample_new_exmps(self, steps, step_size, noise):
        n_new = np.random.binomial(self.batch_size, 0.05)                     # ~5% fresh random images
        new_rand_imgs = torch.rand((n_new, *self.shape), device=self.device) * 2 - 1
        old_imgs = torch.cat(random.choices(self.examples, k=self.batch_size - n_new), dim=0)
        inp_imgs = torch.cat([new_rand_imgs, old_imgs], dim=0)

        new_imgs = langevin_sampling(self.model, inp_imgs, steps, step_size, noise)
        self.examples = (list(torch.split(new_imgs, 1, dim=0)) + self.examples)[:self.max_size]
        return new_imgs

class EBM(nn.Module):
    """Trains the energy model with contrastive divergence + energy regularization."""
    def __init__(self, model, alpha, steps, step_size, noise, device='cpu'):
        super().__init__()
        self.model = model
        self.alpha, self.steps, self.step_size, self.noise = alpha, steps, step_size, noise
        self.device = device
        self.buffer = Buffer(self.model, device=device)

    def to(self, device):
        super().to(device)
        if str(device) != str(self.device):  # keep the replay buffer unless the device changes
            self.device = device
            self.buffer = Buffer(self.model, device=device)
        return self

    def train_step(self, real_imgs, optimizer):
        real_imgs = (real_imgs + torch.randn_like(real_imgs) * self.noise).clamp(-1.0, 1.0)
        fake_imgs = self.buffer.sample_new_exmps(steps=self.steps, step_size=self.step_size, noise=self.noise)

        self.model.train()
        inp_imgs = torch.cat([real_imgs, fake_imgs], dim=0).detach()
        out_scores = self.model(inp_imgs)
        real_out, fake_out = torch.split(out_scores, [real_imgs.size(0), fake_imgs.size(0)], dim=0)

        cdiv_loss = real_out.mean() - fake_out.mean()                          # lower E(real), raise E(fake)
        reg_loss = self.alpha * (real_out.pow(2).mean() + fake_out.pow(2).mean())
        loss = cdiv_loss + reg_loss

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=0.1)
        optimizer.step()
        return {"loss": loss.item(), "reg": reg_loss.item(), "cdiv": cdiv_loss.item(),
                "real": real_out.mean().item(), "fake": fake_out.mean().item()}

    def generate(self, num_images, steps=256, step_size=None, noise=None):
        x = torch.rand((num_images, *self.buffer.shape), device=self.device) * 2 - 1
        x = langevin_sampling(self.model, x, steps, step_size or self.step_size, noise or self.noise)
        return (x + 1) / 2

