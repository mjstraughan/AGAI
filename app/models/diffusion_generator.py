import copy
import io
import math
import base64
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.utils import make_grid
from PIL import Image


def linear_diffusion_schedule(diffusion_times: torch.Tensor, min_rate: float = 1e-4, max_rate: float = 0.02):
    diffusion_times = diffusion_times.to(dtype=torch.float32)
    betas = min_rate + diffusion_times * (max_rate - min_rate)
    alphas = 1.0 - betas
    alpha_bars = torch.cumprod(alphas, dim=0)
    signal_rates = torch.sqrt(alpha_bars)
    noise_rates = torch.sqrt(1.0 - alpha_bars)
    return noise_rates, signal_rates


def cosine_diffusion_schedule(diffusion_times: torch.Tensor):
    signal_rates = torch.cos(diffusion_times * math.pi / 2)
    noise_rates = torch.sin(diffusion_times * math.pi / 2)
    return noise_rates, signal_rates


def offset_cosine_diffusion_schedule(
    diffusion_times: torch.Tensor,
    min_signal_rate: float = 0.02,
    max_signal_rate: float = 0.95,
):
    original_shape = diffusion_times.shape
    diffusion_times_flat = diffusion_times.flatten()

    start_angle = torch.acos(
        torch.tensor(max_signal_rate, dtype=torch.float32, device=diffusion_times.device)
    )
    end_angle = torch.acos(
        torch.tensor(min_signal_rate, dtype=torch.float32, device=diffusion_times.device)
    )

    diffusion_angles = start_angle + diffusion_times_flat * (end_angle - start_angle)
    signal_rates = torch.cos(diffusion_angles).reshape(original_shape)
    noise_rates = torch.sin(diffusion_angles).reshape(original_shape)
    return noise_rates, signal_rates


class SinusoidalEmbedding(nn.Module):
    def __init__(self, num_frequencies: int = 16):
        super().__init__()
        self.num_frequencies = num_frequencies
        frequencies = torch.exp(torch.linspace(math.log(1.0), math.log(1000.0), num_frequencies))
        self.register_buffer("angular_speeds", 2.0 * math.pi * frequencies.view(1, 1, 1, -1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.expand(-1, 1, 1, self.num_frequencies)
        sin_part = torch.sin(self.angular_speeds * x)
        cos_part = torch.cos(self.angular_speeds * x)
        return torch.cat([sin_part, cos_part], dim=-1)


class ResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.proj = (
            nn.Conv2d(in_channels, out_channels, kernel_size=1)
            if in_channels != out_channels
            else nn.Identity()
        )
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.proj(x)
        x = self.conv1(x)
        x = x * torch.sigmoid(x)
        x = self.conv2(x)
        return x + residual


class DownBlock(nn.Module):
    def __init__(self, width: int, block_depth: int, in_channels: int):
        super().__init__()
        self.blocks = nn.ModuleList()
        for _ in range(block_depth):
            self.blocks.append(ResidualBlock(in_channels, width))
            in_channels = width
        self.pool = nn.AvgPool2d(kernel_size=2)

    def forward(self, x: torch.Tensor, skips: list[torch.Tensor]) -> torch.Tensor:
        for block in self.blocks:
            x = block(x)
            skips.append(x)
        return self.pool(x)


class UpBlock(nn.Module):
    def __init__(self, width: int, block_depth: int, in_channels: int):
        super().__init__()
        self.blocks = nn.ModuleList()
        for _ in range(block_depth):
            self.blocks.append(ResidualBlock(in_channels + width, width))
            in_channels = width

    def forward(self, x: torch.Tensor, skips: list[torch.Tensor]) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        for block in self.blocks:
            skip = skips.pop()
            x = torch.cat([x, skip], dim=1)
            x = block(x)
        return x


class UNet(nn.Module):
    def __init__(self, image_size: int, num_channels: int, embedding_dim: int = 32):
        super().__init__()
        self.initial = nn.Conv2d(num_channels, 32, kernel_size=1)
        self.num_channels = num_channels
        self.image_size = image_size
        self.embedding_dim = embedding_dim
        self.embedding = SinusoidalEmbedding(num_frequencies=16)

        self.down1 = DownBlock(32, in_channels=64, block_depth=2)
        self.down2 = DownBlock(64, in_channels=32, block_depth=2)
        self.down3 = DownBlock(96, in_channels=64, block_depth=2)

        self.mid1 = ResidualBlock(in_channels=96, out_channels=128)
        self.mid2 = ResidualBlock(in_channels=128, out_channels=128)

        self.up1 = UpBlock(96, in_channels=128, block_depth=2)
        self.up2 = UpBlock(64, block_depth=2, in_channels=96)
        self.up3 = UpBlock(32, block_depth=2, in_channels=64)

        self.final = nn.Conv2d(32, num_channels, kernel_size=1)
        nn.init.zeros_(self.final.weight)

    def forward(self, noisy_images: torch.Tensor, noise_variances: torch.Tensor) -> torch.Tensor:
        skips: list[torch.Tensor] = []
        x = self.initial(noisy_images)
        noise_emb = self.embedding(noise_variances)
        noise_emb = F.interpolate(
            noise_emb.permute(0, 3, 1, 2),
            size=(self.image_size, self.image_size),
            mode="nearest",
        )
        x = torch.cat([x, noise_emb], dim=1)

        x = self.down1(x, skips)
        x = self.down2(x, skips)
        x = self.down3(x, skips)

        x = self.mid1(x)
        x = self.mid2(x)

        x = self.up1(x, skips)
        x = self.up2(x, skips)
        x = self.up3(x, skips)

        return self.final(x)


class DiffusionModel(nn.Module):
    def __init__(self, model: nn.Module, schedule_fn):
        super().__init__()
        self.network = model
        self.ema_network = copy.deepcopy(model)
        self.ema_network.eval()
        self.ema_decay = 0.8
        self.schedule_fn = schedule_fn
        self.normalizer_mean = 0.0
        self.normalizer_std = 1.0

    def to(self, device):
        super().to(device)
        self.ema_network.to(device)
        return self

    def set_normalizer(self, mean, std):
        self.normalizer_mean = mean
        self.normalizer_std = std

    def denormalize(self, x: torch.Tensor) -> torch.Tensor:
        return torch.clamp(x * self.normalizer_std + self.normalizer_mean, 0.0, 1.0)

    def denoise(self, noisy_images: torch.Tensor, noise_rates: torch.Tensor, signal_rates: torch.Tensor, training: bool):
        if training:
            network = self.network
            network.train()
        else:
            network = self.ema_network
            network.eval()

        pred_noises = network(noisy_images, noise_rates ** 2)
        pred_images = (noisy_images - noise_rates * pred_noises) / signal_rates
        return pred_noises, pred_images

    def reverse_diffusion(self, initial_noise: torch.Tensor, diffusion_steps: int) -> torch.Tensor:
        step_size = 1.0 / diffusion_steps
        current_images = initial_noise
        for step in range(diffusion_steps):
            t = (
                torch.ones((initial_noise.shape[0], 1, 1, 1), device=initial_noise.device)
                * (1.0 - step * step_size)
            )
            noise_rates, signal_rates = self.schedule_fn(t)
            pred_noises, pred_images = self.denoise(
                current_images, noise_rates, signal_rates, training=False
            )
            next_diffusion_times = t - step_size
            next_noise_rates, next_signal_rates = self.schedule_fn(next_diffusion_times)
            current_images = next_signal_rates * pred_images + next_noise_rates * pred_noises
        return pred_images

    def generate(
        self,
        num_images: int,
        diffusion_steps: int,
        image_size: int = 64,
        initial_noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if initial_noise is None:
            initial_noise = torch.randn(
                (num_images, self.network.num_channels, image_size, image_size),
                device=next(self.parameters()).device,
            )
        with torch.no_grad():
            return self.denormalize(self.reverse_diffusion(initial_noise, diffusion_steps))


SCHEDULES = {
    "offset_cosine": offset_cosine_diffusion_schedule,
    "cosine": cosine_diffusion_schedule,
    "linear": linear_diffusion_schedule,
}


class DiffusionGeneratorService:
    def __init__(
        self,
        checkpoint_path: str | None = None,
        image_size: int = 64,
        num_channels: int = 3,
        embedding_dim: int = 64,
        schedule_name: str = "offset_cosine",
        device: torch.device | None = None,
    ):
        self.device = device or (
            torch.device("mps")
            if torch.backends.mps.is_available()
            else torch.device("cuda")
            if torch.cuda.is_available()
            else torch.device("cpu")
        )
        self.image_size = image_size
        schedule_fn = SCHEDULES.get(schedule_name, offset_cosine_diffusion_schedule)
        unet = UNet(image_size=image_size, num_channels=num_channels, embedding_dim=embedding_dim)
        self.model = DiffusionModel(unet, schedule_fn).to(self.device)

        if checkpoint_path:
            ckpt = torch.load(checkpoint_path, map_location=self.device)
            self.model.network.load_state_dict(ckpt["model_state_dict"])
            self.model.ema_network.load_state_dict(ckpt["ema_model_state_dict"])
            if "normalizer_mean" in ckpt and "normalizer_std" in ckpt:
                self.model.set_normalizer(
                    ckpt["normalizer_mean"].to(self.device),
                    ckpt["normalizer_std"].to(self.device),
                )

        self.model.eval()

    def generate_grid_base64(
        self,
        num_images: int = 4,
        diffusion_steps: int = 50,
        seed: int | None = None,
    ) -> str:
        if seed is not None:
            torch.manual_seed(seed)

        samples = self.model.generate(
            num_images=num_images,
            diffusion_steps=diffusion_steps,
            image_size=self.image_size,
        ).cpu()
        grid = make_grid(samples, nrow=min(num_images, 4), normalize=False)
        arr = (grid.permute(1, 2, 0).numpy() * 255).clip(0, 255).astype("uint8")
        pil_img = Image.fromarray(arr)

        buf = io.BytesIO()
        pil_img.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("utf-8")