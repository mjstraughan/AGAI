import io
import base64
import torch
import torch.nn as nn
from torchvision.utils import make_grid
from PIL import Image


def swish(x: torch.Tensor) -> torch.Tensor:
    return x * torch.sigmoid(x)


class EnergyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=5, stride=2, padding=2)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1)
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1)
        self.conv4 = nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1)

        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(64 * 2 * 2, 64)
        self.fc2 = nn.Linear(64, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = swish(self.conv1(x))
        x = swish(self.conv2(x))
        x = swish(self.conv3(x))
        x = swish(self.conv4(x))
        x = self.flatten(x)
        x = swish(self.fc1(x))
        return self.fc2(x)


def generate_samples(
    nn_energy_model: nn.Module,
    inp_imgs: torch.Tensor,
    steps: int = 256,
    step_size: float = 10.0,
    noise_std: float = 0.01,
) -> torch.Tensor:
    nn_energy_model.eval()
    imgs = inp_imgs.detach()

    for _ in range(steps):
        with torch.no_grad():
            noise = torch.randn_like(imgs) * noise_std
            imgs = (imgs + noise).clamp(-1.0, 1.0)

        imgs = imgs.detach().requires_grad_(True)
        energy = nn_energy_model(imgs)
        (grads,) = torch.autograd.grad(
            energy,
            imgs,
            grad_outputs=torch.ones_like(energy),
        )

        with torch.no_grad():
            grads = grads.clamp(-0.03, 0.03)
            imgs = (imgs - step_size * grads).clamp(-1.0, 1.0)

    return imgs.detach()


class EBMGeneratorService:
    def __init__(self, checkpoint_path: str | None = None, device: torch.device | None = None):
        self.device = device or (
            torch.device("mps")
            if torch.backends.mps.is_available()
            else torch.device("cuda")
            if torch.cuda.is_available()
            else torch.device("cpu")
        )
        self.model = EnergyModel().to(self.device)
        if checkpoint_path:
            state = torch.load(checkpoint_path, map_location=self.device)
            state_dict = state.get("model_state_dict", state)
            self.model.load_state_dict(state_dict)
        self.model.eval()

    def generate_grid_base64(
        self,
        num_images: int = 8,
        steps: int = 256,
        step_size: float = 10.0,
        noise_std: float = 0.01,
        seed: int | None = None,
    ) -> str:
        if seed is not None:
            torch.manual_seed(seed)

        init_imgs = torch.rand((num_images, 1, 32, 32), device=self.device) * 2.0 - 1.0
        samples = generate_samples(
            self.model,
            init_imgs,
            steps=steps,
            step_size=step_size,
            noise_std=noise_std,
        )
        clipped = torch.clamp((samples + 1.0) / 2.0, 0.0, 1.0).cpu()
        grid = make_grid(clipped, nrow=min(num_images, 4), normalize=False)
        arr = (grid.permute(1, 2, 0).numpy() * 255).clip(0, 255).astype("uint8")
        pil_img = Image.fromarray(arr.squeeze(-1) if arr.shape[-1] == 1 else arr)

        buf = io.BytesIO()
        pil_img.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("utf-8")