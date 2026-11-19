import base64
import json
import urllib.request

for endpoint, payload, out_file in [
    (
        "ebm",
        {"num_images": 4, "steps": 32, "step_size": 10.0, "noise_std": 0.01, "seed": 42},
        "ebm_test.png",
    ),
    (
        "diffusion",
        {"num_images": 4, "diffusion_steps": 20, "seed": 42},
        "diffusion_test.png",
    ),
]:
    req = urllib.request.Request(
        f"http://127.0.0.1:8000/generate/{endpoint}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    with open(out_file, "wb") as f:
        f.write(base64.b64decode(data["image_base64"]))
    print(f"Saved {out_file}")