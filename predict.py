# predict.py
from cog import BasePredictor, Input, Path
from typing import Optional
import random
import numpy as np
from PIL import Image
import torch
from diffusers import DiffusionPipeline
import os


def resize_longest_side(img: Image.Image, target: int) -> Image.Image:
    if not target or target <= 0:
        return img
    w, h = img.size
    if w >= h:
        new_w = target
        new_h = round(h * target / w)
    else:
        new_h = target
        new_w = round(w * target / h)
    return img.resize((int(new_w), int(new_h)), Image.BICUBIC)


def normal_vec_to_pil(vec: np.ndarray) -> Image.Image:
    vec = vec / np.clip(np.linalg.norm(vec, axis=-1, keepdims=True), 1e-6, None)
    arr = ((vec + 1.0) * 0.5 * 255.0).clip(0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


class Predictor(BasePredictor):
    def setup(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if self.device == "cuda" else torch.float32

        # Load the Marigold pipeline using DiffusionPipeline
        self.pipe = DiffusionPipeline.from_pretrained(
            "prs-eth/marigold-normals-v1-1",
            torch_dtype=dtype,
        ).to(self.device)
        
        # Enable memory efficient attention if using CUDA
        if self.device == "cuda":
            try:
                self.pipe.enable_xformers_memory_efficient_attention()
            except:
                pass  # xformers not available, but that's ok
        
        self.pipe.set_progress_bar_config(disable=True)
        torch.set_grad_enabled(False)

    def _run_once(
        self,
        img: Image.Image,
        steps: Optional[int],
        seed: Optional[int],
    ) -> Image.Image:
        gen = None
        if seed is not None:
            gen = torch.Generator(device=self.device).manual_seed(int(seed))

        # Call the pipeline with correct output_type
        if self.device == "cuda":
            with torch.inference_mode(), torch.autocast("cuda"):
                out = self.pipe(
                    img, 
                    generator=gen, 
                    num_inference_steps=int(steps) if steps else 4,
                    output_type="np"  # Changed from "pil" to "np"
                )
        else:
            with torch.inference_mode():
                out = self.pipe(
                    img, 
                    generator=gen, 
                    num_inference_steps=int(steps) if steps else 4,
                    output_type="np"  # Changed from "pil" to "np"
                )

        # Convert numpy array to PIL Image
        # The output should be in range [0, 1] or [-1, 1]
        normals_array = out[0]  # Get the first (and only) output
        if normals_array.min() < 0:  # If in [-1, 1] range
            normals_array = (normals_array + 1) * 0.5  # Convert to [0, 1]
        normals_array = (normals_array * 255).clip(0, 255).astype(np.uint8)
        return Image.fromarray(normals_array, mode="RGB")

    def predict(
        self,
        image: Path = Input(description="Input room image (jpg/png)"),
        processing_res: int = Input(description="Resize longest side to this px (0=off)", default=768),
        ensemble_size: int = Input(description="Average N runs with different seeds", default=1),
        denoise_steps: int = Input(description="Number of denoising steps", default=4),
        seed: int = Input(description="Base seed (-1 for random)", default=-1),
    ) -> Path:
        # Load and preprocess image
        pil = Image.open(image).convert("RGB")
        pil = resize_longest_side(pil, processing_res)

        # Generate normals
        if ensemble_size <= 1:
            s = None if seed < 0 else seed
            out = self._run_once(pil, denoise_steps, s)
        else:
            base = random.randint(0, 2**31 - 1) if seed < 0 else seed
            acc = None
            for i in range(int(ensemble_size)):
                img_i = self._run_once(pil, denoise_steps, base + i)
                vec_i = np.array(img_i, dtype=np.float32) / 255.0
                vec_i = vec_i * 2.0 - 1.0  # Convert back to vector space
                acc = vec_i if acc is None else (acc + vec_i)
            out = normal_vec_to_pil(acc / float(ensemble_size))

        # Save output
        out_path = Path("/tmp/normals.png")
        out.save(str(out_path), format="PNG")
        return out_path
