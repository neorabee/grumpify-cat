# PROGRESS

- Step 0.1 done: created layout + .venv; `python -c "import torch, torchvision, fastapi, PIL; print(torch.__version__, torch.cuda.is_available())"` printed `2.16.0+cpu False`. CPU-only torch wheel installed because no NVIDIA driver is loaded (`/dev/nvidia*` absent, no `nvidia-smi`); torch.cuda.is_available()=False.
