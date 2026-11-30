"""Sube la app a un Hugging Face Space (Docker).

Uso (desde la raíz del repo):
    export HF_TOKEN=hf_xxx            # token con permiso de escritura
    python deploy/hf_deploy.py        # crea/actualiza <usuario>/epp-detector
"""
import os
import sys
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parent.parent
SPACE_NAME = os.getenv("SPACE_NAME", "epp-detector")

token = os.getenv("HF_TOKEN")
if not token:
    sys.exit("Falta HF_TOKEN. Crea un token de escritura en https://huggingface.co/settings/tokens")

api = HfApi(token=token)
user = api.whoami()["name"]
repo_id = f"{user}/{SPACE_NAME}"

api.create_repo(repo_id, repo_type="space", space_sdk="docker", exist_ok=True)
print(f"Space: https://huggingface.co/spaces/{repo_id}")

# Solo lo necesario para correr la app
api.upload_folder(
    repo_id=repo_id, repo_type="space", folder_path=str(ROOT),
    allow_patterns=["Dockerfile", "api/app/*.py", "api/requirements.txt",
                    "api/weights/best.pt", "web/dist/**"],
    commit_message="Despliegue de la app EPP Detector",
)
api.upload_file(
    repo_id=repo_id, repo_type="space",
    path_or_fileobj=str(ROOT / "deploy" / "README_space.md"), path_in_repo="README.md",
    commit_message="README del Space",
)
host = repo_id.lower().replace("/", "-").replace("_", "-")
print(f"Subido. La app estará en: https://{host}.hf.space  (el primer build tarda ~5-10 min)")
