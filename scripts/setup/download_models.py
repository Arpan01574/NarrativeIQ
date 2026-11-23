"""Download selected model snapshots into the local NarrativeIQ models directory."""
import os
import sys
from pathlib import Path
from typing import NotRequired, TypedDict

from huggingface_hub import snapshot_download

ROOT = Path(os.environ.get("NARRATIVEIQ_HOME", Path.cwd())).resolve()
MODELS_DIR = ROOT / "models"


class ModelSpec(TypedDict):
    repo_id: str
    revision: NotRequired[str]
    target_dir: Path
    description: str


MODELS_TO_DOWNLOAD: dict[str, ModelSpec] = {
    "reranker": {
        "repo_id": "BAAI/bge-reranker-v2-m3",
        "revision": "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e",
        "target_dir": MODELS_DIR / "reranker",
        "description": "Multilingual scene cross-encoder for catalogue reranking",
    },
    "english": {
        "repo_id": "sentence-transformers/all-MiniLM-L6-v2",
        "revision": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
        "target_dir": MODELS_DIR / "english",
        "description": "English passage encoder",
    },
    "multilingual": {
        "repo_id": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        "revision": "e8f8c211226b894fcb81acc59f3b34ba3efd5f42",
        "target_dir": MODELS_DIR / "multilingual",
        "description": "Default multilingual catalogue encoder",
    },
    "bge_m3": {
        "repo_id": "BAAI/bge-m3",
        "revision": "5617a9f61b028005a4858fdac845db406aefb181",
        "target_dir": MODELS_DIR / "bge_m3",
        "description": "Scene-Level Embedding (8,192 tokens)",
    },
    "e5_large": {
        "repo_id": "intfloat/multilingual-e5-large",
        "revision": "3d7cfbdacd47fdda877c5cd8a79fbcc4f2a574f3",
        "target_dir": MODELS_DIR / "e5_large",
        "description": "Cross-Lingual Hindi<->English Retrieval",
    },
    "sentiment": {
        "repo_id": "cardiffnlp/twitter-roberta-base-sentiment-latest",
        "target_dir": MODELS_DIR / "sentiment" / "twitter-roberta-base-sentiment-latest",
        "description": "Paragraph-level sentiment classifier",
    },
}


def download_model(key: str):
    info = MODELS_TO_DOWNLOAD[key]
    repo_id = info["repo_id"]
    target_dir = info["target_dir"]
    print(f"\n=======================================================")
    print(f"Downloading {key} ({repo_id})")
    print(f"Target: {target_dir}")
    print(f"Description: {info['description']}")
    print(f"=======================================================")
    target_dir.mkdir(parents=True, exist_ok=True)
    ignored = ["onnx/*", "openvino/*", "onnx_*/*", "colbert*", "sparse_linear*", ".eval_results/*"]
    # These pinned encoders have safetensors weights. BGE-M3 still needs its .bin file.
    if key in {"english", "multilingual", "e5_large", "reranker"}:
        ignored.append("pytorch_model.bin")
    snapshot_download(
        repo_id=repo_id,
        local_dir=str(target_dir),
        revision=info.get("revision"),
        allow_patterns=["*.json", "*.txt", "*.model", "model.safetensors", "model-*.safetensors", "pytorch_model.bin"],
        ignore_patterns=ignored,
    )
    print(f"[SUCCESS] {key} downloaded to {target_dir}")


def main():
    target = sys.argv[1] if len(sys.argv) > 1 else "all"
    if target == "all":
        for k in MODELS_TO_DOWNLOAD:
            download_model(k)
    elif target in MODELS_TO_DOWNLOAD:
        download_model(target)
    else:
        print(f"Unknown target: {target}. Choose from all or {list(MODELS_TO_DOWNLOAD)}")
        sys.exit(1)

if __name__ == "__main__":
    main()
