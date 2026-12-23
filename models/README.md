# Local model assets

For a no-download check, run `python -B -m src.scripts.verification.check_story_review` in the activated project environment. The CLI also accepts `--model wording`.

For multilingual comparison, run the first command from the repository root. Run both commands to enable the [complete regression suite](../src/tests/README.md#include-offline-model-tests).

```bash
python -m src.scripts.setup.download_models multilingual
python -m src.scripts.setup.download_models english
```

The [downloader](../src/scripts/setup/download_models.py) uses pinned revisions. Choose an explicit target to avoid downloading every available model.

| Download target | UI or CLI selector | Folder and intended use |
| --- | --- | --- |
| `english` | English MiniLM / `english` | `english/` · English passage and story comparisons. A pinned English snapshot in the local model cache can also be used by the retrieval backend. |
| `multilingual` | Multilingual MiniLM / `minilm` | `multilingual/` · Mixed-language or multilingual comparisons |
| `bge_m3` | BGE-M3 / `bge_m3` | `bge_m3/` · Alternative multilingual retrieval encoder |
| `reranker` | Experimental BGE scene reranking / `--reranker neural` | `reranker/` · [BAAI/bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3) cross-encoder for pairs of excerpts |
| `e5_large` | Multilingual E5 large / `e5_large` | `e5_large/` · Alternative multilingual retrieval using E5 passage formatting |
| `sentiment` | Separate sentiment asset | `sentiment/` · Optional sentiment checkpoint outside the catalogue retrieval selector |

The [download script](../src/scripts/setup/download_models.py) lists upstream IDs and pinned revisions for the four retrieval encoders. Omitting the argument or choosing `all` downloads every target, including sentiment. The sentiment target uses the upstream default revision. Keep this guide in version control. Downloaded model files stay local. On a new computer, download only the targets you plan to use.

If retrieval fails, check that the folder contains the model configuration, tokenizer and weights and that the launching process uses the intended `NARRATIVEIQ_HOME`. Qdrant indexes live under the Vault directory and are specific to each encoder. Ollama manages its generative models separately. [Retrieval implementation](../src/core/compare.py) · [Storage guide](../data/README.md)
