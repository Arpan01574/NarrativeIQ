# Release review

The public edition starts with an empty personal Library. Use only material you have permission to process. The [software licence](../../LICENSE) and [scope notice](../../NOTICE) cover the original software. Model downloads and third-party materials retain their own terms.

## Portability checks

Follow the [setup guide](../guides/getting-started.md) to create a fresh environment. Run the [offline tests](../../tests/README.md) and `python -B -m scripts.verification.check_story_review`. These exercise local example data. Install encoders separately when you need semantic retrieval.

Keep API keys, manuscripts, indexes, personal Vaults and reviewer worksheets outside version control. Transfer a [private backup](../../data/README.md) separately.
