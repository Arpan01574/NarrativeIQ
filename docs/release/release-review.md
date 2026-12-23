# Release review

The public edition starts with an empty personal Library. Use only material you have permission to process. The [software licence](../../LICENSE) and [scope notice](../../NOTICE) cover the original software. Model downloads and third-party materials retain their own terms.

## Portability checks

The [test suite](../../src/tests/README.md) contains 409 checks. The number that run depends on the installed models.

| Environment | Passed | Skipped | What to expect |
| --- | ---: | ---: | --- |
| Windows · Python 3.13 · without MiniLM | 403 | 6 | Two encoder tests and four tokenizer checks require cached assets |
| Windows · Python 3.13 · both MiniLM encoders enabled | 409 | 0 | Includes the six MiniLM checks and three spaCy checks |
| Linux · Python 3.11 · offline Docker checks | 400 | 9 | Skips the six MiniLM checks and three checks that use spaCy with `en_core_web_sm` |

The [Dockerfile](../../Dockerfile) includes the tests in its `checks` stage. The runtime image and [Python wheel](../../pyproject.toml) omit them. The runtime check confirmed that the dashboard stayed locked without credentials.

### Reproduce the portable check

After [installation](../guides/getting-started.md), open the repository root in an activated PowerShell environment. These settings last for this terminal session.

```powershell
$env:NARRATIVEIQ_LOCAL_ONLY = "1"
$env:NARRATIVEIQ_TEST_MODEL = "0"
$env:NARRATIVEIQ_DATA = Join-Path ([IO.Path]::GetTempPath()) ("niq-check-" + [guid]::NewGuid())
python -m pip check
python -B -m unittest discover -s src/tests
python -B -m src.scripts.verification.check_story_review
```

The [review example](../../src/scripts/verification/check_story_review.py) used a temporary Vault. It searched three references and ranked **Demo · The airport driver** first. It checked the quoted text against the original offsets, saved a revision and exported the rescan. The shared sequence changed from six actions to five. Installed tokenizers can reduce the skip count even in offline mode.

### What ships

- [Application source](../../README.md#project-structure), [benchmark runners](../../src/scripts/README.md) and the [evaluation files](../../evaluation/README.md) needed for the documented public examples.
- [Recorded walkthroughs](../guides/walkthrough.md) show a populated Library. Each new installation creates its own Vault.
- [Comparison results](../../evaluation/results/accuracy-v15.md) and [editing results](../../evaluation/results/scene-edits-v16.md) identify distinct experiments. The offline verification commands make no live Gemini requests.

Keep API keys, manuscripts, vector indexes, Vaults, weights and completed reviewer worksheets outside version control. Transfer a [private backup](../../data/README.md) separately. The [CI workflow](../../.github/workflows/ci.yml) defines the platform and container checks.
