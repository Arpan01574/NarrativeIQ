# Presenting NarrativeIQ

Start with the [built-in example](../../README.md#try-a-comparison). Run `python app.py --local-only`, choose **New story → Try an example** and select **Run example comparison**. A private catalogue and a cloud key are unnecessary.

1. Show the three sample references. Open **Demo · The airport driver** and compare the paired quotations.
2. Explain which decisions occur in the same order despite the change of setting. Show the source offsets behind one quotation.
3. Change a decision, save a revision and rescan against the same references. Compare the two reports.
4. Explain what remains uncertain. A shorter shared sequence alone cannot establish a better story. Connect that distinction to the [evaluation](../../evaluation/README.md) and [limitations](limitations.md).

To reproduce a fixed edit from the terminal, run `python -B -m src.scripts.verification.check_story_review`. With the default wording model, the example moves from six shared actions to five. A different edit can give a different result.
