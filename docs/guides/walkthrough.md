# From 50 episodes to one edit

[1 · Compare a series (2 min 06 s)](../assets/demo/NarrativeIQ-demo.mp4) · [English subtitles](../assets/demo/NarrativeIQ-demo.srt)<br>
[2 · Review Gemini’s edits (2 min 50 s)](../assets/demo/NarrativeIQ-revision.mp4) · [English subtitles](../assets/demo/NarrativeIQ-revision.srt)<br>
[3 · Read the story signals (2 min 06 s)](../assets/demo/NarrativeIQ-insights.mp4) · [English subtitles](../assets/demo/NarrativeIQ-insights.srt)

All three guides follow *I Married a Broken Soldier. He was a Duke* through the running Streamlit dashboard. The app received the actual 50-file folder. The video illustrates the operating system’s folder picker to keep personal directories off screen. The cursor, highlights and narration guide the viewer through the controls. Long computation waits are shortened. Open `docs/assets/demo/index.html` locally to choose a guide or chapter. Use **−10 s** and **+10 s** to replay a step, **Stop** to return to the beginning, or **Zoom** to inspect the screen at 150% or 200%. Scroll or swipe inside a magnified video to move around.

## Following along today

These videos show an earlier version of NarrativeIQ. The recordings, captions and screenshots are included here. The original manuscripts and populated Vault stay on the recording computer. To follow along, [start with an empty Vault](getting-started.md#get-to-a-result-on-an-empty-vault) and use your own files or the built-in example. The current [scene editor](editor-guide.md) shows Gemini’s proposed addition separately for eligible complete plot scenes up to 2,400 characters. Your matches and available edits depend on the Vault, model and provider settings.

## 1. Start with the library

The recorded session started with 100 works and 1,068 parts. The Duke submission was new to that library. In your own installation, [build a reference catalogue](../../README.md#build-the-reference-catalogue), then open **New story** and check **Reference library** before submitting anything.

## 2. Upload a folder

Choose **Folder → Upload directories**. Select one folder containing all 50 numbered episode files, then confirm. Expand **50 files selected · Check reading order**. Look at the first and last entries. Correct any missing episodes before you start. The draft title comes from the folder and can be edited.

[Watch a short preview of the folder upload](../assets/demo/folder-preview.webp)

![Uploaded episode list and the reading order check](../assets/screenshots/reading-order.png)

For a single passage, choose **Paste text**, click **Draft manuscript** and paste with **Ctrl+V** or **⌘V**. Give a new story its own title. Reuse the same title for an updated version of an earlier submission.

## 3. Choose the comparison

Leave **Story format** on **Auto**. We chose **English** and **Comparison model → Choose manually → Multilingual MiniLM** because the library includes several languages. Leave the title and genre filters empty. Check that **Full library search** says 100 eligible stories, then click **Analyse story**. [Model setup](getting-started.md)

![Multilingual MiniLM selected for the complete library](../assets/screenshots/search.png)

## 4. Read the results

The search shortlisted 20 of the 100 titles, compared 10 in depth and showed these five. The report recorded zero skips.

| Rank | Reference | Overall overlap | Event order |
| --- | --- | ---: | ---: |
| 1 | The Forged Signature | 48.1% | 2.9% |
| 2 | The Six Month Bet | 41.8% | 1.8% |
| 3 | The Soldier in Her Room | 41.1% | 2.4% |
| 4 | The Missing Manuscript | 40.8% | 2.2% |
| 5 | His Wife’s Birthday | 40.3% | 2.0% |

![Five named references sorted by their overall scores](../assets/screenshots/ranking.png)

The five finalists appear in descending order of overall overlap. **Related** means the title is worth inspecting. No result had enough evidence to flag a repeated plot. The first row’s 48.1% describes similarity across available measures. It cannot tell us how much text was copied.

Open **Inspect a reference → The Six Month Bet**. The words and situations are close in places, yet few events align in order. Read the actions and the evidence against the match before recommending an edit. **Download analysis JSON** saves the report, including source excerpts. Keep the export private when you are working with an unpublished manuscript.

![Evidence to check for The Six Month Bet](../assets/screenshots/match.png)

## 5. Ask Gemini about one scene

In **Recommendations**, set **Reference story** to **The Six Month Bet**. Read **Your draft** and **Matching reference**. The first passage shows Juliana pointing at Gerald. The second describes someone opening a door. The wording suggests a confrontation in both cases. Do the characters actually make the same decision?

![Juliana’s gesture in episode 12 and the passage in the reference](../assets/screenshots/evidence.png)

With [Gemini enabled](getting-started.md#automatic-scene-edits), choose **Write three edits for this match**. Guide 2 shows one live request to Google. It included the 41-character draft excerpt, a 173-character reference excerpt, action labels and instructions. The rest of the manuscripts stayed on the computer. Only use this action with text you can share.

**Gemini’s assessment was “Shared premise only.”** The assessment applies to those excerpts. The original catalogue ranking stays in place. The app recorded three suggestions from `gemini-3.5-flash-lite` and usage of 442 input and 348 output tokens. This demonstration is separate from the [four-language evaluation](../../evaluation/results/scene-edits-v16.md).

![Gemini’s saved assessment, two supporting quotes and usage](../assets/screenshots/gemini.png)

## 6. Decide what to keep

The rest of guide 2 runs offline with the saved answer. **Local mode · Gemini disabled** means no new requests can be made during this part of the recording. The three suggestions retain their Gemini attribution.

1. Open **Alternative** and select **Pehla Badlaav**, the first option. Check **Automatic checks**. All three suggestions needed review.
2. Open **Inspect the unverified suggestion**. Gemini makes Gerald point back. Dropping its wording into the middle of Juliana’s sentence would break the grammar. The editor keeps the original passage in the text box.
3. In **Edited replacement passage**, try *stepping aside to let Gerald speak first.* This is the editor’s version. It keeps the idea of giving Gerald a turn to act.
4. Choose **Check proposed edit**. The preview warns that a distinctive decision may be lost. Revisit the following dialogue and the linked later scenes before accepting. A linked scene tells you where to look. Check the passage to establish whether there is a contradiction.

![The first Gemini alternative and the original text awaiting an editor’s decision](../assets/screenshots/proposal.png)

![Unsaved preview with consequences and links to later scenes](../assets/screenshots/preview.png)

## 7. Accept and rescan

**Accept edited passage** creates a revision. **Rescan accepted revision** compares it with the original 100 references. Only episode 12 changed. This demonstration used an isolated copy, so the working manuscript kept its original wording.

![Saved decision and the rescan button](../assets/screenshots/accepted.png)

In **Revision comparison**, choose **The Six Month Bet** again. Event order stayed at 1.8%. Overall overlap rounded to 41.8% in both reports. A local change in who speaks first barely affected the whole-series result.

![Comparison of both versions against The Six Month Bet](../assets/screenshots/revision.png)

## 8. Start the next story

Open **New story**. The library now holds **101 titles and 1,118 parts**. One series with 50 episodes adds one searchable work. The next different submission searches 101 and becomes the 102nd title after its successful comparison. A rescan keeps the original reference set. A new search under the same title excludes that title.

![A fresh submission can search 101 works](../assets/screenshots/library.png)

The extra work lives in the local Vault alongside the 100 original titles. To repeat the demonstration elsewhere, use a manuscript you have permission to analyse. Scores vary with the input, catalogue, parser and installed models.

## 9. Read the original timeline

Return to the original report and open **Timeline → Characters in this draft**. Select **Juliana**. Her 490 recorded mentions include 352 speaker labels and 138 mentions in action passages. Check the cited lines to see what she actually does. Name frequency alone says little about a character’s motivation.

![Character mentions with the selected name and its source passages](../assets/screenshots/characters.png)

In **Engagement review**, each point represents an episode. Use **Review an episode** to compare the confrontation with the ending. Scores range from 0 to 100.

| Text signal | Episode 12 | Episode 50 | Series mean |
| --- | ---: | ---: | ---: |
| Curiosity | 95 | 95 | 93.3 |
| Suspense | 55 | 0 | 8.8 |
| Emotional intensity | 0 | 50 | 23.5 |

![Curiosity, suspense, emotional intensity and ending hooks across 50 episodes](../assets/screenshots/timeline.png)

Select episode 50 in **Inspect emotion cues** to read the sources for love and fear. In episode 12, the detector found no explicit emotion words. A performance could still convey tension through a gesture or a pause.

Under **How to interpret the scores**, next-event familiarity averages **7.3 across 20 supported episodes**. The other 30 lack enough evidence and are excluded from that mean. A dash means no score. Zero means the measure could be calculated.

![Coverage counts alongside the series scores](../assets/screenshots/coverage.png)

**Observed audience response** is empty for this report. To find out whether people keep watching, the editor would need actual viewing or reader observations. The text scores cannot measure retention, preference or biological responses.

## Demonstration transcript

### Compare a series

**1. Start here**<br>
Can a story sound familiar and still have a different plot? Let’s check a fifty-episode series.

**2. New story**<br>
In New story, check the library on the right. We have 100 stories ready to search.

**3. Choose a folder**<br>
Choose Folder, then click the browse button. Keep all the episodes together in one folder.

**4. Choose a folder**<br>
Select I Married a Broken Soldier. He Was a Duke. Confirm the folder to upload its files.

**5. Reading order**<br>
Here are the fifty files. Open Check reading order to see which episode comes first.

**6. Draft title**<br>
The folder name becomes the draft title. Click here if you want to change it.

**7. Format & language**<br>
Leave the format on Auto. For these episodes, choose English as the manuscript language.

**8. Comparison model**<br>
Open Comparison model. Automatic checks the models installed on this computer.

**9. Comparison model**<br>
To follow this run, choose manually, then select Multilingual MiniLM.

**10. Search scope**<br>
Our library includes several languages. This model can find similar scenes across languages.

**11. Search scope**<br>
Leave the filters empty. We’ll search every story and display the five closest matches.

**12. Analyse story**<br>
Click Analyse story. The app reads the episodes and compares them with the catalogue.

**13. Analysis in progress**<br>
I’ve shortened the wait here. The full comparison runs locally.

**14. Results**<br>
The report shows fifty draft parts and 100 stories searched. Twenty made the shortlist.

**15. Results**<br>
We compared ten in depth. Here are the five finalists, with the highest overlap first.

**16. Ranked references**<br>
The Forged Signature has the highest overall overlap. A similar scene alone can’t prove a repeated plot.

**17. Read the evidence**<br>
Open Inspect a reference. Let’s look at The Six Month Bet.

**18. Read the evidence**<br>
The scenes share some actions, but the evidence falls short of a repeated plot.

**19. Save the report**<br>
Click Download analysis JSON to keep the scores and the evidence.

**20. Your library**<br>
We started with a hundred stories. The next new draft will now search a hundred and one.

**21. Next step**<br>
Next, let’s see what happens when we change one decision.

### Review Gemini’s edits

**1. Episode 12**<br>
Juliana points at Gerald. Could changing that one gesture change the scene? Let’s ask Gemini.

**2. Saved comparison**<br>
Open Results. This is the same fifty-episode draft we compared with a hundred earlier stories.

**3. Recommendations**<br>
Choose Recommendations. We’re looking for a moment an editor might want to change.

**4. Reference story**<br>
Select The Six Month Bet. Neither story was flagged for a repeated plot.

**5. Read both passages**<br>
Here’s Juliana’s gesture in episode twelve. Read it alongside the suggested reference passage.

**6. What gets shared**<br>
In Gemini mode, this sends the two excerpts and action labels to Google. The rest of the series stays here.

**7. Ask Gemini**<br>
Click Write three edits for this match. Gemini will compare the scenes and suggest alternatives.

**8. Review offline**<br>
We can now review the saved answer offline. Gemini sees a shared premise only. Both scenes suggest confrontation, but the outcomes differ.

**9. Three suggestions**<br>
Open Alternative. Gemini returned three directions. Let’s look closely at the first one.

**10. Repair first**<br>
Look at the automatic checks. All three drafts need review. Here the suggested wording actually overlaps more.

**11. Read the proposed edit**<br>
Open the unverified suggestion. Gemini has Gerald point back. Read that after Juliana’s opening action. The sentence no longer fits.

**12. Make it fit**<br>
The editor keeps the original text. Keep the idea of Gerald responding, and let Juliana give him the floor.

**13. Edit the gesture**<br>
Replace just the highlighted phrase with, stepping aside to let Gerald speak first.

**14. Preview**<br>
Click Check proposed edit. This previews the change across all fifty episodes before you save it.

**15. Decision**<br>
Review the later scenes. Would Gerald speaking first change the next exchange? Keep the change only if the dialogue still works.

**16. Save the revision**<br>
Click Accept edited passage. The app saves a new revision and keeps the original.

**17. Rescan**<br>
Now choose Rescan accepted revision. We’ll compare the same fifty parts against the same hundred stories.

**18. Same conditions**<br>
We’ve shortened the wait here. The comparison keeps the original model and reference list.

**19. Same reference**<br>
Under Revision comparison, select The Six Month Bet again. Keep the reference fixed to make this a fair comparison.

**20. Read the change**<br>
Compare the two rows. A small change in who speaks first can matter to a writer even when the overall scores barely move.

**21. Next draft**<br>
Open New story. The series counts once, even with two versions. The library holds a hundred and one stories.

**22. Paste text**<br>
For a single scene, choose Paste text. Click inside the box and press Ctrl V.

**23. Next draft**<br>
Add a different title. The full library search now includes the Duke story.

**24. Ready to compare**<br>
When the new manuscript is ready, click Analyse story to repeat the process.

### Read the story signals

**1. Read the series**<br>
Juliana has fifty episodes to tell her story. Where does the tension actually build?

**2. Timeline**<br>
Open Timeline. We’ll use the original Duke submission so we can follow the same fifty episodes.

**3. Cast**<br>
Open Characters in this draft. Juliana, Alexander and Catherine appear frequently in the script.

**4. Check the evidence**<br>
Choose Juliana. The app groups capitalized speaker labels with the same name in the action lines.

**5. Follow a character**<br>
Check the source passage. A name appearing often can point you toward a lead character, but it can’t prove a motive.

**6. Engagement review**<br>
Now look at the engagement chart. Each point represents one episode. These scores describe the writing.

**7. Curiosity & suspense**<br>
The script leaves many questions open. A threat, a deadline, or something to lose gives a different signal.

**8. Predictability**<br>
Open the score guide. Next-event familiarity asks how often other stories take the same next step.

**9. Evidence coverage**<br>
Only twenty of fifty episodes had enough support for this measure. A blank is different from a zero.

**10. Choose an episode**<br>
Select episode twelve. This is the confrontation we reviewed with Gemini.

**11. Read the scores**<br>
Curiosity scores ninety-five. Suspense reaches fifty-five, well above the series average of about nine.

**12. Emotional cues**<br>
The detector found no explicit emotion words here. An actor could still make this scene feel intense.

**13. Compare the ending**<br>
Choose episode fifty. See how the balance changes as the story ends.

**14. Mixed emotions**<br>
Here the script contains both love and fear. The two cues can coexist in the same scene.

**15. Source passages**<br>
Open the emotion evidence for this episode. Read the words in context before changing the ending.

**16. Audience evidence**<br>
Scroll to Observed audience response. There are no reader observations for this draft.

**17. What to measure**<br>
To test an audience claim, collect real episode completions or ask readers to compare two endings.

**18. Editorial takeaway**<br>
Use the evidence to choose a scene, try an edit, and see what changes. The final call belongs to the writer.
