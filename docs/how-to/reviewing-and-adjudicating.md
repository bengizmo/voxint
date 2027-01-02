# Reviewing and adjudicating a run

*How to turn a finished pipeline run into a transcript you trust: name the
voices, then check and correct the words.*

Voxint listens to your recording and makes its best guesses about who spoke,
when, and what they said. This guide walks you through the editor, where you
have the final say: you confirm the matches Voxint is unsure about, rule on the
voices it could not match, and change any automatic match that is wrong.

Review has two parts, and both happen on one page, the **editor**:

- **Step 1, [Identify the voices](#workflow-a-identify-the-voices):** decide who
  each detected voice really is (or that they should be left out). This work
  lives in the speaker rail beside the transcript.
- **Step 2, [Verify and correct the transcript](#workflow-b-verify-and-correct-the-transcript):**
  read through the words, confirm the ones that are right, and fix the ones that
  are wrong.

You can switch between the two at any time. Settling the voices first means
every line shows the right name while you check the words. Checking the words is
recommended but optional: voice matches and your speaker rulings decide when a
recording stops showing as needing review.

New to Voxint? The bundled [guided tutorial](../onboarding.md#3-guided-tutorial)
walks this whole loop on a sample recording before you use your own audio, so it
is a good place to start. This guide is the fuller reference for the same work.

**Related how-to guides:** [Add media and manage
runs](add-media-and-manage-runs.md) · [Managing speakers and
exporting](managing-speakers-and-exporting.md) · [Settings and
troubleshooting](settings-and-troubleshooting.md). See also
[onboarding](../onboarding.md) and, when the number of voices surprises you,
[interpreting diarization](../interpreting-diarization.md).

---

## Before you start

You review a run **after it finishes processing**. Adjudication does not run
while transcription is still working. A run only reaches you once the pipeline
has produced its transcript and split it by voice.

Everything lives on your own machine. Open the console at
**`http://127.0.0.1:8080/`** and sign in with the username and password you set
during install (`VOXINT_USER`, default `admin`, and `VOXINT_PASSWORD`). Nothing
leaves your computer.

### 1. Open a recording from the Media page

Click **Media** in the sidebar. The Media page lists every recording you have
added, and its **REVIEW** column tells you where each one stands:

- A chip such as **2 voices need review** means processing finished and some
  voices are waiting for your ruling.
- **Reviewed** means every voice has a ruling or a strong voice match.
- Anything else shows the run's current state, for example a recording that is
  still being transcribed or one whose run failed.

To see only the recordings that are waiting for you, choose **Needs review** in
the status menu next to the search box. The list updates as soon as you pick it.

![The Media page filtered to Needs review: a table of recordings with name,
length, and a REVIEW column showing a "voices need review" chip on each
row.](../images/media-needs-review.png)

Each row ends with a link that opens the recording in the editor. It reads
**Review →** while the run is waiting on your speaker decisions, **Retry →**
when the last run failed, and **Open →** otherwise. The **Home** page also
counts your **recordings to review**, and its arrow brings you to the Media page
with **Needs review** already chosen. On the **Runs** page, a finished run that
still needs you has a **Review →** link that opens it in the editor.

> **Processing a recording again does not add more work.** Every page counts
> one run per recording: the newest one that finished. If you process a file a
> second time, the first run shows as **Older run** on the **Runs** page and
> its voices drop out of every count. A new run that is still working, or one
> that failed, replaces nothing, so the earlier transcript stays the one to
> review: the Media page then shows **Latest run failed** (or the run's state)
> next to the earlier run's count, and opening the recording shows that
> earlier run. Recordings in the trash are not counted either.

Opening the editor claims the run for this browser tab, so there is no separate
claiming step. A few related messages you may see:

- **Read-only view** with a **Claim for editing** button: the editor is showing
  the run without a claim. Press the button to start making changes.
- **Your claim expired or was taken over.** Everything you already saved is
  safe. If the edit box held text you had not saved, the message shows it in a
  box you can copy from, and the editor stays on that line until you press
  **re-claim to keep editing it**, which puts your text back in the edit box.
  With nothing unsaved, press **Re-claim to continue editing**.

A single line at the top of the editor names the recording, its length, its
size and the run's status. The rest of that line opens things on demand:

- **Notes** opens a box for your own notes on this run. It reads **Notes
  (added)** once the run has some. If your account can only read, **Notes**
  appears only when there are notes to read.
- **Other runs** appears when the recording has been processed more than once,
  and lists the others so you can open one.
- **Source** appears for a recording fetched from a web page, with its title,
  uploader and link.
- **Run details** opens the technical page where you can restart or archive a
  run.

Only one of these boxes is open at a time. Press Escape while you are in one, or
click anywhere else on the page, to close it.

---

## Workflow A: Identify the voices

The editor shows the speaker rail beside the transcript. Voxint separated the
recording into voices and calls each one **Voice 1**, **Voice 2** and so on
until you name it. Once a voice has a name, the transcript, the speaker timeline
and the merge panel all use that name. The
sentence at the top of the rail tells you how much work remains, for example "2
voices need you. 1 more voice speaks too little to identify. 3 matched
automatically." When you are done it reads "No voice needs you." If
matching never ran on the recording, or you had not added any people yet when
it ran, the sentence says that instead, so an empty result is never mistaken
for a clean one.

A voice needs you when it has no name and no ruling from you yet, and either a
line of the transcript shows it or Voxint could compare it with the people you
know. The rail's sentence, its **Needs you** heading and the line above the
transcript all count the same voices.

Above the transcript, a line such as "2 voices need you, in 5 lines" offers a
**Start reviewing** link. It jumps to the first line that shows one of those
voices and opens the speaker menu for that line. A voice with no line of its own
is reached through its card in the rail instead.

On a phone or other narrow screen, the editor shows one column with the rail
above the transcript, so the voice cards come before the lines. There,
**Start reviewing** takes you to the first card that needs you instead of a
line. To keep the lines close, the rail shows only that first card, then a
line such as "3 more voices need you." with two buttons: **Show all voices**
opens the other cards, the other groups and the merge panel, and **Go to the
lines** moves to the line you are on.

The rail puts voices into these groups:

- **Needs you** is open. These voices need your decision. A voice that speaks
  a line is always here, even when it has too little speech for Voxint to
  compare, because its line downloads as "Voice N" until you name it.
- **Name the voices** is open, and only shows when Voxint saved a voice by
  itself and that voice has no name yet. That happens on your first
  recordings, before you have named anyone. Each card has **Hear this voice**
  and a name box: type a name, or pick someone already on your list. Naming
  is optional, and these voices don't keep the recording in review. Until you
  name one, its lines and downloads say "Voice 3" or similar. After you name a
  voice, the next one's name box is ready. On a phone, where the rail sits
  below the transcript, a line under the editor controls says how many saved
  voices can be named, and **Name the voices** goes to the first one. Two
  voices that Voxint matched to the same saved voice share one card, since
  one name names both.
- **Too little speech to identify** is closed at first. It holds only voices
  that have no line of their own and too little speech to compare. You can
  still name them or rule on them here, but you don't have to. These voices
  don't keep a recording in review: Home, Media, Runs and the trash count the
  recording as reviewed once every other voice is settled.
- **Matched automatically** is closed while work remains. These voices are
  settled by a strong voice match or an automatic save, and already have a
  name.
- **Voices you settled** is also closed while work remains. It holds decisions
  you made during review.

When no voice still needs a ruling, **Matched automatically** and **Voices you
settled** open. You can open or close any group shown with a disclosure arrow.

![The speaker rail beside the transcript, with its summary sentence, an open
Needs you group, and disclosures for voices with too little speech, automatic
matches, and your rulings.](../images/review-workbench.png)

### Read a voice card

A card starts with the voice label and a pill such as **needs you** or **saved
automatically**. A card under **Too little speech to identify** says
**optional**. Its headline and reason explain what Voxint found:

- **Possibly Jordan** means the voice resembles a known person but needs your
  check. The reason reads **Not strong enough to confirm without your check.**
  Press **Confirm Jordan** if the match is right. Confirming assigns the existing
  speaker to this recording. It does not add another voice sample.
- A possible match can also say **Shown as Voice 6 here, the same voice as
  Voice 1 in interview.wav. Confirm if this is Jordan.** Voxint
  already saved the voice under a temporary name, but the possible match still
  needs your ruling. Its lines use this recording's own number, **Voice 6**
  (see [Name a saved voice](#name-a-saved-voice)).
- **Possibly an unnamed voice from interview.wav** means the closest match is a
  voice Voxint saved from another recording that nobody has named yet. Its
  button reads **Confirm this match**. **Why no match?** names it the same way.
- **Similar voices found** means two known speakers sound close. No candidate
  name or **Confirm** button is shown. Open **Why no name?** for the explanation,
  then listen and choose.
- **Who is this?** appears when Voxint has no useful candidate. The reason says
  why in plain words, for example **Not enough clear speech to match.** or
  **No known speakers to compare against.**

Below the reason, the card shows how many transcript lines the voice has and
its seconds of speech, for example "9 lines, 45s." If
the audio can be played from the timeline, **Hear this voice** jumps to the
first transcript line for that voice and plays it. Listen before you rule.

Sometimes a voice speaks but has no transcript line of its own. This happens on
short clips: the transcriber gave one line to a single speaker, but a second
voice talks during part of it. The card then says so, for example "This voice
talks from 0:00 to 0:03, inside Voice 1's line. Split the line to give it its
own text." **Hear this voice** plays just that stretch. **Split that line**
moves to the line, turns on split mode, and outlines the word where this voice
starts or stops, at the pause nearest that point. Click that word (or another one) to make the
cut, then give the new piece its speaker (see [Split a segment at a
word](#split-a-segment-at-a-word)). Nothing changes until you click a word.
A line can be split only once, so when the voice talks in the middle of a line, the
piece you cut off also keeps the words after it stops, and the card says so.
If you changed the words in that line, the card says it can't be split until
you undo your edit, and its button reads **Go to that line** (see [Split a
segment at a word](#split-a-segment-at-a-word)).

Once that piece has a speaker, the card says who it went to. If the voice talks
in more than one line, the card then moves on to its next turn, for example
"That is turn 2 of 3."

### Choosing a person in a picker

The pickers that name a voice or a line split choices into two groups:

- **In this recording** lists the people this transcript already shows. In
  the **Assign speaker** menu for a whole line, the menu that opens from a
  line's speaker name, and the menu on a piece of a split line, it lists one
  row per voice in this recording instead: the person the voice is, or the
  voice itself while it has no name, such as "Voice 2 (no name yet)". Someone
  you gave only a single line or piece to stays under **Named people** there.
- **Named people** lists everyone else on your roster that has a name.

Voices Voxint saved automatically from other recordings and that still have a
placeholder name such as "Voice 7" are left out, so a "Voice 2" in the list is
never confused with this recording's Voice 2. Type one's exact name to find it
anyway; it then appears under **Other recordings**. The **Assign speaker** picker under
the edit box numbers its first nine choices, in the order it lists them, and
the **1**–**9** keys pick by those numbers. Its **In this recording** group
follows the recording's voices in the order they first speak, so giving a
line to someone doesn't change the numbers. They change only when you rule on
a voice, and the menu shows the new numbers.

Open **Why this match?** (or **Why no match?** on a card with no candidate) for
the reason in plain words, for example "When this recording was processed,
Voxint knew only one person, Ada, and this voice didn't sound like them." The
sentence describes the check made when the recording was processed. People you
have added since were not part of it. When you name a voice, Voxint checks your
other recordings again, and then the sentence gives the time of that check
instead, for example "When Voxint last checked (10:07), it knew only one
person, Ada, and this voice didn't sound like them." A check from an earlier
day shows the date too, such as "31 Dec, 10:07", and one from an earlier year
adds the year. If a check fails, the card keeps the time of the last one that
worked. A voice you already ruled on is not checked again, so its card still
speaks of processing. Under it,
**Details** lists the raw scores for anyone who wants them: voice similarity,
the lead over the next closest person, and the agreement across this voice's
speech. These scores are never shown as percentages.

> **A voice match and a heard name are different evidence.** A voice match
> compares the sound with saved voice samples. The line **Heard name
> (unverified): "Alex".** reports a name spoken in the recording. Treat it as a
> lead and listen before assigning the voice.

### When a voice introduces itself

If a voice says its own name in one of its lines, such as "Hi, I'm Priya" or
"My name is Priya Sharma", its card quotes that line: **At 0:42 this voice
says: "Hi, I'm Priya, I run the lab."** Beside the quote are three buttons:

| Button | What it does |
|---|---|
| **It's Priya** | Names the voice Priya. It does exactly what typing "Priya" in the picker and choosing **Create "Priya"** does, including the check before renaming a saved voice (see [Name a saved voice](#name-a-saved-voice)), and the **Undo** note appears the same way. Nothing is named until you click. |
| **Play that line** | Plays the line the name was heard in, so you can check it first. |
| **Hide** | Hides the suggestion until you reload the page. The voice is not changed. |

Voxint only suggests a name from these introductions. A name said to someone
else ("Thanks, Priya") is not suggested, because it does not tell you which
voice is Priya. Nor is an introduction the speaker is repeating ("and she goes,
I'm Priya"), or "I'm" followed by a word that is usually not a name ("I'm
Calling", "I'm Married"). The rule reads words, not meaning, so it can still be
wrong: always check the quote, and play the line when in doubt. Some cases show
the quote with no **It's Priya** button:

- **Someone with that name is already on your list of people.** Two people can share a
  first name, so Voxint will not link this voice to them for you. If it is the
  same person, choose them in the picker below the quote.
- **The name belongs to a merged or archived person.** Restore them on the
  **Speakers** page first, or name the voice another way.
- **The voice sounds like someone else.** The card already offers **Confirm**
  for that person, and says so: "This voice sounds like Sam, but in this
  recording it says its name is Priya." Play the line before you choose.
- **The voice sounds like the person with that name.** The card says the name
  was heard too, and **Confirm** names them.

Suggestions appear only on voices that still need you or that Voxint saved
automatically under a placeholder name such as **Voice 7**, and only on recordings
Voxint detected as English. They read your own corrections of a line, or else
the words as first transcribed, never the text from LLM clean-up. A suggestion
disappears as soon as you edit, split or reassign its line. The **Speaker name
suggestions** switch in **Settings** turns them off.

### Rule on a voice

Use the actions on the card:

| Action | What it does |
|---|---|
| **Confirm Jordan** | Records your ruling that this voice is the suggested known person. It does not add a voice sample. |
| **Someone else…** or **Name this voice…** | This voice is a different person from your roster: a searchable speaker picker opens where you can type to filter by name, use arrow keys to navigate, and press Enter to select. Type a name that does not exist yet and choose **Create "[name]"** to add them to your roster on the fly; that keeps this voice as their sample. A note such as "Named Priya." confirms it, with **Undo** beside it. Press **Escape** to close the picker. |
| **Not a person** | This "voice" is background noise, music, a TV, or someone you do not want in the results. Leaves it out. |
| **Can't tell** | You genuinely cannot tell who this is. An honest ruling that settles the voice; you can change it later, or take it back with **Clear my ruling** (see [Clear a ruling](#clear-a-ruling)). |

Saving a voice as a new person keeps a voice sample of it. When Voxint has no
usable sample of a voice, the card says why before you type, for example
"Every turn of this voice is too short to take a voice sample from." Its
picker then reads **Choose who this is…** and offers only people already
named. If Voxint refuses a name for any other reason, the reason shows inside
that voice's card and the picker starts over, ready for another try. When you
name or rule a voice with the keyboard, focus moves to the next voice that
needs you, or to the line above the cards when none is left.

### Check automatic matches and earlier rulings

Open **Matched automatically** to see voices already shown as a known person.
A voice match has a **voice match** pill and reads **Shown as Jordan**, with the
reason **Matched by voice.** An automatically saved voice has a **saved
automatically** pill and reads **Shown as Voice 4**, this recording's own
number for it. Its reason is **Saved automatically so Voxint can recognise this
voice later. To name them, choose Change and type their name.** When the voice
was saved from another recording, the reason starts **Same voice as Voice 1 in
interview.wav**, naming the voice the way that recording numbers it. A voice
matched to a saved voice nobody has named yet reads the same way. The
**Speakers page** link takes you to the roster.

You don't need to go back through earlier recordings after you name someone.
Within a few minutes Voxint compares them with your updated speakers list.
Voices still waiting for you that clearly sound like the person you named show
up as **Matched by voice**. Nothing you ruled on changes, and a voice already
matched to someone keeps that person. A voice Voxint saved automatically can
gain a **Possibly** suggestion, which you confirm or not as usual. The voice
Voxint first saved as Voice 3 is not offered **Possibly Voice 3**, since that
would ask nothing. A recording you have open in the editor is matched again
too, and the editor picks up the change within a minute. With several people
reviewing (`VOXINT_MULTI_USER` on), a recording someone has open waits until
they close it. Recordings in the trash are left alone.

### Name a saved voice

A voice Voxint saved automatically has no name until you give it one. Inside a
recording it always reads by that recording's own number: a voice that is
**Voice 6** here reads **Voice 6** on its card, on its lines, in the merge list
and in every download, and the download menu counts it among the voices with no
name yet. When it was first saved from another recording, its card and its row
in the speaker pickers also say where, such as **Voice 6 · same voice as
Voice 1 in interview.wav**. If that recording is in the trash or deleted, they
say nothing more. If another row reads Voice 6 too, such as a person someone
named "Voice 6", that row adds **in your speakers list**, and so do the picker,
the merge preview and the message after you choose it. A voice's own card does
not offer the voice itself. When
what you type matches two such rows, Enter picks neither and the picker says
**Two voices are called Voice 6. Choose one.** Click the one you mean, or move
to it with the arrow keys and press Enter. Once you name it, the name shows
everywhere.

If no other recording uses the voice, naming it just saves the name, with
**Undo naming** on its card (see [Undo a ruling](#undo-a-ruling)).

The saved voice can already be linked to other recordings, so naming it here
renames it in all of them. Before anything
changes, Voxint asks you to check:

- The question lists the other recordings that use this voice (the first five,
  then how many more), with links you can open to check.
- It says that summaries and topic lists already made for these recordings
  will be marked out of date.
- It says how long you have to undo: one hour when other recordings are
  affected, five minutes otherwise.

Choose **Name it Priya everywhere** to go ahead, or **Cancel** to change
nothing. If something changed while the question was open, for example another
recording was linked to the voice, Voxint says so and shows the new list
instead of renaming. Check it and confirm again.

The new name shows in the linked transcripts and in exports made from now on.
Explore search results, saved quotes and their CSV files show it too, because
they name each voice the way its recording does now. Activity notes keep the
old name, because they record what was shown at the time.

In Explore and on the quote board, an auto-saved voice reads the way its
recording numbers it, such as **Voice 6**. When it was first saved from another
recording, **same voice as Voice 1 in interview.wav** follows: in Explore it
shows when you hover the name, and as text on a phone. In the CSV files, `speaker_name` is the name on screen
and the last column, `speaker_list_name`, is the name in your speakers list
("Voice 1"). One saved voice has the same name there in every recording, so
sorting or filtering on `speaker_list_name` usually groups a voice across
recordings. Check names that two people share, and lines that read two
voices, such as "Ada / Priya", where a search hit falls across a split line.

Renaming someone who already has a real name, from a line's speaker menu, needs
no check: it is an ordinary rename, with the same undo.

Names like "Voice 3" are kept for voices Voxint saved by itself. Voxint
refuses one you type anywhere you give a name: a voice's card, a line's
speaker menu, the merge panel, the **Speakers** page and the command line.

If you type a name that someone on your list already has, Voxint does not
create a second person with that name. It offers a **Choose Priya** button
instead, which assigns the voice to that person.

When a person on your list is called something like **Voice 2** and another
voice in the same recording also reads **Voice 2**, the person reads
**Voice 2 (saved voice)**: on its card, on its
lines in the transcript, and in every download. The voice that keeps the plain
**Voice 2** is the one this recording numbered itself. The mark only appears
while the two names match. Name either voice and it goes away. Your saved names
never change, so nothing needs undoing. Because the mark is added on screen, a
name you type can't end in **(saved voice)**: Voxint asks you to choose another,
and **Rename** always starts from the saved name without the mark.

Open **Voices you settled** to see rows with a **your ruling** pill. They read the
person's name with **Your ruling.**, **Left out** with **Your ruling: not a
person.**, or **Could not tell** with **Your ruling.**

Each row has **Change**. Press it to reveal the same actions with a **Reassign
to…** picker. Press **Hide** to close the actions again.

### Clear a ruling

**Change** also offers **Clear my ruling**. It takes back your rulings on that
voice and puts it back the way Voxint had it before you ruled:

- If Voxint saved the voice automatically, it goes back to that saved voice,
  under its name or its **Voice N** placeholder.
- Otherwise a strong voice match shows again. Without one, the voice goes back
  under **Needs you**.

Lines you gave to someone else one at a time keep that speaker. Downloads,
Explore and the Media and Runs counts all follow. Voxint asks before it clears,
because a clear has no **Undo**. To rule on the voice again, use its card as
before. Voxint may match it again on a later run, for example when its
recording is processed again, and save it automatically.

Some rulings can't be cleared this way. The button is then greyed out, with the
reason beside it:

- A ruling that saved the voice as a new person: clearing it would leave their
  voice sample behind. Use **Reassign to…** or **Not a person** instead.
- A ruling that came from merging voices. A merged voice changes only by
  undoing the merge or merging again, not by **Clear my ruling**.
- A ruling that came with renaming a person. Use **Reassign to…** or **Not a
  person** instead.

### Hear a voice before assigning (popover preview)

When the speaker menu is open (click a speaker name in the transcript, or press
`s`), **Hear this voice** plays the line you opened the menu on.

Below it, **Compare with a voice named in this recording** lists the people
from your speaker list who speak elsewhere in this recording, under a different
detected voice. Click a name to hear one of their lines, then compare it with
the voice you are assigning. Voxint picks a line you assigned yourself when
there is one, and prefers a line of a couple of seconds or more. The person the
line is currently assigned to is listed too when they speak elsewhere, so you
can check a doubtful match. People with no other line in this recording are not
listed.

Neither button moves your place in the transcript or closes the menu, and each
plays one line and then stops. Both appear only when audio playback is
available.

Someone you know from an earlier recording may have no line here yet. Open
**Compare with a voice from another recording** in the same menu and click
their name. Voxint plays a short clip, ten seconds at most, of a line you
assigned to that person yourself in another recording. A name appears there
only when such a line exists, so people Voxint matched on its own are not
listed, and neither are people whose only lines are in recordings you moved to
the trash. The list opens by itself when it is the only comparison on offer.

The clip pauses the recording you are reviewing, and pressing play on the
recording stops the clip. Your place in the transcript and any text you are
editing stay as they are. If the clip cannot be played, a short message under
the edit box says why, for example because the other recording's audio was
removed to free up space.

### Undo a ruling

After assigning a speaker, excluding a voice, or ruling "can't tell," an **undo
toast** appears at the bottom of the screen. Click **Undo** within five minutes
to reverse the ruling and restore the label to its previous state.

Changing the speaker of a single line (or of one piece of a split line) shows the
same toast. **Undo** takes that change back, so the line shows whatever it
showed before you changed it.

The undo window is enforced on the server: if the label or line was changed
again before you click Undo, the toast tells you so. Closing the toast, waiting
past the deadline, or making another ruling dismisses it.

Naming a saved voice shows the same toast, for example **Named Voice 7:
Priya here and in 2 other recordings.** Renaming a person reads **Renamed
Sam to Sam Lee.** The voice's card also keeps the undo, so it is still there
after you reload the page: **Undo naming, until 14:05 UTC** for a naming,
**Undo rename** for a rename. While it lasts, **Clear my ruling** on that card
points you to it. An undo of a name can be refused, and the toast or the card
says why:

- the voice was renamed again since;
- the new name has been used since, for example another voice was assigned to
  it or someone was merged into it;
- the voice was merged or archived since, or another voice now has the old
  name;
- Voxint has matched the voice in another recording since, one the rename did
  not list;
- the voice was changed again in this recording;
- the recording has been deleted;
- the time to undo has passed.

In each case, rename the person on the **Speakers** page to change the name
back. A naming you made in a recording is undone in that recording: while
the undo lasts, the person's **Speakers** page says **Named Voice 7: Priya**
and links **Undo it in** that recording.

After an undo, the note says what happened to the recording's summaries and
topic lists. Ones made before the rename are up to date again. Ones made again
under the new name are now out of date, so make them again if you need them.

### Merge suggestions

After you assign a speaker to a label, the editor checks whether other
unresolved labels have voices that match the same person. If it finds any, a
**merge suggestion toast** appears (stacked above the undo toast if both are
showing).

The toast names the suggested speaker and offers two choices:

- **Merge** opens a preview of the exact change (how many labels move), then
  confirms.
- **Dismiss** (the x button, or wait for it to expire) skips the suggestion.

The suggestion only appears for labels that have no human ruling and no grounded
match, so it will not override your earlier decisions.

### One person split across two labels ("same speaker")

Diarization sometimes splits **one** person into two voices: you'll see, say,
**Voice 1** and **Voice 4** that are clearly the same person.

Voxint looks for this itself. When a voice that still needs you sounds very
like another voice in the same recording, its card says "This sounds like
Voice 1, another voice in this recording", with **Hear Voice 1** to check.
If Voice 1 is already settled (a name, or a voice Voxint saved), **Same voice
as Voice 1** gives this voice to the same person in one click, and the toast
offers **Undo**. If neither voice is settled yet, the card points you to the
panel below so you can name them together, and so does a settled voice whose
person you have since archived. Voices with too little speech to match (by default, under
two clean turns or six seconds) are never compared. Voxint never merges voices
on its own: it only suggests.

To merge voices yourself, use the **Are two of these voices the same person?**
panel in the rail. It lists each voice
by the name the transcript shows, with its voice number when it has a name, for
example "Priya (Voice 1, 4 lines)":

1. **Tick** the voices that are the same person in this recording.
2. Under **Who are they?**, pick an existing speaker, or type a new name and
   choose **Create "[name]"**. To keep them as an unnamed voice, pick the
   **Voice N** Voxint saved automatically, listed under **In this
   recording** with "keeps this voice unnamed".
3. Press **Preview merge…** to see the **exact change** Voxint will make
   before anything happens: how many lines change speaker, and how many
   passages inside other lines do, for example "2 lines and 1 passage inside
   a line change speaker". A passage is a stretch of a ticked voice's words
   inside someone else's line; the downloads print those words under the new
   speaker. A line that already shows that person is not counted, and neither
   is a line or piece you gave its own speaker. A new name needs a voice
   sample from at least one of the ticked voices. If none has one, the
   preview says so in the panel; choose someone already named instead.
4. Press **Confirm merge**, or **Keep as Voice N** when you picked a saved
   unnamed voice.

A voice Voxint did not save can't be kept unnamed yet. When the recording
has no saved unnamed voice to offer, the panel says so until you pick
someone: type a name for the person, or choose someone already named.

When you type a new name and one of the ticked voices is a **Voice N** that
Voxint saved automatically, the merge renames that voice instead of adding a
second person with the same voice. The preview says so before anything
changes. If that voice is also in other recordings, the preview lists them,
because the new name reaches them too, and the button reads **Rename Voice N
everywhere and merge**. If two or more of the ticked voices were saved
automatically, Voxint asks you to name one of them first, then merge.

The toast after a merge offers one **Undo** for all of it, including the
rename. You have five minutes, or one hour when the rename reached other
recordings. The undo is refused if the name has been changed or used since.

This is **run-local**: it records one ruling per label within *this* recording.
It does **not** merge identities across your whole roster; that stays a
deliberate action on the [Speakers page](managing-speakers-and-exporting.md),
and the preview points you there if two of the ticked labels are already
different roster people. Nothing here is destructive; you can re-rule any label
afterward.

> **Seeing fewer or more voices than you heard?** That's often correct behavior
> being misread: a quiet interjection, crosstalk, or a very short clip. See
> [interpreting diarization](../interpreting-diarization.md) before you assume
> it's wrong.

---

## Workflow B: Verify and correct the transcript

The transcript sits beside the speaker rail on the same page. This is where you
read the words, mark the right ones as checked, and fix the wrong ones. It works
as a steady loop: **read a line, confirm it, move to the next.**

A counter at the top keeps score, for example **"7 of 32 lines verified · 25
left"**. When every line is checked it reads "You have checked every line.", and
two buttons appear: **Download transcript** and **Back to the library**. If a
line still shows a voice with no name, it reads "All lines checked. 1 voice
still has no name." instead, and a **Go to Voice 3** button (named for that
voice) comes first. It takes you to the voice's card in the rail, so you can
name it before you download; otherwise that line downloads as "Voice 3". A
voice Voxint saved on its own, such as "Voice 4", still has no name. Only a
voice whose saved name you already changed on **Speakers**, but that still
waits for your check, makes the counter say it "still needs you". A voice whose
lines you all gave to someone else does not hold up the finish, since no line
or download shows it, though its card stays under **Needs you** until you rule
on it.

![The editor with auto-advance on: a counter reading "0 of 10 lines verified", the
Auto-advance, Split and Shortcuts buttons, a line counting the voices that
need you with a Start reviewing link, an edit box for the current line with
Verify & next, Save edit, Skip and Replay, a colored per-speaker waveform strip
under the audio player, and the transcript lines
below.](../images/transcript-review.png)

### Auto-advance

While any line is still unchecked, the editor opens with **Auto-advance: on**,
which runs the loop for you: verifying a line takes you to the next unchecked
line and plays it. Press the button (or `w`) to switch to **Auto-advance: off**
when you would rather move around freely. **Verify** then marks the current line
and stays on it. Press it again to turn the loop back on. Hold the pointer over
the button for a reminder of what it does.

### The verify-and-advance loop

The editor starts on the first line that hasn't been checked yet. Its words sit
in the edit box above the transcript. For each line:

- Listen to it. A line plays when you move to it, and **Replay** plays it again.
- If the words are right, press **Verify & next**. Voxint marks the line checked
  and takes you to the next unchecked line.
- If the words are wrong, fix them first (below), then verify.
- **Skip** leaves a line for later and moves to the next unchecked one.

You can drive this entirely with the keyboard (see [Keyboard
shortcuts](#keyboard-shortcuts)) or entirely with the on-screen buttons,
whichever you prefer.

### Lines the model was unsure about

Some lines carry a small dashed **"uncertain"** chip. The transcriber reported
**low confidence** on that line, so the chip points you at the parts most worth
a listen and you don't have to re-read everything. Uncertain lines are often
correct: the chip is a nudge to check, and Voxint never puts a percentage on it.
(Older runs made before this feature simply won't show the chip.)

### Parts where speech may be missing

When a recording is transcribed with a vocabulary (your custom vocabulary or a domain
pack's words), the transcription model sometimes skips speech: it can return
only the end of a sentence, or almost nothing, for a stretch of the recording.
Voxint checks each part of the recording it transcribed and compares how much
text came back with how much speech it detected there.

A line that overlaps a part with too little text shows a note under it:
**"Possible missed speech. An automatic check found less transcript than the
detected speech in this part of the recording. Listen to check; this may be a
false alarm."** Press **Listen from** in the note to play that part from its
start. The part often starts before the line does, because the skipped speech
is usually what comes just before it. A part can cover several lines: the first
one carries the full note, and the others show just **Possible missed speech**
and the same button. If the check flagged a part that no line covers (the model
returned nothing there), the note appears on its own above the transcript. If
you hear words that are missing, type them into the line (see [Fix a line's
words](#fix-a-lines-words) below).

The run's page shows how many parts were flagged in its **Summary**, and lists
their times under **Technical details**.

> **Good to know:** the check never changes the transcript or your exports. It
> runs only on recordings transcribed with a vocabulary, and it can miss some
> skipped speech, so no note does not guarantee that nothing is missing.

### Fix a line's words

Click any line in the transcript to make it the current line. Its words appear
in the **edit box**. Correct the text and press **Save edit** (or **Ctrl+Enter**,
**⌘+Enter** on a Mac). A few things to know:

- Voxint keeps your correction **beside** the original; it never overwrites what
  the model actually heard. Exports show your corrected wording by default, and
  the model's exact words stay available under **Other text variants** in the
  **Download transcript** menu.
- **Editing a line clears its "verified" mark**: corrected words should be
  re-checked, so the line rejoins the loop for a fresh confirm.
- Saving an empty box, or the model's original wording, removes your
  correction.
- **Unsaved-edit warning:** if you have unsaved text in the box and try to
  verify, split, or move to another line (clicking a line or the waveform, a
  navigation key, or a jump from the outline or a note), Voxint warns you once
  rather than silently throwing the edit away. Save it (Ctrl/⌘+Enter), or
  verify, split or move to another line again to discard it. A click on another line or the
  waveform still plays it, so you can listen around the line you are editing.

### Corrections your domain pack made

If you run with a [domain pack](../domain-packs.md) that declares corrections, some
lines are fixed **automatically** before you ever see them: a recurring
mishearing turned into the right spelling every time. When that happened on the
current line, an **auto-corrected** marker appears next to it, with the number
of changes, kept separate from the **edited** badge, which means a change *you*
made. Press the marker to see what changed ("Changed "everyone" to "everybody"",
or "Removed "um"" for a rule that deletes a word) and the name of the rule that
did it.

![The current line carrying an "auto-corrected" marker, expanded to show
what changed and the rule that did it.](../images/correction-provenance.png)

- **Compare against the original.** Open the **Download transcript** menu, then
  **Read on screen**. The reading view has a tab for each version of the text:
  **As transcribed** is the exact words the model first heard, and **With your
  edits** is the automatic corrections plus your edits.
- **Your edit wins.** The moment you save your own wording for a line, the
  "auto-corrected" marker goes away; from then on the line shows *your*
  text, not the pack's automatic edit.
- **A corrected line can't be split.** Splitting a line at a word (below) is turned
  off once a correction has fired on it; Voxint tells you why rather than offering a
  cut that wouldn't work.

The editor only lists rules that fired. A rule that never matched anything in
the recording leaves no trace in the console. If a rule you expected never shows
up, the recording may not contain the term, or the term was broken across a
pause. For terms that get broken across pauses, add them to the pack's
**vocabulary** (which nudges the transcriber up front) instead of relying on a
correction after the fact.

### The waveform strip

Under the audio player sits a compact **waveform**, a colored strip where each
band is tinted for the speaker who was talking, using the same colors as the
transcript. It's a map of who spoke when. **Click anywhere on the strip to jump**
to that moment and select the matching line (overlapping speech is marked, and
stretches that were spoken but not transcribed still show up, so the picture
stays honest). If you click a spot with no transcript there, whether a silent
gap or speech that was never transcribed, the strip says so instead of doing
nothing. A marker tracks playback and shows which line is current.

You can also **click and drag** across the strip to select a time range. The
selected region gets an accent-colored overlay, and a **Play selection** button
appears below the strip for bounded playback (audio plays the selected range and
stops). A time display shows the start, end, and duration. Click **Clear** or
press **Escape** to dismiss the selection. A plain click (no drag) still seeks
as before and clears any prior selection.

### Split a segment at a word

Sometimes one transcript segment actually contains **two speakers**: the
diarizer drew the boundary in the wrong place. You can cut it at the right word:

1. Press **Split** to turn on split mode. The editor confirms with "Split mode
   on", and the button changes to **Exit split mode**.
2. The current line's words become clickable. **Click the word where the new
   speaker starts**, and Voxint cuts the segment just before it.

The two pieces then stand on their own. Each piece goes to the voice that
speaks most of its words, so the second speaker usually shows on their piece
straight away, with their name and colour, in the speakers panel's line counts
and everywhere else. If a piece is still wrong, give it the correct speaker
(below). A speaker you chose for the whole line before you split it stays on
every piece until you choose one for a piece. Splitting clears the line's "verified" mark, because its
speakers changed and need a fresh listen.

- **Checking a split line.** The review loop stops on each piece. On an earlier
  piece the main button reads **Next piece**; it moves on without marking
  anything. On the last piece it reads **Verify this line (all pieces)**, which
  marks the whole line verified. The counter still counts the line once.
- **Undo a split.** Right after a split, a note with **Undo** appears in the
  corner. Later, use **Join back into one line** under the edit box on either
  piece. Joining puts the original line back with its text and speaker, and any
  speaker you gave a piece goes back to following the line. If the join moves any
  words to a different speaker, the line's verified mark is cleared, so the
  line comes back for a fresh listen. If you change a
  piece after the note appears, its **Undo** no longer works; join the line
  from the edit box instead. If someone changed the line in another tab,
  Voxint refuses the join and reloads the line so you can try again.
- **Undo a join.** After **Join back into one line**, a note with **Undo**
  appears in the corner for five minutes. If a piece had a speaker of its own,
  the note says which speaker the joined line keeps, for example "Joined the
  line. It keeps Alice; Bob's piece now reads as Alice." **Undo** splits the
  line again at the same word and gives each piece back its own speaker, and
  the line's verified mark goes back to what it was before the join. Undo is
  refused once you change the joined line's speaker, edit its words, split or
  join it again, or mark a clean-up word across the old cut. A line whose
  words were edited before the join offers no Undo, since an edited line
  can't be split. If the join went through but the page lost the reply (for
  example, the connection dropped), the retry shows the joined line without
  an Undo; split the line again by hand if you need the pieces back.
- **Giving a piece to a voice with no name yet.** A piece can only go to a
  named person, so choosing "Voice 2 (no name yet)" in the piece's menu asks
  you to name it first: type the name in the box that reads "Name Voice 2 to
  give it this piece", then press **Name and give this piece**. Voxint names
  the voice the same way the voice card's name box does, then gives it the
  piece. These are two changes. The **Undo** note that stays on screen is the
  piece's: it puts back the speaker the piece had before, and the voice keeps
  its new name. To change the name, rename the voice from its card. A voice
  Voxint has no voice sample of can't be saved as a new person, so it isn't
  listed. If naming still fails for that reason, Voxint says why; choose
  someone already named for the piece instead. If the name you type belongs to
  someone already, the box closes so you can choose that person in the menu.
  The whole line's **Assign speaker** menu and the menu on a line's speaker
  name work the same way, with "Name Voice 2 to give it this line".
- **Fixing the words of a split line.** A piece's words can't be edited. Join
  the line back into one line, edit it, then split it again.
- **A line you edited can't be split.** Split cuts a line at the words as they
  were first heard, because those are the words Voxint has timings for. If you
  changed a line's words, split mode says so and offers **Undo my edit so I can
  split**. That puts back the words as first heard, and your changes to the line
  are lost. If you had checked the line, its check mark goes too, since the
  words you checked are gone; check it again after you split. Your edit can't
  be carried over to the pieces, and a piece's words can't be edited.
- **A split line whose text changed later.** If Voxint rewrites a line's text
  after you split it (for example when a recording is processed again), it can't
  show the pieces any more and shows the whole line instead. The editor says so
  and offers **Join back into one line**, after which you can edit the line.
- **Clean-up marks and highlights** stay where they were through a split and a
  join.

A few honest limits: a line can only be split when its words line up cleanly
with what was transcribed (Voxint tells you plainly when one can't be split),
and a line can be split into two pieces, not more, in this release. To cut it
at a different word, join it back into one line first.
The guided tutorial's sample clip has no word timings, so Split and Clean up
only work on your own recordings.

### Keep a filler word, or leave out a word (clean-up mode)

When you download a reading copy with filler words removed (the **Remove filler
words** switch in the download menu, or the link of the same name in the
reading view), Voxint leaves out words such as `um` and `uh`. Sometimes one of those words matters: a
hesitation that shows someone was unsure, for example. Other times you want to
drop a stray word the filler list does not cover. Clean-up mode lets you decide
word by word.

In the transcript, words that filler removal would leave out are **underlined**.
They stay in every download unless you turn on **Remove filler words**.
A filler you chose to keep shows in **bold** with an accent line under it, and a
word you chose to leave out is **struck through**. The words themselves never
change: the saved transcript stays exactly as it is.

1. Click the line you want to work on, then press **Clean up** (or `c`). The line's
   words become buttons, and a bar above the transcript says what **Keep** and
   **Omit** do and lists the keys. On a phone or tablet, tap a word, then tap
   **Keep** or **Omit**.
2. Move between words with **Tab** or the **left and right arrow keys**, or click
   a word.
3. Press `f` to **keep** a filler word that is underlined. Press `f` again to undo
   the keep. Only a word the filler list removes can be kept. On a word you
   left out (struck through), `f` keeps it in instead: a filler word is marked
   kept, and any other word simply loses its Omit.
4. Press `o` to **leave out** any word. Press `o` again to bring it back.
5. Press **Escape** (or **Done**) to leave clean-up mode.

Every choice saves at once. An **Undo** button appears for a short while after
each one, and the bar's **Keep**, **Omit** and **Clear** buttons do the same as
the keys for mouse users. Moving to another line (`j`, `k`, or a click) keeps you
in clean-up mode on the new line.

Words you leave out are left out of every reviewed download in the
**Download transcript** menu, in the editor and in the reading view: the
reading copies, the timed transcript, the subtitles and the data file. The
menu says how many, for example "Reviewed downloads leave out 1 word you
marked." Nothing else changes: filler words you did not mark stay in those
files unless you turn on **Remove filler words**. The **Other text variants**
downloads (enhanced and raw) keep every word. The reading view's corrected tab
always leaves out the words you marked (its enhanced and raw tabs show every
word); with **Remove filler words** on, it also leaves out
the filler list's words, except the fillers you chose to keep.

> ⚠️ **Leaving out a word is not redaction.** The word is still in the saved
> transcript, in the audio, in the other text versions and in every download
> made without filler removal. Do not rely on it to hide something sensitive.

A few honest limits:

- **The line's words must match the recording.** Voxint knows where each word
  sits by its recorded timing. If the text of a line was changed (by you, or by
  a [domain pack](../domain-packs.md) correction), clean-up mode may explain that
  the line can't be marked. Filler words on such a line are still removed from
  reading copies; they just aren't underlined in the editor.
- **Editing a line clears its marks** when the new words no longer match the
  old ones. The editor tells you how many were cleared, for example "1 clean-up
  mark was cleared because the text changed."
- **You can't split inside a marked word.** Clear the mark first, then split.
- **A mark that no longer fits** shows a short note on its line with a
  **Clear** button. The editor's downloads keep that word and still leave out
  the words whose marks fit, and the download menu says so: "1 word you marked
  no longer matches its line, so it is left in." To leave it out, press
  **Clear** on that line, then mark the word again. Until you clear the mark, a reading copy with filler words removed
  can't be made for that text version, and Voxint says which lines to fix.

### Reassign a segment (or half of one) to another speaker

You can hand any line to the right person without leaving the transcript. The
pickers are searchable: type to filter by name, use arrow keys to navigate, and
press Enter to select. If you need a new speaker, type their name and choose
**Create "[name]"** to add them to the roster on the fly.

- **A whole segment:** use the **Assign speaker** picker under the edit box, or
  press a number key **1–9** to give the current line to that numbered choice
  in the picker. The picker shows each choice's number, and a number keeps
  its choice for the whole session. A voice with no name yet asks for its
  name first. A voice you ruled out keeps its number as a greyed row, such as
  "Voice 2, can't tell", and its key only says why it does nothing. Press **0** to reset the line to its **detected** speaker
  (undo your override). Clicking the speaker name on a line (or pressing `s`)
  opens the same choice as a menu next to the line. Typing a name nobody has
  yet in that menu names the whole voice, not only the line. For a voice with
  no name yet, **Just this line** shows the row as **Name this voice “Priya”
  on all 6 lines**. For a voice that already has a name, switch to **All lines
  with this voice** first.
- **A piece of a split line:** after you split a line, **each piece gets its
  own speaker picker** in the transcript. Until you choose, each piece goes to
  whoever spoke its words, and the picker reads "Automatic, from who spoke each
  word:" with those speakers' names. If you assigned a speaker to the whole line
  before splitting it, the picker reads "Same as the line:" and that speaker
  instead. Choose the speaker for each piece on its own, or pick **Automatic,
  from who spoke each word** (or **Follow the line's speaker**) to send it back.

Reassigning changes *attribution only* (it never rewrites the words), and it
flows through to your exports.

---

## Keyboard shortcuts

The editor is built to run from the keyboard. Press **?** at any time, or click
the **Shortcuts** button (it shows the `?` accelerator), for the same
cheat-sheet built into the console.

![The keyboard-shortcuts cheat-sheet: a dialog titled "Keyboard shortcuts"
listing each key with a plain-language description, and a note that Space and
the arrow keys stay with the audio player.](../images/keyboard-shortcuts.png)

| Key | Action |
|---|---|
| **v** | Verify this line (and, with auto-advance on, go to the next unchecked one) |
| **n** | Skip to the next unchecked line |
| **p** | Replay the current line |
| **e** | Edit the current line's text |
| **j** / **k** | Move to the next or previous line and play it |
| **1**–**9** | Assign this line to the 1st–9th speaker on your roster |
| **s** / **@** | Open the speaker menu for this line |
| **0** | Reset this line to its detected speaker |
| **=** | Assign this line to the previous line's speaker |
| **h** | Highlight the transcript text you have selected |
| **d** | Open the **Download transcript** menu |
| **w** | Turn auto-advance on or off |
| **c** | Turn clean-up mode on or off for the current line |
| **f** | In clean-up mode, keep (or stop keeping) the filler word you have moved to |
| **o** | In clean-up mode, leave out (or bring back) the word you have moved to |
| **Escape** | Leave clean-up mode |
| **?** | Show the cheat-sheet |
| **Ctrl/⌘+Enter** | Save an edit (while typing in the edit box) |

A few deliberate rules:

- **Shortcuts never fire while you're typing** in a text box or menu, so `v`
  types a "v" in the edit box instead of verifying.
- **Space** plays or pauses once you click the audio player's **Play** button,
  and the **arrow keys** move through the audio once you click its position
  bar. In clean-up mode, **←** and **→** move between words.
- **On a phone or tablet** the key hints on the buttons are hidden, since there
  is no keyboard to press them on. The buttons work the same.
- **Every shortcut also has a visible, clickable control** on the page; the
  keyboard is a shortcut, never the only way in. The digit keys mirror the
  on-screen **Assign speaker** picker; `1`–`9` do nothing on a run that has no
  speakers yet, and the cheat-sheet says so.

---

## Finishing a run

A recording drops out of the **Needs review** filter on the Media page once
every voice has your ruling or a strong voice match. A voice with very little
speech still needs a ruling; **Not a person** and **Can't tell** both settle it.
If you settled a voice by mistake, **Clear my ruling** under **Change** puts it
back the way Voxint had it (see [Clear a ruling](#clear-a-ruling)).
Its **REVIEW** chip then reads **Reviewed**. Checking the words in Step 2 is how
you get a transcript you can fully trust, but it does not affect this chip: a
recording can show as reviewed with some lines still unchecked. To keep checking
or to export it later, open it again from the Media page.

Now read or export it. The **Download transcript** menu in the editor offers
plain text, Markdown, subtitles (SubRip / WebVTT), JSON, and RTTM, with your
corrections and speaker names baked in. The same menu has a **Read on screen**
link that opens a clean reading view of the transcript, no download needed. See
[Managing speakers and exporting](managing-speakers-and-exporting.md) for the
formats, the reading view, and when to use each.

## Related guides

- [Add media & manage runs](add-media-and-manage-runs.md)
- [Manage speakers & export](managing-speakers-and-exporting.md)
- [Settings & troubleshooting](settings-and-troubleshooting.md)
- [Setup](../setup.md): install Voxint on your OS and hardware.
- [First-run walkthrough](../onboarding.md): the setup wizard and guided tutorial.
