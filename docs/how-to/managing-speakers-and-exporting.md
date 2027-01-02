# Managing speakers and exporting transcripts

*How to keep your speaker roster tidy and download a finished transcript in the
format you need.*

This guide covers two everyday tasks: keeping your **speaker roster** tidy, and
**reading or downloading a finished transcript** in the format you need.

Voxint runs on your own machine. Open the console at
[http://127.0.0.1:8080/](http://127.0.0.1:8080/) and sign in with the username
and password you set during setup.

## The speaker roster is Voxint's memory of who's who

Every time you tell Voxint "this voice is Maria Chen," it remembers her voice.
The next recording you process, Voxint listens for that same voice and suggests
"this might be Maria Chen" for you to confirm. The more voices you enroll, the
more work Voxint can do for you up front.

Two things to understand from the start:

- **The roster grows as you use it.** It starts empty. It fills up as you enroll
  voices from your recordings. Matching is done by voice, using the sound of the
  speech itself, not by name.
- **Your rulings are permanent history.** When you confirm who a speaker is on a
  past recording, that decision is kept for good. Nothing you do on the roster
  later (renaming, merging, archiving) rewrites the decisions you already made
  on finished recordings.

## The roster

Open **Speakers** in the sidebar (or go to
[http://127.0.0.1:8080/speakers](http://127.0.0.1:8080/speakers)). The roster
is a table showing each speaker's initials badge, name, status, file count,
minutes of speech, voice match strength, and when they were last heard. The
status uses the editor's words: **Verified** once you have confirmed the person
in a recording, **Matched automatically** when Voxint gave them lines by voice
match alone (the editor's **Matched automatically** group), **Needs review** for
a voice Voxint saved by itself, and **Not heard yet** for a person with no lines
in any current recording. Speakers you have not confirmed yet come first,
in two groups: **Saved voices waiting for a name** holds the voices Voxint saved
on its own that are still called **Voice 1**, **Voice 2** and so on, each listed
once however many recordings it is in, and **Named, not yet confirmed** holds
voices that have a name but no ruling from you yet (the tutorial's speaker, for
example). Speakers you have confirmed during review are under **Known
speakers**. Each heading counts the cards under it.

The **voices without a name** figure on Home counts something different. It
adds up, recording by recording, the voices still waiting for you in each
recording that needs review, including voices Voxint never saved. One unnamed
person heard in three recordings counts three times on Home and once here, so
the two numbers rarely match.

A "Voice N" heard only on recordings in the trash
is hidden with the unused voices until you restore the recording. Moving a
recording to the trash never undoes a confirmation: a person you confirmed
stays under **Known speakers**, and their file count and minutes still include
it.

An amber TO DO strip at the top names up to five voices to check first: the
unconfirmed voices that speak for 5 minutes or more, and the ones Voxint saved
by itself. Every unconfirmed voice,
including the quieter ones, is in the groups below.

The heading's **verified by you** count only includes speakers you confirmed
during review. When Voxint saves a new voice by itself, the **Home** page lists
it as **Voice saved automatically**, with where it was saved, such as
**Voice 2 in design-meeting-part1.wav** (or **Unnamed voice** once that
recording is in the trash or deleted). A speaker someone added by name is
listed as **Speaker added**, with the name they were added with. Once a voice
or speaker gets a new name, the row adds it: **Voice 2 in
design-meeting-part1.wav, now Anna**. Neither counts as verified. If two or more
speakers look like they might be the same person (high voice-match similarity),
a **Possible duplicates** card appears below the TO DO strip, prompting you to
review and merge them if appropriate.

![The speaker roster: a table of enrolled speakers with initials badges, status
chips, and voice match percentages.](../images/speakers.png)

Some temporary voices end up with nothing to show: a **Voice 4** that Voxint saved
from a recording you later ran again, for example, where the new run no longer
uses it. The roster hides these **unused voices** (saved by Voxint itself, still
on a temporary name, and in no current recording) so they don't crowd the page,
and says how many it hid. A speaker you added yourself always shows, whatever
its name, unless it is still called "Voice N" and every recording it is heard
on is in the trash. Click **Show unused voices** to see them. If a hidden voice sounds like
another speaker, the to-do strip still lists the pair and marks the hidden one. Nothing is deleted: a hidden voice still matches
future recordings, and you can name, merge or archive it like any other.

Click **Open** on any row to see the speaker's detail page, which shows stat
tiles (recordings, speaking time, segments, match strength, first and last
heard), a profile panel, and a heard-in table listing every recording the
speaker appears in.

Here is what you can do from these pages.

### Rename a speaker

On a person's page, open **Rename**, type the corrected name and click
**Rename**. Use this to fix a typo, or to replace a placeholder like
"Interviewer" with a real name once you know it. Renaming only changes the
name; it does not disturb any recording's decisions.

Renaming a voice Voxint saved automatically (a **Voice 4**) first shows a page
listing the other recordings that use it, because the new name applies to all
of them. Choose **Rename it to Priya everywhere** to go ahead.

After a rename, the person's page shows **Undo** until the time to undo runs
out: one hour for a saved voice that other recordings use, five minutes
otherwise. An undo is refused if the name has been changed or used since, or if
the recording it was made in has been deleted; the page then says why. After an
undo, the page also says how many summaries and topic lists are up to date
again, and how many were made again under the new name and are now out of date. Renames made while reviewing a recording are undone from
that recording's undo note instead.

> If you work from a terminal, `voxint speakers name <run-id> "Voice 3" "Sam Ortiz"`
> names a voice in one recording without opening the console. See
> [Naming a voice from the command line](../operations.md#naming-a-voice-from-the-command-line).

### Merge duplicates

Sometimes the same person gets enrolled twice under two different names, for
example "Maria" on one recording and "Maria Chen" on another. Merging joins
them back into one speaker.

Open the duplicate's page from the speakers list and click **Merge**. Under
**Merge into**, choose the speaker to keep, then click **Merge** and confirm.
The duplicate's recordings and voice samples move to the speaker you kept, and
the duplicate leaves your speakers list. The speaker you kept keeps their name,
and where both had the same profile detail, such as a bio, theirs wins. Voices
Voxint saved by itself that nobody has named yet are listed apart, under
**Saved automatically, no name yet**, so merge one of those into the named
person, not the other way round; the confirm warns you if you pick one for a
named person. You land on the kept speaker's page with a note saying what
moved. Merge **cannot be undone**, so listen to both first.

When two voices sound alike and only one has a name, the **sound alike** list
at the top of the Speakers page shows a **merge…** link beside the pair. It
opens the unnamed voice's page with the named person already chosen.

Merging does not rewrite the decisions on any past recording. Those
recordings now show the speaker you kept wherever they showed the duplicate.

### Archive a mistake (kept as history, not destroyed)

If you enrolled a speaker by accident, or a speaker you no longer want Voxint to
match against, click **Archive** and confirm. An archived speaker:

- leaves speaker matching, so Voxint stops suggesting them on new recordings,
- has its machine proposals removed,
- but is **kept**, not deleted; you can restore it later.

Archiving is reversible and non-destructive. It is the safe way to clear a
mistake without losing anything.

### Restore an archived speaker

Archived and merged speakers move into a **Former speakers** section at the
bottom of the page. For an archived speaker, click **Restore** to bring it back
into active matching. (A merged speaker is listed there for the record but is not
restored individually; its voice samples now live with the speaker you merged it
into.)

### Delete a speaker nothing uses

Archive keeps a speaker. To remove one for good, open the speaker's page, click
**...** and choose **Delete speaker**. This works for an active or an archived
speaker, but only when no recording uses them. That happens when you added a
speaker by hand and never used them, or when every recording they were in has
been emptied from the trash.

The confirm lists what is deleted with the speaker: their name changes
(naming a saved voice counts as one), voice samples, profile details (bio,
affiliation, link), notes and past web research attempts. If you merged other
speakers into this one, they are deleted with it, and the confirm names them. Deleting cannot be undone. Backups you already made keep their
copies.

**Delete speaker** is greyed out, with the reason under it, when:

- a recording names the speaker (archive them instead), or a recording in the
  trash does (empty the trash first),
- Voxint's voice matching on a recording still points at the speaker, even as
  a near miss (archive them instead, or empty those recordings from the trash),
- web research found anything about them, or a research job is still running,
- a speaker merged into them is still used in one of these ways (the reason
  names that speaker),
- they were merged into another speaker (delete that speaker instead).

### Remove a bad voice sample

Open a speaker's page and find **Voice samples**. It lists each sample Voxint
holds for them, with the recording it came from, the date it was saved, and
whether it is used for matching now. A sample that isn't used says why, for
example because its recording is in the trash. If one sample was captured from
the wrong voice, click **Remove** next to it and confirm. Voxint stops using
it. The voice matches Voxint found for that person in your recordings are
cleared and worked out again from the samples left. A voice already linked to
them in a recording stays linked; to change it, open that recording and choose
someone else for the voice. Your own choices stay as they are.

You often don't need to: when you reassign a line's voice to someone else, or
mark it as not a person, the sample taken from that voice stops counting toward
the old speaker straight away, and undoing your change brings it back. Samples
from recordings in the trash don't count either, until you restore them. It
works the other way too: when you assign a voice to someone you already have,
or confirm a suggested name, that recording's sample joins their voiceprint, so
Voxint recognises the voice next time.

One caution the confirm will show you: if you remove the **last** sample that
is used for matching, Voxint has nothing left to match that person by, so it
can't suggest them on new recordings until you choose them for a voice in a
recording again.

## How a voice joins the roster

Speakers get onto the roster from the **speaker rail**, while you are reviewing
a recording. When Voxint has separated the voices, it shows them as labels like
`SPEAKER_00`. On the label for a voice you recognise, open the speaker picker,
type the name you want, and choose **Create "[name]"** to add them on the fly.
That creates a roster speaker from the voice. You can also type to filter
existing speakers by name and select one with the arrow keys and Enter.

![The speaker rail showing a voice card with a known-person picker, the Add a
new person choice, and the Not a person and Can't tell actions.](../images/review-workbench.png)

Voxint can also save a clear new voice automatically under a temporary name such
as **Voice 4**. Name that person from the voice's card (**Change**, then type
the name) or on the **Speakers page**. Either way Voxint first lists the other
recordings the new name reaches.

From that point on, the enrolled voice becomes a **match candidate**: on later
recordings, Voxint compares each voice against your roster. A strong match is
shown as that speaker automatically. Use **Change** in the speaker rail if it is
wrong. **Change** can also clear your own ruling on a voice, which puts it back
the way Voxint had it: its automatically saved voice, its voice match, or
unreviewed. A ruling that added the person to the roster can't be cleared,
because their voice sample would stay behind: reassign that voice instead. A
voice from a merge changes by undoing the merge or merging again.

For the full walkthrough of assigning, adding, and confirming speakers on a
recording, see **[Reviewing and adjudicating](reviewing-and-adjudicating.md)**.

### Optional: research a speaker on the web

Voxint can optionally look a speaker up on the web to gather background about who
they might be, then hand you draft notes to review. This is **off by default**.
It only becomes available when you have turned on web research, configured a
search provider, and enabled LLM enhancement, all in
[Settings](http://127.0.0.1:8080/settings). If you have not set those up, the
speaker card simply says web research is off and points you to Settings.

When it is available, a speaker's card offers **Research this speaker**, runs
within a small fixed budget of searches and page reads, and produces profile
drafts for you to accept or discard. It never changes a speaker's identity on its
own; like everything else, it proposes and you decide.

## Read or export a transcript

Once a recording has finished processing, you can read it on screen or download
it in the format you need. Open the run from the workbench or the transcript page.

### Read it on screen

Click **Read on screen** in the Download transcript menu. This opens a clean
reading view laid out like a conversation: each time the speaker changes, a new
paragraph starts with that person's name in bold. A long turn is broken into
paragraphs at pauses, and none of the per-line clutter of the review player
shows. The page is titled with the recording's name. It is the quickest way to
read a finished transcript or share your screen with someone.

Speakers are worked out word by word from the recording's timing, so two people
trading short remarks are kept apart even when the transcriber put them in one
line. Any speaker you assigned in the editor stays exactly as you set it. When
you split a line, each piece is worked out the same way from its own words until
you choose a speaker for that piece or for the whole line.

The editor still shows the transcriber's lines. When one of those lines holds
two people, every transcript download of the reviewed, enhanced or raw text
divides it the same way: the reading copies, the
timed plain text, the Markdown files, the subtitles and the `.json` file all
give each person their own words. The timed copies start the second person's
part at the time their first word was recorded. The editor says so in one short
line under the line, for example *Transcript downloads split this line:
Alex, then Sam from “thanks” (0:01.8).* To keep the line whole, assign a speaker to **Just
this line**; to move where it divides, split the line yourself. After you
change a line's text, the note comes back the next time the page loads. A piece
of a split line shows the voice that speaks most of its words, in the editor
and everywhere else, so it needs no note. It gets one only when its words still
hold someone else as well, for example *Transcript downloads split this piece:
Audit Person, then Voice 2 from “Pearl” (0:01.2).* The
editor's downloads leave out the words you mark Omit, and the note follows
them: if you omit every word one person says in the line, the downloads print
it whole under the other person and the note goes away.

Each line is listed under the voice that talks longest in it, counting every
stretch that voice speaks inside the line. Before, it went to the voice with the
single longest stretch, so a line where one person spoke twice around a longer
remark from someone else went to the wrong person. This applies to recordings
processed from now on, and to a recording you restart **From separating voices**.
Earlier recordings keep the speakers their lines already have. A voice that
only says a few words inside other people's lines may end up with no line of its
own; its card in the speakers panel then says where it talks.

Some words have a speaker Voxint cannot be sure of. The editor draws a dotted
line under them, and when the cursor is on that line a short note under it
names each one and why, for example *Speaker unclear for one word: “right”,
no voice was detected here, so the speaker comes from the words around it.* The
reasons are:

- no voice was detected over the word, so its speaker comes from the words
  around it, or from its line when those disagree;
- one voice hands over to another in the middle of the word.

Such words are rare, under 1 in 100 in the meetings Voxint was tested on, and
about half of them had the wrong speaker, so each one is worth a listen when you
check who said what. Words said while two people talk at once are not marked:
there are many more of them and most have the right speaker. The marks are only
a hint in the editor. Downloads never show them, and assigning a speaker to the
line or piece clears them.

A translated copy or an LLM clean-up copy has new words that no longer match
the recording's word timings, so its timed files keep each line whole under
one speaker.

A few links let you adjust the view:

- **Show timestamps** / **Hide timestamps** turns the paragraph times and the
  minute markers on and off. The reading view opens without times, which reads
  best for sharing.
- **Remove filler words** leaves out standalone "um" and "uh" sounds. **Show
  filler words** brings them back. To choose which words count as fillers, see
  "Choose your filler words" below.
- **Remove repeated words** leaves out the second copy of a small word said
  twice in a row, such as "the the". **Show repeated words** brings it back.

On the **With your edits** tab, the reading view always leaves out the words you
marked Omit in clean-up mode (see
[Keep a filler word, or leave out a word](reviewing-and-adjudicating.md#keep-a-filler-word-or-leave-out-a-word-clean-up-mode)),
whether or not filler words are shown. So do the reviewed downloads in its
**Download transcript** menu, as in the editor. The **Before your edits** and
**As transcribed** tabs show the words without your marks, like their downloads.
**Before your edits** has Voxint's automatic corrections and **As transcribed**
has the words exactly as the transcriber first wrote them.

When a filter is on, or you have marked words, a line under the menu tells you
how many words were left out. Your saved transcript is not changed; the words
are only hidden on this page. While filler or repeated words are hidden, the
reading copies in the **Download transcript** menu (the Markdown files and the
plain-text reading copy) leave out the same words, and the menu says whether
filler words are being removed, with the same switch. The main download links
always give you the reviewed text. If you are reading the **enhanced** or
**raw** tab and want that version, open **Other text variants** in the menu and
pick it there; those copies keep every word, fillers included. The timed
transcript, subtitles, data files and translations keep every filler and
repeated word.

- **Exit reading view** returns you to the audio-synced player.

### Download a file

Click **Download transcript** to open the format picker. It lists every format
with a short description, and each link downloads the reviewed text by default
(the text as you approved it in the console).

If you need the enhanced or raw wording instead, expand **Other text variants**
at the bottom of the picker:

- **Reviewed** is the text with your edits, as you approved it, the everyday
  choice. The reading view calls it **With your edits**.
- **Enhanced** is the cleaned-up wording from before you reviewed it. It is
  listed only when this recording has cleaned-up wording, from the language
  model or your corrections list. Otherwise the menu says there is no enhanced
  version, and the reading view has no **Before your edits** tab.
- **Raw** is the text as transcribed, word for word. The reading view calls it
  **As transcribed**.

Plain text and Markdown also offer a **reading copy** (no timestamps) alongside
the **timed** version. The plain-text reading copy starts with the recording's
name, the same name the reading view shows at the top, and is then laid out like
the Markdown one: a paragraph per speaker turn, with a blank line between them.

```text
Morning show, episode 12

Maria Chen: Thanks for having me on the show.

Interviewer: Glad you could make it.
```

The timed plain-text copy has one line per stretch of speech, each starting
with the time it begins, written the way the console's player shows times:

```text
[0:00] Maria Chen: Thanks for having me on the show.
[0:12] Interviewer: Glad you could make it.
[1:02:05] Maria Chen: That was over an hour in.
```

The times are rounded down to the whole second, so they are for finding your
place, not for precise timing. If you need exact times, use the subtitle files,
the `.json` file, or the command line's plain `--format txt`, which gives each
line's start and end in seconds to two decimals.

If some voices in the recording have no name yet, the menu says so before you
download, for example "One voice has no name yet, so the transcript and
subtitle files call it Voice 2." Click **Name it in the editor** (or **Name
them**) to give them names first. The note goes away once every voice is
named.

Each file is named after the recording and the copy it is, so two downloads
never overwrite each other. For a recording called `interview.wav`, the reading
copy saves as `interview - reading.txt`, the timed copy as
`interview - timed.txt`, and the subtitles as `interview.srt`. A copy with
filler words removed says so, such as `interview - reading, no fillers.txt`,
so it never replaces the copy that keeps them. Enhanced, raw and translated
copies add a note in brackets, such as `interview - reading (raw).txt` or
`interview - timed (fr).md`.

If you have translated the transcript, the reading view's menu also lists a
group of downloads per translated language. See
[Translate transcripts](translating-transcripts.md).

When the LLM is turned on, **Other text variants** also links to the
**LLM clean-up** page, where you can make and download a separate copy with
filler phrases such as "I mean" removed. See
[Clean up with the LLM](cleaning-up-with-the-llm.md).

The **Highlights** panel also offers a bundled quote download. Click **Bundle**
on one highlight to download its Markdown pull quote, a JSON file recording
where it came from, and its audio clip when you have extracted one, all in a
single ZIP file. Click **Download all (.zip)** to do the same for every
highlight shown by your current tag filter.

| Format | Use this when… |
|---|---|
| **`.txt`** (plain text) | You want a readable transcript to open in a text editor or word processor, or to quote into a document. Choose the reading copy for clean pasting. |
| **`.md`** (Markdown) | You want a document that reads like a conversation: a title, then one paragraph per speaker turn with the name in bold. Markdown opens in notes apps, wikis, and static-site tools, and reads fine as plain text too. |
| **`.srt`** (SubRip subtitles) | You are captioning a video in most players, editors, or on video platforms. Captions are cut to a readable size (see below). |
| **`.vtt`** (WebVTT subtitles) | You are captioning video for a web page or web video player. Same captions as `.srt`. |
| **`.json`** (structured data) | You are feeding the transcript into another tool, or archiving it as structured segments (each with start time, end time, speaker, and text). A segment that holds two people also lists each person's part under `voices`. |
| **`.rttm`** (diarization turns) | You are using speaker-diarization research or scoring tools that expect this format. **See the caveat below.** |

### How subtitle files are cut

A line from the transcriber can run for 30 seconds, which is far too much to
read at once on screen. The `.srt` and `.vtt` files cut each line into
captions that are at most two lines of 42 characters and stay up for at most
about 7 seconds. This is the usual size for broadcast subtitles, so the files
are ready to drop into a video editor.

- A line's first caption starts when the line starts; each later caption
  starts on a word the recording timed. A word is never cut in half. Where it can, a caption ends at the end of a sentence or after a
  comma.
- When the speaker changes, a new caption always starts.
- A caption stays on screen until the next one starts, unless there is a long
  silence before it. It stays up for at least a second when there is room.
- The speaker's name opens the first caption of each turn, for example
  `Alex: Good morning,`, and counts toward that line's 42 characters. A name
  too long to share the line with the first word gets the line to itself,
  shortened with `…` if it is longer than 42 characters. The
  captions that follow while the same person keeps talking have no name, and
  the name comes back whenever the speaker changes.
- If you edited a line, even one word, its words may no longer match the
  recording, so Voxint cannot tell when each word was said. A line like that
  is still cut into captions of up to two lines of 42 characters, between
  words. Its time is shared out among its captions by how much text each
  holds, and a long line gets more captions so each stays up for at most
  about 7 seconds and at least a second. These times are an estimate: a
  caption may show a little before or after its words are spoken. A short
  line that fits one caption keeps its original start and end, and so does a
  line with too much text to show a second per caption. A translated subtitle
  file works the same way. Chinese, Japanese, Thai and other text written
  without spaces is cut between characters, and each character counts as one
  of the 42, so wide characters can make a line look longer.
- A line whose recorded word times are bunched on one instant stays one
  caption with its original start and end.

### What a Markdown export looks like

The file opens with the recording's title, then one paragraph per speaker turn.
With timestamps on, each paragraph starts with the time it begins, and a
paragraph that runs past a minute boundary carries a marker at that point:

```markdown
# Morning show, episode 12

[00:00:00] **Maria Chen:** Thanks for having me on the show.

[00:00:12] **Interviewer:** Glad you could make it. Let's start with the
question everyone asks. [00:01:00] How did you get into this work?
```

When one person speaks for a long time, their turn is broken into paragraphs at
pauses and sentence ends. A later paragraph of the same turn keeps its time and
drops the name. The reading copy is the same, without the times and markers.

Two limits are worth knowing. A very short interjection, under half a second,
can stay inside the other person's turn, because the voice separation does not
keep turns that short. And if you reworded a line in the editor so that it no
longer matches the recording's words, that line stays whole under one speaker.

The layout from before version 0.51 (a heading per speaker over a quoted
paragraph) is still available from the command line with `--style blocks`, and
over the web address by adding `&style=blocks` to the Markdown download link. Special characters in
the transcript are written literally, so a stray symbol at the start of a line
cannot turn into an accidental heading, list, or other formatting. A web address
in the text stays as text, though some viewers will still make it clickable.

Filler words such as "um" and "uh" stay in every download unless you ask
otherwise. To leave them out, tick **Remove filler words** in the editor's
**Download transcript** menu, or click **Remove filler words** in the reading
view. Either way, only the reviewed reading copy (`.txt`), the two Markdown
copies and **Read on screen** leave them out, and the menu says so; the timed
transcript, subtitles, data files, translations and the enhanced and raw
copies keep them. The editor's switch is off each time the page loads.
To leave out doubled words such as "the the", turn them off in the reading view
first (see "Read it on screen" above) and then download a reading copy from
that page. From the command line, add `--drop-fillers` or `--drop-repeats` to a
Markdown export, or to a plain-text export together with `--style reading` or
`--style turns`. Your
saved transcript stays unchanged; these options are not available for
translations, subtitles or `--style blocks`.

### Choose your filler words

By default, removing filler words leaves out "um", "uh", "umm", "uhh", "uhm" and
"erm". You can widen or narrow that list:

1. Open **Settings**. The **Filler words** section is on the **General** tab.
2. Tick any of the suggestions under **Also remove**, such as "I mean" or "you
   know". A phrase is only removed where commas or other punctuation set it
   apart, as in "We left, you know, early". In "He lied, you know?" it stays.
3. To remove a word that is not in the suggestions, type it in **Other words or
   phrases to remove**, one per line.
4. To keep a word the list would remove, type it in **Words or phrases to
   keep**. For example, keep "um" if you are studying hesitation. Keeping a
   single word does not protect it inside a longer phrase you remove; to keep
   a phrase, type the whole phrase.
5. Click **Save filler words**. The line **Removed now** shows the full list in
   use.

The list is for recordings Voxint detected as English, and for older recordings
that have no detected language. Voxint has no built-in filler list for other
languages yet. For a recording detected as German, for example, it removes no
filler words, and the reading view and the Markdown download say so: "No
built-in filler list for German (de) yet, so no filler words were removed." Your
English list does not apply to it either. The list changes what the reading
view and the reading-copy downloads leave out. Your saved transcript never
changes. When your own list is in use, the reading view says so and links back
to this section.

> Voxint never removes "like", "so", "right" or "well" on its own, because in
> "turn right" they carry meaning. You can still add them yourself.

If whoever installed Voxint set a filler list for the whole installation, the
section shows it under the fields. Leave the fields empty to keep using it.
Anything you save in a field replaces that list.

### Speaker names always appear

Every text, Markdown, subtitle, and data export labels each passage with the
speaker. There is no switch to drop the names, because a transcript without "who
said what" is rarely useful and captions need it. If you want to share a
transcript without real names, rename the speakers on the roster first (for
example to "Participant A"), then export. An export always uses whatever names
the roster holds at that moment.

### Which files show your speaker names

This distinction matters:

- **`.txt`, `.md`, `.srt`, `.vtt`, and `.json`** carry the **speaker names you
  adjudicated**. If you assigned a label to "Maria Chen," that is the name these
  files show.
- **`.rttm` does not.** RTTM is a diarization interchange format, and it carries
  the **raw diarization labels** (`SPEAKER_00`, `SPEAKER_01`, …) with their
  timing, never the names you assigned. It records who-spoke-when as the machine
  heard it, so it can be scored against other diarization tools. If you open an
  `.rttm` file expecting your speaker names, they will not be there, and that is
  by design.

If you want the timeline of who-spoke-when **with your assigned names**, use
`.json` rather than `.rttm`.

Two voices in one recording can end up with the same name, for example a voice
this recording calls **Voice 2** and a saved **Voice 2** from another
recording. The files then print the saved one as **Voice 2 (saved voice)**, the
same way the editor shows it, so every line still says which voice spoke. Name
either voice and the files go back to plain names.

## Where to go next

- **[Reviewing and adjudicating](reviewing-and-adjudicating.md)**: assign,
  enroll, and confirm speakers on a recording; correct the transcript.
- The other how-to guides in this folder cover getting recordings into Voxint and
  understanding your results.
- **[First-run onboarding](../onboarding.md)**: the guided installer, the setup
  wizard, and the bundled tutorial.
- **[Setup](../setup.md)**: installing and configuring Voxint.

## Related guides

- [Add media & manage runs](add-media-and-manage-runs.md)
- [Review & adjudicate](reviewing-and-adjudicating.md)
- [Translate transcripts](translating-transcripts.md)
- [Clean up with the LLM](cleaning-up-with-the-llm.md)
- [Settings & troubleshooting](settings-and-troubleshooting.md)
- [Setup](../setup.md): install Voxint on your OS and hardware.
- [First-run walkthrough](../onboarding.md): the setup wizard and guided tutorial.
