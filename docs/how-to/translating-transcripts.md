# Translating transcripts

*How to turn a finished transcript into another language and download the
translated version.*

Suppose you have interviews recorded in Spanish and colleagues who read only
English. Voxint can translate a finished transcript into the language you
choose and let you download it as a reading copy, Markdown, subtitles or data.
The translation is made by the language model (LLM) you configured during
setup, on your own hardware or through your own LLM endpoint, so the text never
goes anywhere you did not choose.

> Machine translation is a working rendition, not a certified translation.
> Voxint keeps the original transcript unchanged, and the subtitle files keep
> the original timing, so you can check any line that matters against the
> audio.

## Before you start

Translation uses the same AI model as AI clean-up. Open **Settings**, go to
the **AI** tab, and make sure **Turn on AI clean-up** is on. While it is off,
the editor shows no translation controls. See [Settings & troubleshooting](settings-and-troubleshooting.md) if
you have not set up the LLM yet.

While you are in Settings, look at the **Translation** section:

- **Preferred language** is the language transcripts get translated into. It
  becomes the default for every Translate button, so you pick it once instead
  of on every recording.
- **Translate new runs automatically** translates each recording as soon as
  the pipeline finishes. It skips recordings that are already in your
  preferred language.

Both are optional. You can leave them unset and choose a language each time
instead.

## Translate a recording

1. Open the recording in the editor (from **Media**, click the recording).
2. Find the translation controls in the editor: a language list and a
   **Translate** button. If you set a preferred language, and the recording is
   not already in it, that language is selected for you. Otherwise pick one
   from **Select a language**.
3. Click **Translate**. While it works, the editor says **Translating** with
   the job's state, and offers **Cancel**. Translation of a long recording can
   take several minutes, depending on your LLM.

When it finishes, the editor says **Translated.** and links to the reading
view, where you download it.

If the translation fails, the editor says **Translation failed.** followed by
the error Voxint recorded, if there is one. If you click **Cancel**, the
controls come back. If the job was cancelled another way, the editor says so.
Click **Dismiss**, then **Translate** to try again.

Once a recording has a translation, the button reads **Re-translate**.

## Download the translation

Open the recording's reading view: the link in the editor's translation
message goes there, and so does **Read on screen** in the editor's
**Download transcript** menu. In the reading view, open the **Download
transcript** menu. Each translated language has its own group, such as
**Translated: Spanish (es)**, with a reading copy `.txt`, Markdown `.md`,
subtitles `.srt` and `.vtt`, and data `.json`, all in the translated language. The regular downloads of
the original transcript are unchanged.

> Translated subtitles (`.srt` / `.vtt`) keep the original timing. Some
> languages take more words to say the same thing, so translated captions can
> read fast. Check them in your video player before publishing.

## If you edit the transcript afterwards

A translation is a snapshot of the transcript at the moment it was made. If
you correct a line, split a segment, or edit the text afterwards, the
translation no longer matches, so Voxint stops offering it:

- The translated download links disappear from the reading view's menu.
- A direct download request for it is refused rather than served stale.

To fix it, pick the language again in the editor and click **Re-translate**.
The new translation replaces the old one. Renaming a speaker does not make a
translation out of date; only changes to the spoken text do.

## Next steps

- [Manage speakers & export](managing-speakers-and-exporting.md) for the rest
  of the export formats and the on-screen reading view.
- [Settings & troubleshooting](settings-and-troubleshooting.md) for LLM setup
  and general fixes.
