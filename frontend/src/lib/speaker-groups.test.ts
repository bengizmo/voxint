import { describe, expect, it } from "vitest";

import type { LabelStateShape } from "./speaker-bands";
import {
  groupSpeakers,
  labelLineName,
  lineMenu,
  lineMenuGroups,
  numberedChoices,
  rosterIdForShownName,
  speakerGroupsKey,
  unnamedVoiceLabel,
  unnamedVoiceName,
  withUnnamedVoices,
} from "./speaker-groups";

function state(over: Partial<LabelStateShape>): LabelStateShape {
  return {
    label: "SPEAKER_00", displayName: "Voice 1", paletteIndex: 0, turnCount: 1, totalSeconds: 3,
    resolution: "unresolved", speakerId: null, speakerName: null, cosineConfidence: null,
    cosineSpeakerId: null, cosineSpeakerName: null, cosineGrounded: false, llmHintName: null,
    band: null, bandReason: null, candidatePromptAllowed: false, candidateSpeakerId: null,
    candidateSpeakerName: null, matchDecision: null, matchReason: null, matchSimilarity: null,
    matchMargin: null, matchVoteAgreement: null, matchEligibleSeconds: 0, ...over,
  };
}
const roster = [
  { id: "jordan", displayName: "Jordan Rivera" },
  { id: "priya", displayName: "Priya" },
  { id: "v2", displayName: "Voice 2", placeholder: true },
  { id: "v7", displayName: "Voice 7", placeholder: true },
  { id: "sam", displayName: "Sam" },
];
const line = (speaker: string, label: string | null, wordRangeSpeakerId: string | null = null) => ({
  speaker, label, wordRangeSpeakerId,
});

describe("groupSpeakers", () => {
  it("puts this recording's people first and drops other recordings' placeholders", () => {
    const groups = groupSpeakers(
      roster,
      [
        state({ label: "SPEAKER_00", displayName: "Jordan Rivera", resolution: "grounded_cosine", speakerId: "jordan" }),
        state({ label: "SPEAKER_01", displayName: "Voice 2" }),
        state({ label: "SPEAKER_02", displayName: "Voice 7", resolution: "auto_enroll", speakerId: "v7" }),
      ],
      [line("Jordan Rivera", "SPEAKER_00"), line("Voice 2", "SPEAKER_01"), line("Voice 7", "SPEAKER_02")],
    );
    expect(groups.map((g) => [g.heading, g.speakers.map((s) => s.id)])).toEqual([
      // This recording's own auto-enrolled voice stays: the transcript shows it.
      ["In this recording", ["jordan", "v7"]],
      // The roster's "Voice 2" belongs to another recording; it is not this Voice 2.
      ["Named people", ["priya", "sam"]],
    ]);
  });

  it("counts a line's own speaker override as in this recording", () => {
    const groups = groupSpeakers(
      roster,
      [state({ label: "SPEAKER_00", displayName: "Voice 1" })],
      [line("Priya", "SPEAKER_00"), line("Voice 1", "SPEAKER_00", "sam")],
    );
    expect(groups[0]).toEqual({
      heading: "In this recording",
      speakers: [roster[1], roster[4]],
    });
  });

  it("omits an empty group", () => {
    const groups = groupSpeakers(roster, [state({})], [line("Voice 1", "SPEAKER_00")]);
    expect(groups.map((g) => g.heading)).toEqual(["Named people"]);
  });

  it("maps an override by name only when the name is one roster speaker's", () => {
    const twins = [...roster, { id: "sam-2", displayName: "Sam" }];
    const groups = groupSpeakers(
      twins,
      [state({ label: "SPEAKER_00", displayName: "Priya", resolution: "human_assign", speakerId: "priya" })],
      // One line shows "Sam" (two roster people share it) and one shows
      // another recording's placeholder name: neither maps to anyone.
      [line("Priya", "SPEAKER_00"), line("Sam", "SPEAKER_00"), line("Voice 2", "SPEAKER_00")],
    );
    expect(groups[0]).toEqual({ heading: "In this recording", speakers: [roster[1]] });
  });
});

describe("speakerGroupsKey", () => {
  it("changes with the groups' content and nothing else", () => {
    const a = groupSpeakers(roster, [state({})], [line("Voice 1", "SPEAKER_00")]);
    const b = groupSpeakers([...roster], [state({})], [line("Voice 1", "SPEAKER_00")]);
    expect(b).not.toBe(a);
    expect(speakerGroupsKey(b)).toBe(speakerGroupsKey(a));
    const renamed = groupSpeakers(
      roster.map((s) => (s.id === "sam" ? { ...s, displayName: "Samira" } : s)),
      [state({})],
      [line("Voice 1", "SPEAKER_00")],
    );
    expect(speakerGroupsKey(renamed)).not.toBe(speakerGroupsKey(a));
  });
});

describe("two voices that read the same (#846)", () => {
  const saved = state({
    label: "SPEAKER_00", displayName: "Voice 2 (saved voice)", resolution: "auto_enroll",
    speakerId: "v2", speakerName: "Voice 2", displayQualifier: "saved voice",
  });
  const unnamed = state({ label: "SPEAKER_01", displayName: "Voice 2" });

  it("reads a qualified line as the voice's own, not an override", () => {
    expect(labelLineName(saved)).toBe("Voice 2 (saved voice)");
    expect(labelLineName(unnamed)).toBeNull();
    const plain = state({ displayName: "Priya", resolution: "human_assign", speakerId: "priya", speakerName: "Priya" });
    expect(labelLineName(plain)).toBe("Priya");
    const excluded = state({ displayName: "Voice 1 (not a person)", resolution: "human_exclude" });
    expect(labelLineName(excluded)).toBeNull();
  });

  it("maps a shown name only when it can't mean two speakers", () => {
    const ids = new Map([["Voice 2", "v2"], ["Priya", "priya"]]);
    expect(rosterIdForShownName(ids, "Priya")).toBe("priya");
    // A qualified name with no exact roster match could be "Voice 2" shown
    // in a clash or a person stored with the tail: no guess.
    expect(rosterIdForShownName(ids, "Voice 2 (saved voice)")).toBeNull();
    expect(rosterIdForShownName(ids, "Voice 2 (other)")).toBeNull();
    // A person literally named "Voice 2 (saved voice)", no clash: theirs.
    const literal = new Map([["Voice 2 (saved voice)", "lit"]]);
    expect(rosterIdForShownName(literal, "Voice 2 (saved voice)")).toBe("lit");
    // The literal and the stripped base are two speakers: no guess.
    const both = new Map([["Voice 2 (saved voice)", "lit"], ["Voice 2", "v2"]]);
    expect(rosterIdForShownName(both, "Voice 2 (saved voice)")).toBeNull();
  });

  it("keeps the saved voice in this recording and leaves the unnamed one unmapped", () => {
    const person = { id: "p2", displayName: "voice 2" };
    const groups = groupSpeakers(
      [...roster, person],
      [saved, unnamed],
      [
        line("Voice 2 (saved voice)", "SPEAKER_00"),
        line("Voice 2", "SPEAKER_01"),
        // A per-line override to a person whose name clashes too: by id,
        // since the shown name alone is never guessed from.
        { ...line("voice 2 (saved voice)", "SPEAKER_01"), segmentSpeakerId: "p2" },
      ],
    );
    expect(groups[0]).toEqual({ heading: "In this recording", speakers: [
      // Listed as the recording shows it, mark included (review High 1).
      { id: "v2", displayName: "Voice 2 (saved voice)", placeholder: true }, person,
    ] });
  });

  it("maps a line to its speaker by id when the payload says who it is", () => {
    // A person stored as "Voice 2 (saved voice)" before such names were refused.
    const literal = { id: "lit", displayName: "Voice 2 (saved voice)" };
    const groups = groupSpeakers(
      [...roster, literal],
      [saved, unnamed],
      [
        // Shown text alone would map to the literal person; the id says v2.
        { ...line("Voice 2 (saved voice)", "SPEAKER_01"), segmentSpeakerId: "v2" },
        // A line that follows its unnamed label maps to nobody by name.
        { ...line("Priya", "SPEAKER_01"), segmentSpeakerId: null },
      ],
    );
    expect(groups[0]).toEqual({ heading: "In this recording", speakers: [
      { id: "v2", displayName: "Voice 2 (saved voice)", placeholder: true },
    ] });
  });
});

describe("withUnnamedVoices (#872)", () => {
  const groups = [
    { heading: "In this recording", speakers: [{ id: "jordan", displayName: "Jordan Rivera" }] },
    { heading: "Named people", speakers: [{ id: "sam", displayName: "Sam" }] },
  ];
  const states = [
    state({ label: "SPEAKER_00", displayName: "Jordan Rivera", resolution: "grounded_cosine", speakerId: "jordan" }),
    state({ label: "SPEAKER_01", displayName: "Voice 2" }),
    state({ label: "SPEAKER_02", displayName: "Voice 3", resolution: "human_exclude" }),
    state({ label: "SPEAKER_03", displayName: "Voice 4", resolution: "auto_enroll", speakerId: "v4" }),
  ];

  it("lists this recording's unnamed voices under In this recording", () => {
    const result = withUnnamedVoices(groups, states);
    expect(result[0]).toEqual({ heading: "In this recording", speakers: [
      { id: "jordan", displayName: "Jordan Rivera" },
      { id: "voice:SPEAKER_01", displayName: "Voice 2 (no name yet)" },
    ] });
    expect(result[1]).toBe(groups[1]);
    expect(unnamedVoiceLabel("voice:SPEAKER_01")).toBe("SPEAKER_01");
    expect(unnamedVoiceLabel("jordan")).toBeNull();
  });

  // Only the reasons naming would refuse hide a voice (delta H1): the matcher
  // marks a voice ineligible for other reasons that naming never checks.
  it.each([
    ["no_roster", "a fresh install with nobody saved yet"],
    ["too_few_turns", "one short turn inside another voice's line"],
    ["too_little_speech", "under the matcher's minimum seconds"],
  ])("lists an ineligible voice whose reason is %s (%s)", (matchReason) => {
    const voice = state({ label: "SPEAKER_05", displayName: "Voice 6", matchDecision: "ineligible", matchReason });
    const result = withUnnamedVoices(groups, [voice]);
    expect(result[0].speakers.map((s) => s.id)).toEqual(["jordan", "voice:SPEAKER_05"]);
  });

  it.each(["no_eligible_turns", "degenerate_centroid"])(
    "leaves out a voice naming would refuse (%s)",
    (matchReason) => {
      const voice = state({ label: "SPEAKER_05", displayName: "Voice 6", matchDecision: "ineligible", matchReason });
      expect(withUnnamedVoices(groups, [...states, voice])[0].speakers.map((s) => s.id))
        .toEqual(["jordan", "voice:SPEAKER_01"]);
    },
  );

  // The server's sampleProblem is the naming path's own test (#880): it hides
  // a voice the match reasons miss, such as one in a recording that voice
  // matching never ran on (matchReason null).
  it("leaves out a voice the server says has no voice sample", () => {
    const voice = state({ label: "SPEAKER_05", displayName: "Voice 6", sampleProblem: "no_samples_in_recording" });
    expect(withUnnamedVoices(groups, [...states, voice])[0].speakers.map((s) => s.id))
      .toEqual(["jordan", "voice:SPEAKER_01"]);
  });

  it("lists a voice the server says has a sample, whatever its match reason", () => {
    const voice = state({
      label: "SPEAKER_05", displayName: "Voice 6", matchReason: "no_eligible_turns", sampleProblem: null,
    });
    expect(withUnnamedVoices(groups, [voice])[0].speakers.map((s) => s.id))
      .toEqual(["jordan", "voice:SPEAKER_05"]);
  });

  it("adds the heading when the recording has no named people yet", () => {
    const result = withUnnamedVoices([groups[1]], [states[1]]);
    expect(result.map((group) => group.heading)).toEqual(["In this recording", "Named people"]);
  });

  it("changes nothing when every voice has a speaker", () => {
    expect(withUnnamedVoices(groups, [states[0], states[3]])).toBe(groups);
  });
});

describe("numberedChoices (#880)", () => {
  it("lists the menu's rows in the order shown, groups in order", () => {
    const groups = [
      { heading: "In this recording", speakers: [{ id: "a", displayName: "Ada" }, { id: "voice:S1", displayName: "Voice 2 (no name yet)" }] },
      { heading: "Named people", speakers: [{ id: "b", displayName: "Bo" }] },
    ];
    expect(numberedChoices(groups).map((s) => s.id)).toEqual(["a", "voice:S1", "b"]);
    expect(unnamedVoiceName(groups, "voice:S1")).toBe("Voice 2");
    expect(unnamedVoiceName(undefined, "voice:S9")).toBe("S9");
  });
});

describe("lineMenuGroups (#880 review H1)", () => {
  const roster = [{ id: "ada", displayName: "Ada" }, { id: "blair", displayName: "Blair" }];
  const voices = [
    state({ label: "S1", displayName: "S1" }),
    state({ label: "S0", displayName: "S0" }),
    state({ label: "S2", displayName: "S2", resolution: "human_exclude" }),
  ];
  const lines = [
    { label: "S0", speaker: "S0", wordRangeSpeakerId: null, segmentSpeakerId: null },
    { label: "S1", speaker: "S1", wordRangeSpeakerId: null, segmentSpeakerId: null },
  ];
  const ids = (groups: ReturnType<typeof lineMenuGroups>) => groups.map((g) => [g.heading, g.speakers.map((s) => s.id)]);

  it("lists this recording's voices by first appearance, then the roster", () => {
    expect(ids(lineMenuGroups(roster, voices, lines))).toEqual([
      ["In this recording", ["voice:S0", "voice:S1"]],
      ["Named people", ["ada", "blair"]],
    ]);
  });

  it("keeps everyone in place when a line gets its own speaker", () => {
    const after = [{ ...lines[0], speaker: "Blair", segmentSpeakerId: "blair" }, lines[1]];
    expect(ids(lineMenuGroups(roster, voices, after))).toEqual(ids(lineMenuGroups(roster, voices, lines)));
  });

  it("puts a voice's new name in the voice's own place", () => {
    const before = lineMenu(null, roster, voices, lines);
    const named = [{ ...voices[0], resolution: "human_assign", speakerId: "cy", speakerName: "Cy" }, voices[1], voices[2]];
    expect(ids(lineMenu(before.slots, [...roster, { id: "cy", displayName: "Cy" }], named, lines).groups)).toEqual([
      ["In this recording", ["voice:S0", "cy"]],
      ["Named people", ["ada", "blair"]],
    ]);
  });

  it("hides a voice the server says has no voice sample, and roster placeholders", () => {
    const withProblem = [{ ...voices[0], sampleProblem: "too_short" }, voices[1]];
    expect(ids(lineMenuGroups([...roster, { id: "v7", displayName: "Voice 7", placeholder: true }], withProblem, lines))).toEqual([
      ["In this recording", ["voice:S0"]],
      ["Named people", ["ada", "blair"]],
    ]);
  });
  describe("over a session (delta D2)", () => {
    const row = (menu: ReturnType<typeof lineMenu>, n: number) => menu.groups.flatMap((g) => g.speakers)[n - 1];
    const start = lineMenu(null, roster, voices, lines);

    it("keeps a ruled-out voice's number as a row that can't be chosen", () => {
      const ruled = [voices[0], { ...voices[1], resolution: "human_unknown" }, voices[2]];
      const after = lineMenu(start.slots, roster, ruled, lines);
      expect(row(after, 1)).toEqual({
        id: "voice:S0",
        displayName: "S0, can't tell",
        unavailable: "S0 is marked Can't tell, so this key does nothing.",
      });
      expect(row(after, 3)).toEqual(row(start, 3));
      expect(row(after, 4)).toEqual(row(start, 4));
    });

    it("keeps a voice's number when it goes to someone listed below", () => {
      const given = [voices[0], { ...voices[1], resolution: "human_assign", speakerId: "blair", speakerName: "Blair" }, voices[2]];
      const after = lineMenu(start.slots, roster, given, lines);
      expect(row(after, 1)).toMatchObject({ id: "voice:S0", displayName: "S0, given to Blair" });
      expect(row(after, 4)?.id).toBe("blair");
    });

    it("adds a new person last and holds a gone person's number", () => {
      const after = lineMenu(start.slots, [roster[1], { id: "cy", displayName: "Cy" }], voices, lines);
      expect(after.groups.flatMap((g) => g.speakers).map((s) => s.id)).toEqual([
        "voice:S0", "voice:S1", "gone:ada", "blair", "cy",
      ]);
      expect(row(after, 3)?.unavailable).toMatch(/^Ada is no longer on the list of people/);
    });

    it("lists a person again, last, once no voice shows them", () => {
      const toAda = [{ ...voices[0], resolution: "human_assign", speakerId: "ada", speakerName: "Ada" }, voices[1], voices[2]];
      const first = lineMenu(null, roster, toAda, lines);
      expect(first.groups.flatMap((g) => g.speakers).map((s) => s.id)).toEqual(["voice:S0", "ada", "blair"]);
      const after = lineMenu(first.slots, roster, voices, lines);
      expect(after.groups.flatMap((g) => g.speakers).map((s) => s.id)).toEqual(["voice:S0", "voice:S1", "blair", "ada"]);
    });
  });
});

describe("an auto-saved voice in the line menu (#880)", () => {
  const roster = [{ id: "ada", displayName: "Ada" }, { id: "v1", displayName: "Voice 1", placeholder: true }];
  const saved = {
    resolution: "auto_enroll",
    speakerId: "v1",
    speakerName: "Voice 1",
    unnamedSaved: true,
  };
  const lines = [
    { label: "SPEAKER_05", speaker: "Voice 6", wordRangeSpeakerId: null, segmentSpeakerId: null },
    { label: "SPEAKER_02", speaker: "Voice 6", wordRangeSpeakerId: null, segmentSpeakerId: null },
  ];

  it("lists the voice by this recording's number, not its speakers-list one", () => {
    const voices = [state({ label: "SPEAKER_05", displayName: "Voice 6", ...saved })];
    const rows = lineMenuGroups(roster, voices, lines).flatMap((g) => g.speakers);
    expect(rows.find((s) => s.id === "v1")?.displayName).toBe("Voice 6");
  });

  it("says a voice given to it was given to Voice 6", () => {
    const voices = [
      state({ label: "SPEAKER_05", displayName: "Voice 6", ...saved }),
      state({ label: "SPEAKER_02", displayName: "Voice 6", ...saved, resolution: "human_assign" }),
    ];
    const rows = lineMenu(null, roster, voices, lines).groups.flatMap((g) => g.speakers);
    expect(rows.map((s) => s.displayName)).toContain("Voice 6");
    expect(rows.map((s) => s.displayName).join("|")).not.toContain("Voice 1");
  });
});

describe("an auto-saved voice in the merge picker (#880, #935)", () => {
  it("lists it under this recording by its own number, never its stored name", () => {
    const voices = [
      state({
        label: "SPEAKER_05", displayName: "Voice 6", resolution: "auto_enroll",
        speakerId: "v2", speakerName: "Voice 2", unnamedSaved: true, savedFrom: null,
      }),
    ];
    const groups = groupSpeakers(roster, voices, [line("Voice 6", "SPEAKER_05")]);
    expect(groups[0]).toEqual({
      heading: "In this recording",
      speakers: [{ id: "v2", displayName: "Voice 6", placeholder: true }],
    });
  });

  it("says where it was saved when that is another recording", () => {
    const voices = [
      state({
        label: "SPEAKER_05", displayName: "Voice 6", resolution: "auto_enroll",
        speakerId: "v2", speakerName: "Voice 2", unnamedSaved: true,
        savedFrom: "Voice 1 in e-5min.wav",
      }),
    ];
    const groups = groupSpeakers(roster, voices, [line("Voice 6", "SPEAKER_05")]);
    expect(groups[0]).toEqual({
      heading: "In this recording",
      speakers: [
        {
          id: "v2", displayName: "Voice 6", placeholder: true,
          hint: "same voice as Voice 1 in e-5min.wav",
        },
      ],
    });
  });
});

describe("a person really called Voice 6 beside a voice shown as Voice 6 (round-2 review L4)", () => {
  const roster = [
    { id: "x", displayName: "Voice 6" },
    { id: "v1", displayName: "Voice 1", placeholder: true },
    { id: "ada", displayName: "Ada" },
  ];
  const voices = [
    state({
      label: "SPEAKER_05", displayName: "Voice 6", resolution: "auto_enroll",
      speakerId: "v1", speakerName: "Voice 1", unnamedSaved: true,
      savedFrom: "Voice 1 in e-5min.wav",
    }),
  ];
  const lines = [
    { label: "SPEAKER_05", speaker: "Voice 6", wordRangeSpeakerId: null, segmentSpeakerId: null },
  ];
  const shown = (rows: readonly { displayName: string; hint?: string }[]) =>
    rows.map((r) => (r.hint ? `${r.displayName} · ${r.hint}` : r.displayName));

  it("marks the speakers-list row and says where the voice here is saved, in the merge picker", () => {
    const groups = groupSpeakers(roster, voices, lines);
    expect(groups.map((g) => [g.heading, shown(g.speakers)])).toEqual([
      ["In this recording", ["Voice 6 · same voice as Voice 1 in e-5min.wav"]],
      ["Named people", ["Voice 6 · in your speakers list", "Ada"]],
    ]);
  });

  it("does the same in the line menu", () => {
    const groups = lineMenuGroups(roster, voices, lines);
    expect(groups.map((g) => [g.heading, shown(g.speakers)])).toEqual([
      ["In this recording", ["Voice 6 · same voice as Voice 1 in e-5min.wav"]],
      ["Named people", ["Voice 6 · in your speakers list", "Ada"]],
    ]);
  });

  it("changes the groups key when a hint does", () => {
    const plain = speakerGroupsKey([{ heading: "Named people", speakers: [{ id: "x", displayName: "Voice 6" }] }]);
    const marked = speakerGroupsKey([
      { heading: "Named people", speakers: [{ id: "x", displayName: "Voice 6", hint: "in your speakers list" }] },
    ]);
    expect(marked).not.toBe(plain);
  });
});

describe("a person really named Voice 2 beside an auto-saved voice shown as Voice 2 (review High 1)", () => {
  const roster = [
    { id: "person", displayName: "Voice 2" },
    { id: "v9", displayName: "Voice 9", placeholder: true },
  ];
  const voices = [
    state({
      label: "SPEAKER_00", displayName: "Voice 2 (saved voice)", resolution: "human_assign",
      speakerId: "person", speakerName: "Voice 2", displayQualifier: "saved voice",
    }),
    state({
      label: "SPEAKER_01", displayName: "Voice 2", resolution: "auto_enroll",
      speakerId: "v9", speakerName: "Voice 9", unnamedSaved: true,
    }),
  ];
  const lines = [
    { label: "SPEAKER_00", speaker: "Voice 2 (saved voice)", wordRangeSpeakerId: null, segmentSpeakerId: null },
    { label: "SPEAKER_01", speaker: "Voice 2", wordRangeSpeakerId: null, segmentSpeakerId: null },
  ];
  const names = (rows: readonly { displayName: string }[]) => rows.map((r) => r.displayName);

  it("lists two different names in the merge picker", () => {
    const groups = groupSpeakers(roster, voices, lines);
    expect(names(groups[0].speakers)).toEqual(["Voice 2 (saved voice)", "Voice 2"]);
  });

  it("lists two different names in the line menu", () => {
    const rows = lineMenuGroups(roster, voices, lines).flatMap((g) => g.speakers);
    expect(names(rows)).toEqual(["Voice 2 (saved voice)", "Voice 2"]);
  });
});

