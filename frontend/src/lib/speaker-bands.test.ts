import { describe, expect, it } from "vitest";

import {
  allLinesChecked,
  coverage,
  groupOf,
  headline,
  isAmbiguous,
  isConfirmable,
  isHumanRuling,
  lineOwners,
  needsYouText,
  noNameYetText,
  partition,
  shownName,
  unfinishedVoices,
  suggestionName,
  summary,
  TOO_SHORT_REASONS,
  voicesToName,
  checkedTimeText,
  whyExplanation,
  type LabelStateShape,
  type RailPartition,
} from "./speaker-bands";

function make(overrides: Partial<LabelStateShape> = {}): LabelStateShape {
  return {
    label: "Speaker 1",
    displayName: "Speaker 1",
    paletteIndex: null,
    turnCount: 3,
    totalSeconds: 20,
    resolution: "unresolved",
    speakerId: null,
    speakerName: null,
    cosineConfidence: null,
    cosineSpeakerId: null,
    cosineSpeakerName: null,
    cosineGrounded: false,
    llmHintName: null,
    band: null,
    bandReason: null,
    candidatePromptAllowed: false,
    candidateSpeakerId: null,
    candidateSpeakerName: null,
    matchDecision: "ineligible",
    matchReason: null,
    matchSimilarity: null,
    matchMargin: null,
    matchVoteAgreement: null,
    matchEligibleSeconds: 0,
    ...overrides,
  };
}

function emptyPartition(overrides: Partial<RailPartition> = {}): RailPartition {
  return {
    needsYou: [],
    tooShort: [],
    matchedAutomatically: [],
    yourRulings: [],
    ...overrides,
  };
}

describe("classification", () => {
  it("recognises human rulings, confirmable states, and ambiguous states", () => {
    for (const resolution of ["human_assign", "human_exclude", "human_unknown"]) {
      expect(isHumanRuling(make({ resolution }))).toBe(true);
    }
    expect(isHumanRuling(make({ resolution: "unresolved" }))).toBe(false);
    expect(
      isConfirmable(
        make({
          band: "auto_attribute",
          candidatePromptAllowed: true,
          candidateSpeakerId: "known-1",
        }),
      ),
    ).toBe(true);
    expect(
      isConfirmable(
        make({
          resolution: "human_assign",
          candidatePromptAllowed: true,
          candidateSpeakerId: "known-1",
        }),
      ),
    ).toBe(false);
    expect(isAmbiguous(make({ band: "review" }))).toBe(true);
    expect(isAmbiguous(make({ band: "review", candidatePromptAllowed: true }))).toBe(false);
    expect(isAmbiguous(make({ band: "review", resolution: "human_unknown" }))).toBe(false);
  });

  it("contains the three too-short reasons", () => {
    expect([...TOO_SHORT_REASONS]).toEqual([
      "too_few_turns",
      "too_little_speech",
      "no_eligible_turns",
    ]);
  });

  it("groups every resolution and unknown resolutions", () => {
    expect(groupOf(make({ resolution: "human_assign" }))).toBe("yourRulings");
    expect(groupOf(make({ resolution: "human_exclude" }))).toBe("yourRulings");
    expect(groupOf(make({ resolution: "human_unknown" }))).toBe("yourRulings");
    expect(groupOf(make({ resolution: "grounded_cosine" }))).toBe("matchedAutomatically");
    expect(groupOf(make({ resolution: "auto_enroll" }))).toBe("matchedAutomatically");
    expect(
      groupOf(
        make({
          resolution: "auto_enroll",
          candidatePromptAllowed: true,
          candidateSpeakerId: "known-1",
        }),
      ),
    ).toBe("needsYou");
    expect(
      groupOf(
        make({
          band: "auto_attribute",
          candidatePromptAllowed: true,
          candidateSpeakerId: "known-1",
        }),
      ),
    ).toBe("needsYou");
    expect(groupOf(make({ matchReason: "too_few_turns" }))).toBe("tooShort");
    expect(
      groupOf(
        make({
          matchReason: "too_few_turns",
          candidatePromptAllowed: true,
          candidateSpeakerId: "known-1",
        }),
      ),
    ).toBe("needsYou");
    expect(groupOf(make({ resolution: "future_resolution" }))).toBe("needsYou");
  });
});

describe("partition", () => {
  it("sorts all needs-you ranks and alphabetises every group", () => {
    const result = partition([
      make({ label: "Zulu", resolution: "human_assign" }),
      make({ label: "Bravo", band: "review" }),
      make({ label: "Alpha", resolution: "grounded_cosine" }),
      make({ label: "Delta" }),
      make({ label: "Charlie", matchReason: "too_little_speech" }),
      make({
        label: "Beta",
        resolution: "auto_enroll",
        candidatePromptAllowed: true,
        candidateSpeakerId: "known-1",
      }),
      make({
        label: "Able",
        candidatePromptAllowed: true,
        candidateSpeakerId: "known-1",
      }),
      make({ label: "Echo", resolution: "auto_enroll" }),
      make({ label: "Alpha", resolution: "human_unknown" }),
      make({ label: "Able", matchReason: "no_eligible_turns" }),
    ], new Set());

    expect(result.needsYou.map((state) => state.label)).toEqual([
      "Able",
      "Beta",
      "Bravo",
      "Delta",
    ]);
    expect(result.tooShort.map((state) => state.label)).toEqual(["Able", "Charlie"]);
    expect(result.matchedAutomatically.map((state) => state.label)).toEqual(["Alpha", "Echo"]);
    expect(result.yourRulings.map((state) => state.label)).toEqual(["Alpha", "Zulu"]);
  });

  it("never files a voice that owns a line under too little speech (#872)", () => {
    // Voice 3 speaks a whole 9 s line but is under the matcher's speech gate:
    // its line downloads as "Voice 3", so it needs the operator.
    const states = [
      make({ label: "SPEAKER_02", matchReason: "too_little_speech" }),
      make({ label: "SPEAKER_03", matchReason: "too_few_turns" }),
    ];
    const result = partition(states, new Set(["SPEAKER_02"]));
    expect(result.needsYou.map((state) => state.label)).toEqual(["SPEAKER_02"]);
    expect(result.tooShort.map((state) => state.label)).toEqual(["SPEAKER_03"]);
  });
});

describe("lineOwners", () => {
  const states = [
    make({ label: "SPEAKER_00", resolution: "human_assign", speakerId: "alice" }),
    make({ label: "SPEAKER_01" }),
    make({ label: "SPEAKER_02", resolution: "auto_enroll", speakerId: "voice-3" }),
  ];
  const line = (overrides: {
    label?: string | null;
    wordRangeSpeakerId?: string | null;
    segmentSpeakerId?: string | null;
  }) => ({ label: null, wordRangeSpeakerId: null, segmentSpeakerId: null, ...overrides });

  it("credits a line to its label while it follows the label", () => {
    expect([...lineOwners([line({ label: "SPEAKER_01" })], states)]).toEqual(["SPEAKER_01"]);
    // A payload older than segmentSpeakerId has only the label to go on.
    expect([...lineOwners([{ label: "SPEAKER_01", wordRangeSpeakerId: null }], states)]).toEqual([
      "SPEAKER_01",
    ]);
  });

  it("credits an unruled split piece to its own voice, which the payload sends as its label (#935)", () => {
    // The line is SPEAKER_00's; its second piece is spoken by SPEAKER_01, a
    // voice with no other line. The server labels each piece with its voice.
    const pieces = [line({ label: "SPEAKER_00" }), line({ label: "SPEAKER_01" })];
    expect([...lineOwners(pieces, states)].sort()).toEqual(["SPEAKER_00", "SPEAKER_01"]);
  });

  it("credits a line given to someone else to that voice, not its label", () => {
    expect([
      ...lineOwners([line({ label: "SPEAKER_01", segmentSpeakerId: "alice" })], states),
    ]).toEqual(["SPEAKER_00"]);
  });

  it("credits a split piece to the voice it was given to", () => {
    expect([
      ...lineOwners([line({ label: "SPEAKER_00", wordRangeSpeakerId: "voice-3" })], states),
    ]).toEqual(["SPEAKER_02"]);
  });

  it("credits no voice of this recording for a person from elsewhere", () => {
    expect(lineOwners([line({ label: "SPEAKER_01", segmentSpeakerId: "bob" })], states).size).toBe(0);
    expect(lineOwners([line({ label: null })], states).size).toBe(0);
  });
});

const NO_PLACEHOLDERS: ReadonlySet<string> = new Set();

describe("needsYouText and allLinesChecked", () => {
  it("count the same voices in the same words", () => {
    expect(needsYouText(1)).toBe("1 voice needs you");
    expect(needsYouText(3)).toBe("3 voices need you");
    expect(allLinesChecked([], NO_PLACEHOLDERS)).toBe("You have checked every line.");
    expect(allLinesChecked([make()], NO_PLACEHOLDERS)).toBe("All lines checked. 1 voice still has no name.");
    expect(allLinesChecked([make(), make()], NO_PLACEHOLDERS)).toBe(
      "All lines checked. 2 voices still have no name.",
    );
  });

  it("never says no name for a voice that has one (#872 review L4)", () => {
    // A confirmable auto-saved voice whose saved name was changed on Speakers:
    // it still waits for a check, but it has a name.
    const renamed = make({
      resolution: "auto_enroll", speakerId: "s1", speakerName: "Alice", displayName: "Alice",
      candidatePromptAllowed: true, candidateSpeakerId: "known-1",
    });
    expect(allLinesChecked([renamed], NO_PLACEHOLDERS)).toBe("All lines checked. 1 voice still needs you.");
    expect(allLinesChecked([renamed, make()], NO_PLACEHOLDERS)).toBe(
      "All lines checked. 2 voices still need you.",
    );
  });
});

describe("allLinesChecked with an auto-saved placeholder (#872 delta D1)", () => {
  it("counts an auto-saved \"Voice 4\" as having no name", () => {
    // The server shows the placeholder's stored name, so speakerName is
    // "Voice 4", yet the line still downloads as "Voice 4": no real name.
    const voice4 = make({
      resolution: "auto_enroll", speakerId: "v4", speakerName: "Voice 4", displayName: "Voice 4",
      candidatePromptAllowed: true, candidateSpeakerId: "known-1",
    });
    expect(allLinesChecked([voice4], new Set(["v4"]))).toBe(
      "All lines checked. 1 voice still has no name.",
    );
    expect(allLinesChecked([voice4, make()], new Set(["v4"]))).toBe(
      "All lines checked. 2 voices still have no name.",
    );
    // Without the placeholder mark it reads as named, which it is not.
    expect(allLinesChecked([voice4], NO_PLACEHOLDERS)).toBe(
      "All lines checked. 1 voice still needs you.",
    );
  });
});

describe("unfinishedVoices", () => {
  it("leaves out a voice whose every line went to someone else (#872 review M1)", () => {
    const states = [
      make({ label: "SPEAKER_00", resolution: "human_assign", speakerId: "bob" }),
      make({ label: "SPEAKER_01", matchReason: "below_cosine" }),
      make({ label: "SPEAKER_02", matchReason: "below_cosine" }),
    ];
    const owners = lineOwners(
      [
        { label: "SPEAKER_00", wordRangeSpeakerId: null, segmentSpeakerId: null },
        { label: "SPEAKER_01", wordRangeSpeakerId: null, segmentSpeakerId: "bob" },
        { label: "SPEAKER_02", wordRangeSpeakerId: null, segmentSpeakerId: null },
      ],
      states,
    );
    const rail = partition(states, owners);
    // Voice 2 can still be compared, so it stays under Needs you, but no line
    // or download shows it, so the finish line does not wait on it.
    expect(rail.needsYou.map((state) => state.label)).toEqual(["SPEAKER_01", "SPEAKER_02"]);
    expect(unfinishedVoices(rail, owners).map((state) => state.label)).toEqual(["SPEAKER_02"]);
  });
});

describe("shownName", () => {
  it("keeps the saved-voice mark the card shows (#846)", () => {
    expect(shownName(make({ displayName: "Voice 3" }))).toBe("Voice 3");
    // The server sends displayName already qualified; the mark is not
    // added twice (review L3).
    expect(
      shownName(make({ displayName: "Voice 3 (saved voice)", displayQualifier: "saved voice" })),
    ).toBe("Voice 3 (saved voice)");
  });
});

describe("headline", () => {
  it("describes unresolved confirmable states with custom and fallback detail", () => {
    const confirmable = {
      candidatePromptAllowed: true,
      candidateSpeakerId: "known-1",
      candidateSpeakerName: "Ada",
    };
    expect(headline(make({ ...confirmable, bandReason: "Needs review." }))).toEqual({
      title: "Possibly Ada",
      detail: "Needs review.",
      linkSpeakerId: "known-1",
    });
    expect(headline(make(confirmable))).toEqual({
      title: "Possibly Ada",
      detail: "Not strong enough to confirm without your check.",
      linkSpeakerId: "known-1",
    });
  });

  it("describes confirmable and automatic enrolment", () => {
    expect(
      headline(
        make({
          resolution: "auto_enroll",
          speakerId: "spk-auto",
          speakerName: "Voice 2",
          candidatePromptAllowed: true,
          candidateSpeakerId: "known-1",
          candidateSpeakerName: "Ada",
        }),
      ),
    ).toEqual({
      title: "Possibly Ada",
      detail: "Saved as Voice 2 for now. Confirm if this is Ada.",
      linkSpeakerId: "known-1",
    });
    expect(
      headline(make({ resolution: "auto_enroll", speakerId: "spk-auto", speakerName: "Voice 2" })),
    ).toEqual({
      title: "Saved as Voice 2",
      namesVoice: true,
      detail:
        "Saved automatically so Voxint can recognise this voice later. To name them, choose Change and type their name.",
      linkSpeakerId: "spk-auto",
    });
  });

  it("describes ambiguous and grounded matches", () => {
    expect(headline(make({ band: "review" }))).toEqual({
      title: "Similar voices found",
      detail: "Two known speakers sound close to this voice. Listen, then choose.",
      linkSpeakerId: null,
    });
    expect(
      headline(make({ resolution: "grounded_cosine", speakerId: "spk-grace", speakerName: "Grace" })),
    ).toEqual({
      title: "Shown as Grace",
      namesVoice: true,
      detail: "Matched by voice.",
      linkSpeakerId: "spk-grace",
    });
  });

  it("describes every human ruling", () => {
    expect(
      headline(make({ resolution: "human_assign", speakerId: "spk-lin", speakerName: "Lin" })),
    ).toEqual({
      title: "Lin",
      namesVoice: true,
      detail: "Your ruling.",
      linkSpeakerId: "spk-lin",
    });
    expect(headline(make({ resolution: "human_exclude" }))).toEqual({
      title: "Left out",
      detail: "Your ruling: not a person.",
      linkSpeakerId: null,
    });
    expect(headline(make({ resolution: "human_unknown" }))).toEqual({
      title: "Could not tell",
      detail: "Your ruling.",
      linkSpeakerId: null,
    });
  });

  it("describes unresolved fallback states and substitutes missing names", () => {
    expect(headline(make({ bandReason: "No eligible speech." }))).toEqual({
      title: "Who is this?",
      detail: "No eligible speech.",
      linkSpeakerId: null,
    });
    expect(headline(make())).toEqual({
      title: "Who is this?",
      detail: "Not enough evidence to suggest a speaker.",
      linkSpeakerId: null,
    });
    expect(
      headline(
        make({
          candidatePromptAllowed: true,
          candidateSpeakerId: "known-1",
          candidateSpeakerName: null,
        }),
      ).title,
    ).toBe("Possibly this voice");
    expect(headline(make({ resolution: "grounded_cosine" })).title).toBe(
      "Shown as this voice",
    );
    expect(headline(make({ resolution: "human_assign" })).title).toBe("this voice");
  });
});

describe("coverage", () => {
  it("reports matching that did not run", () => {
    expect(coverage([make({ matchDecision: null }), make({ matchDecision: null })])).toEqual({
      kind: "not_run",
    });
  });

  it("reports a missing roster among other ineligible labels", () => {
    expect(
      coverage([
        make({ matchReason: "no_roster" }),
        make({ matchReason: "too_few_turns" }),
      ]),
    ).toEqual({ kind: "no_roster" });
  });

  it("reports ok for candidates, ordinary evidence, and empty input", () => {
    expect(
      coverage([
        make({ matchReason: "no_roster", candidateSpeakerId: "known-1" }),
      ]),
    ).toEqual({ kind: "ok" });
    expect(coverage([make()])).toEqual({ kind: "ok" });
    expect(coverage([])).toEqual({ kind: "ok" });
  });
});

describe("summary", () => {
  it("handles singular and plural needs", () => {
    expect(summary(emptyPartition({ needsYou: [make()] }), { kind: "ok" })).toBe(
      "1 voice needs you.",
    );
    expect(
      summary(
        emptyPartition({
          needsYou: [make(), make()],
          matchedAutomatically: [make(), make(), make()],
        }),
        { kind: "ok" },
      ),
    ).toBe("2 voices need you. 3 matched automatically.");
  });

  it("counts voices with too little speech apart from the ones that need you", () => {
    expect(
      summary(
        emptyPartition({
          needsYou: [make()],
          tooShort: [make()],
          matchedAutomatically: [make(), make(), make()],
        }),
        { kind: "ok" },
      ),
    ).toBe(
      "1 voice needs you. 1 more voice speaks too little to identify. 3 matched automatically.",
    );
    expect(
      summary(emptyPartition({ tooShort: [make(), make()], yourRulings: [make()] }), { kind: "ok" }),
    ).toBe("No voice needs you. 2 voices speak too little to identify.");
  });

  it("reports the finish line", () => {
    expect(summary(emptyPartition({ matchedAutomatically: [make()] }), { kind: "ok" })).toBe(
      "No voice needs you.",
    );
  });

  it("uses coverage override messages while work remains", () => {
    const pending = emptyPartition({ needsYou: [make()] });
    expect(summary(pending, { kind: "not_run" })).toBe(
      "Voice matching did not run on this recording.",
    );
    expect(summary(pending, { kind: "no_roster" })).toBe(
      "No known speakers were on your roster when this recording was matched. Add people below so Voxint can recognise their voices on later recordings.",
    );
  });

  it("summarises the seeded tutorial run without claiming matching did not run", () => {
    // Mirrors the label states the tutorial seed produces (#675): one grounded
    // match and two below-cosine rejections against a one-speaker roster.
    const states = [
      make({
        label: "SPEAKER_00",
        resolution: "grounded_cosine",
        speakerId: "jordan",
        speakerName: "Jordan Rivera (Tutorial)",
        cosineGrounded: true,
        band: "auto_attribute",
        candidatePromptAllowed: true,
        candidateSpeakerId: "jordan",
        matchDecision: "accepted",
        matchReason: "accepted",
        matchSimilarity: 0.95,
        matchVoteAgreement: 1,
      }),
      ...["SPEAKER_01", "SPEAKER_02"].map((label) =>
        make({
          label,
          band: "abstain",
          bandReason: "Voice not distinctive enough to match.",
          candidateSpeakerId: "jordan",
          matchDecision: "rejected",
          matchReason: "below_cosine",
          matchSimilarity: 0,
          matchVoteAgreement: 1,
        }),
      ),
    ];
    expect(summary(partition(states, new Set()), coverage(states))).toBe(
      "2 voices need you. 1 matched automatically.",
    );
  });

  it("lets the finish line beat a coverage override", () => {
    expect(summary(emptyPartition({ yourRulings: [make()] }), { kind: "no_roster" })).toBe(
      "No voice needs you.",
    );
    expect(summary(emptyPartition(), { kind: "not_run" })).toBe("No voice needs you.");
  });
});

describe("whyExplanation", () => {
  const known = { matchDecision: "rejected", candidateSpeakerName: "Ada" } as const;

  // One row per real case: the plain summary a first-time user reads.
  const table: Array<[string, Partial<LabelStateShape>, string]> = [
    [
      "no known people yet",
      { matchDecision: "ineligible", matchReason: "no_roster" },
      "When this recording was processed, Voxint didn't know anyone yet, so there was no one to compare this voice with.",
    ],
    [
      "too little speech",
      { matchReason: "too_little_speech" },
      "This voice has too little clear speech for Voxint to compare it with the people it knows.",
    ],
    [
      "one known person, named, who does not match",
      { ...known, matchReason: "below_cosine", matchSimilarity: 0, matchVoteAgreement: 1 },
      "When this recording was processed, Voxint knew only one person, Ada, and this voice didn't sound like them.",
    ],
    [
      "one known person, unnamed candidate",
      {
        matchDecision: "rejected",
        matchReason: "below_cosine",
        matchSimilarity: 0.1,
      },
      "When this recording was processed, Voxint knew only one person, and this voice didn't sound like them.",
    ],
    [
      "below the match threshold with several people known",
      { ...known, matchReason: "below_cosine", matchSimilarity: 0.4, matchMargin: 0.2 },
      "When this recording was processed, this voice didn't sound enough like anyone Voxint knew. The closest was Ada, and that was not close enough to suggest.",
    ],
    [
      "a close second candidate",
      { ...known, matchReason: "below_margin", matchSimilarity: 0.8, matchMargin: 0.01 },
      "When this recording was processed, this voice sounded almost as much like another person as it did like Ada, so Voxint didn't guess.",
    ],
    [
      "low agreement across the voice's speech",
      {
        ...known,
        matchReason: "below_vote_agreement",
        matchSimilarity: 0.8,
        matchMargin: 0.2,
        matchVoteAgreement: 0.4,
      },
      "When this recording was processed, only part of this voice's speech sounded like Ada, so Voxint didn't guess.",
    ],
    [
      "low agreement without a named candidate",
      {
        matchDecision: "rejected",
        matchReason: "below_vote_agreement",
        matchSimilarity: 0.8,
        matchMargin: 0.2,
        matchVoteAgreement: 0.4,
      },
      "When this recording was processed, different parts of this voice's speech sounded like different people, so Voxint didn't guess.",
    ],
    [
      "two known people sound close",
      { band: "review", candidateSpeakerName: "Ada", matchSimilarity: 0.91, matchMargin: 0.02 },
      "Two people Voxint knows sound close to this voice. Listen, then choose.",
    ],
    [
      "a match that needs your check",
      {
        band: "review",
        candidatePromptAllowed: true,
        candidateSpeakerId: "s1",
        candidateSpeakerName: "Ada",
        matchDecision: "accepted",
        matchReason: "accepted",
        matchSimilarity: 0.8,
        matchMargin: 0.3,
      },
      "This voice sounds like Ada, but not clearly enough for Voxint to name them without your check.",
    ],
  ];

  it.each(table)("explains %s in plain words", (_case, overrides, expected) => {
    expect(whyExplanation(make(overrides))?.summary).toBe(expected);
  });

  // The roster and gates move on after processing, so every "no match" reason
  // speaks about that time, never in the present tense (review M1).
  it.each([
    "no_roster",
    "below_cosine",
    "below_margin",
    "below_vote_agreement",
  ])("ties the %s sentence to when the recording was processed", (reason) => {
    for (const extra of [{}, { matchMargin: 0.2 }, { candidateSpeakerName: "Ada" }]) {
      const summary = whyExplanation(
        make({ matchDecision: "rejected", matchReason: reason, matchSimilarity: 0.3, ...extra }),
      )?.summary;
      expect(summary).toMatch(/^When this recording was processed, /);
      expect(summary).not.toMatch(/\bknows\b|so far|won't guess|doesn't sound/);
    }
  });

  it("keeps the raw numbers for the Details disclosure", () => {
    expect(
      whyExplanation(
        make({ ...known, matchReason: "below_cosine", matchSimilarity: 0, matchVoteAgreement: 1 }),
      )?.details,
    ).toEqual([
      "Voice similarity: 0.00",
      "Lead over the next closest person: none, Voxint knew only one person then",
      "Agreement across this voice's speech: 1.00",
    ]);
    expect(
      whyExplanation(
        make({
          ...known,
          matchReason: "below_margin",
          cosineConfidence: 0.2,
          matchSimilarity: 0.934,
          matchMargin: 0.127,
          matchVoteAgreement: 0.756,
        }),
      )?.details,
    ).toEqual([
      "Voice similarity: 0.93",
      "Lead over the next closest person: 0.13",
      "Agreement across this voice's speech: 0.76",
    ]);
  });

  it("says nothing about the roster when matching recorded no row", () => {
    const why = whyExplanation(
      make({
        bandReason: "Strong enough to trust on its own.",
        cosineConfidence: 0.9,
        matchDecision: null,
      }),
    );
    expect(why).toEqual({
      summary: "Strong enough to trust on its own.",
      details: ["Voice similarity: 0.90"],
    });
  });

  it("returns null without a reason or evidence", () => {
    expect(whyExplanation(make())).toBeNull();
  });

  // #935: a re-match checks the voice again against today's people, so the
  // reason then dates from that check, not from processing.
  describe("after Voxint checked the recording again", () => {
    const now = new Date(2027, 0, 1, 16, 30);
    const checked = new Date(2027, 0, 1, 10, 7).toISOString();

    it.each<[string, Partial<LabelStateShape>, string]>([
      [
        "no known people",
        { matchDecision: "ineligible", matchReason: "no_roster" },
        "When Voxint last checked (10:07), it didn't know anyone yet, so there was no one to compare this voice with.",
      ],
      [
        "one known person",
        { ...known, matchReason: "below_cosine", matchSimilarity: 0, matchVoteAgreement: 1 },
        "When Voxint last checked (10:07), it knew only one person, Ada, and this voice didn't sound like them.",
      ],
      [
        "one known person, unnamed",
        { matchDecision: "rejected", matchReason: "below_cosine", matchSimilarity: 0.1 },
        "When Voxint last checked (10:07), it knew only one person, and this voice didn't sound like them.",
      ],
      [
        "several known people",
        { ...known, matchReason: "below_cosine", matchSimilarity: 0.4, matchMargin: 0.2 },
        "When Voxint last checked (10:07), this voice didn't sound enough like anyone Voxint knew. The closest was Ada, and that was not close enough to suggest.",
      ],
      [
        "a close second",
        { ...known, matchReason: "below_margin", matchSimilarity: 0.8, matchMargin: 0.01 },
        "When Voxint last checked (10:07), this voice sounded almost as much like another person as it did like Ada, so Voxint didn't guess.",
      ],
      [
        "low agreement",
        {
          matchDecision: "rejected",
          matchReason: "below_vote_agreement",
          matchSimilarity: 0.8,
          matchMargin: 0.2,
          matchVoteAgreement: 0.4,
        },
        "When Voxint last checked (10:07), different parts of this voice's speech sounded like different people, so Voxint didn't guess.",
      ],
    ])("opens %s with the time of that check", (_case, overrides, expected) => {
      expect(whyExplanation(make(overrides), checked, now)?.summary).toBe(expected);
    });

    it("keeps the processing wording when no check has run, or the last one failed", () => {
      // The server sends null for a failed check, never its time.
      for (const at of [null, undefined]) {
        expect(
          whyExplanation(make({ matchDecision: "ineligible", matchReason: "no_roster" }), at, now)
            ?.summary,
        ).toMatch(/^When this recording was processed, Voxint didn't know anyone yet/);
      }
    });

    it("keeps the processing wording for a voice the check did not look at again", () => {
      // A check re-derives only voices without a ruling (unresolved or
      // auto-saved); a voice you ruled on keeps its evidence from processing.
      const ruled = make({ ...known, resolution: "human_assign", matchReason: "below_cosine", matchSimilarity: 0.4, matchMargin: 0.2 });
      expect(whyExplanation(ruled, checked, now)?.summary).toMatch(/^When this recording was processed, /);
      const saved = make({ ...known, resolution: "auto_enroll", matchReason: "below_cosine", matchSimilarity: 0.4, matchMargin: 0.2 });
      expect(whyExplanation(saved, checked, now)?.summary).toMatch(/^When Voxint last checked \(10:07\), /);
    });

    it("leaves sentences that do not date the check alone", () => {
      expect(whyExplanation(make({ matchReason: "too_little_speech" }), checked, now)?.summary).toBe(
        "This voice has too little clear speech for Voxint to compare it with the people it knows.",
      );
    });
  });
});

describe("checkedTimeText", () => {
  const now = new Date(2027, 0, 1, 16, 30);

  it("gives the time alone for a check made today", () => {
    expect(checkedTimeText(new Date(2027, 0, 1, 10, 7).toISOString(), now)).toBe("10:07");
    expect(checkedTimeText(new Date(2027, 0, 1, 0, 5).toISOString(), now)).toBe("00:05");
  });

  it("adds the day for an earlier check", () => {
    expect(checkedTimeText(new Date(2027, 0, 1, 23, 59).toISOString(), new Date(2027, 2, 4, 8, 0))).toBe(
      "1 Jan, 23:59",
    );
  });

  it("adds the year for a check from an earlier year", () => {
    expect(checkedTimeText(new Date(2026, 11, 31, 23, 59).toISOString(), now)).toBe("31 Dec 2026, 23:59");
  });

  it("gives nothing for a value it cannot read", () => {
    expect(checkedTimeText("not a time", now)).toBeNull();
  });
});

describe("a suggested match that is another recording's unnamed saved voice (#872)", () => {
  const unnamed = {
    candidatePromptAllowed: true,
    candidateSpeakerId: "placeholder-3",
    candidateSpeakerName: "Voice 3",
    candidateFromRecording: "e-5min.wav",
  };

  it("names the recording the saved voice came from, never a bare Voice N", () => {
    expect(suggestionName(make(unnamed))).toBe("an unnamed voice from e-5min.wav");
    expect(headline(make(unnamed)).title).toBe("Possibly an unnamed voice from e-5min.wav");
    const enrolled = headline(
      make({ ...unnamed, resolution: "auto_enroll", speakerId: "spk", speakerName: "Voice 2" }),
    );
    expect(enrolled.title).toBe("Possibly an unnamed voice from e-5min.wav");
    expect(enrolled.detail).toBe(
      "Saved as Voice 2 for now. Confirm if this is an unnamed voice from e-5min.wav.",
    );
  });

  it("keeps a named or same-recording match as it was", () => {
    expect(suggestionName(make({ ...unnamed, candidateFromRecording: null }))).toBe("Voice 3");
    expect(suggestionName(make({ ...unnamed, candidateSpeakerName: "Ada", candidateFromRecording: undefined }))).toBe("Ada");
    expect(suggestionName(make())).toBe("this voice");
  });

  it("reads an unnamed voice saved here by its local number, else as unnamed (#935)", () => {
    const here = { ...unnamed, candidateFromRecording: null, candidateUnnamed: true };
    expect(suggestionName(make({ ...here, candidateLocalName: "Voice 2" }))).toBe("Voice 2");
    expect(suggestionName(make({ ...here, candidateLocalName: null }))).toBe("an unnamed voice");
    expect(headline(make({ ...here, candidateLocalName: null })).title).toBe(
      "Possibly an unnamed voice",
    );
  });

  it("explains a missed match without the bare placeholder name", () => {
    const why = whyExplanation(
      make({
        candidateSpeakerId: "placeholder-4",
        candidateSpeakerName: "Voice 4",
        candidateFromRecording: "e-5min.wav",
        matchDecision: "rejected",
        matchReason: "below_cosine",
        matchSimilarity: 0.4,
        matchMargin: 0.2,
      }),
    );
    expect(why?.summary).toBe(
      "When this recording was processed, this voice didn't sound enough like anyone Voxint knew. The closest was an unnamed voice from e-5min.wav, and that was not close enough to suggest.",
    );
    expect(why?.summary).not.toContain("Voice 4");
  });
});

describe("the saved voice's mark on a suggestion card (#846)", () => {
  it("names the saved voice with its mark when it clashes", () => {
    const copy = headline(
      make({
        resolution: "auto_enroll",
        speakerId: "spk-auto",
        speakerName: "Voice 2",
        displayQualifier: "saved voice",
        candidatePromptAllowed: true,
        candidateSpeakerId: "known-1",
        candidateSpeakerName: "Ada",
      }),
    );
    expect(copy.title).toBe("Possibly Ada");
    expect(copy.detail).toBe("Saved as Voice 2 (saved voice) for now. Confirm if this is Ada.");
  });
});

describe("an auto-saved voice shown by this recording's own number (#880, #935)", () => {
  // One numbering system: the card never shows the stored "Voice 1". It says
  // where the voice was saved when that is another recording.
  const saved = {
    label: "SPEAKER_05",
    displayName: "Voice 6",
    speakerId: "spk-auto",
    speakerName: "Voice 1",
    unnamedSaved: true,
    savedFrom: "Voice 1 in e-5min.wav",
  };

  it("says where a confirmable voice was saved, without reading as Voice 1 here", () => {
    const copy = headline(
      make({
        ...saved,
        resolution: "auto_enroll",
        candidatePromptAllowed: true,
        candidateSpeakerId: "known-1",
        candidateSpeakerName: "Blair Roster",
      }),
    );
    expect(copy.title).toBe("Possibly Blair Roster");
    expect(copy.detail).toBe(
      "Shown as Voice 6 here, the same voice as Voice 1 in e-5min.wav. Confirm if this is Blair Roster.",
    );
    const here = headline(
      make({
        ...saved,
        savedFrom: null,
        resolution: "auto_enroll",
        candidatePromptAllowed: true,
        candidateSpeakerId: "known-1",
        candidateSpeakerName: "Blair Roster",
      }),
    );
    expect(here.detail).toBe(
      "Shown as Voice 6 here, saved automatically. Confirm if this is Blair Roster.",
    );
  });

  it("headlines Voice 6 and says where it was saved second, for every ruling", () => {
    const auto = headline(make({ ...saved, resolution: "auto_enroll" }));
    expect(auto.title).toBe("Shown as Voice 6");
    expect(auto.detail).toBe(
      "Same voice as Voice 1 in e-5min.wav, saved automatically so Voxint can recognise it later. To name them, choose Change and type their name.",
    );
    const matched = headline(make({ ...saved, resolution: "grounded_cosine" }));
    expect(matched.title).toBe("Shown as Voice 6");
    expect(matched.detail).toBe(
      "Same voice as Voice 1 in e-5min.wav, which has no name yet. To name them, choose Change and type their name.",
    );
    const ruled = headline(make({ ...saved, resolution: "human_assign" }));
    expect(ruled.title).toBe("Voice 6");
    expect(ruled.detail).toBe(
      "Your ruling: the same voice as Voice 1 in e-5min.wav, which has no name yet.",
    );
    expect(ruled.linkSpeakerId).toBe("spk-auto");
    for (const copy of [auto, matched, ruled]) {
      expect(`${copy.title} ${copy.detail}`).not.toMatch(/speakers list|\u201cVoice 1\u201d/);
    }
  });

  it("names no recording when the voice was saved here or its recording is hidden", () => {
    const here = { ...saved, savedFrom: null };
    expect(headline(make({ ...here, resolution: "auto_enroll" })).detail).toBe(
      "Saved automatically so Voxint can recognise this voice later. To name them, choose Change and type their name.",
    );
    expect(headline(make({ ...here, resolution: "grounded_cosine" })).detail).toBe(
      "Matched by voice to a voice Voxint saved earlier, which has no name yet. To name them, choose Change and type their name.",
    );
    expect(headline(make({ ...here, resolution: "human_assign" })).detail).toBe(
      "Your ruling: a voice Voxint saved automatically, which has no name yet.",
    );
  });

  it("keeps the old copy once the voice has a real name", () => {
    expect(
      headline(make({ resolution: "human_assign", speakerId: "spk-auto", speakerName: "Blair" })).title,
    ).toBe("Blair");
  });
});

describe("voicesToName (slice 10)", () => {
  const auto = make({ label: "S0", resolution: "auto_enroll", speakerId: "v3", speakerName: "Voice 3" });
  const cosineToPlaceholder = make({
    label: "S1", resolution: "grounded_cosine", speakerId: "v4", speakerName: "Voice 4",
  });
  const named = make({ label: "S2", resolution: "grounded_cosine", speakerId: "alice", speakerName: "Alice" });
  const ruled = make({ label: "S3", resolution: "human_assign", speakerId: "v5", speakerName: "Voice 5" });
  const placeholders = new Set(["v3", "v4", "v5"]);
  const owners = new Set(["S0", "S1", "S2", "S3"]);

  it("lists matched voices whose speaker is an unnamed saved voice and that a line shows", () => {
    const rail = partition([auto, cosineToPlaceholder, named, ruled], owners);
    expect(voicesToName(rail, owners, placeholders).map((s) => s.label)).toEqual(["S0", "S1"]);
  });

  it("leaves out a voice no line shows, a named speaker, and the operator's own rulings", () => {
    const rail = partition([auto, named, ruled], new Set(["S2", "S3"]));
    expect(voicesToName(rail, new Set(["S2", "S3"]), placeholders)).toEqual([]);
  });

  it("drops a voice once its speaker is named", () => {
    const rail = partition([auto], owners);
    expect(voicesToName(rail, owners, new Set())).toEqual([]);
  });

  it("lists two voices on the same saved voice once, since one name names both", () => {
    const twin = make({ label: "S9", resolution: "grounded_cosine", speakerId: "v3", speakerName: "Voice 3" });
    const both = new Set([...owners, "S9"]);
    const rail = partition([auto, twin], both);
    expect(voicesToName(rail, both, placeholders).map((s) => s.label)).toEqual(["S0"]);
  });

  it("counts in words", () => {
    expect(noNameYetText(1)).toBe("1 saved voice can be named");
    expect(noNameYetText(3)).toBe("3 saved voices can be named");
  });
});

describe("summary with voices to name", () => {
  it("says how many still have no name, apart from the matched ones", () => {
    const rail = emptyPartition({ matchedAutomatically: [make(), make(), make()] });
    expect(summary(rail, { kind: "ok" }, 2)).toBe("No voice needs you. 2 saved voices can be named.");
    const busy = emptyPartition({ needsYou: [make()], matchedAutomatically: [make(), make(), make()] });
    expect(summary(busy, { kind: "ok" }, 1)).toBe(
      "1 voice needs you. 2 matched automatically. 1 saved voice can be named.",
    );
  });

  it("leaves out a matched count of zero when every matched voice is unnamed", () => {
    const rail = emptyPartition({ needsYou: [make()], matchedAutomatically: [make()] });
    expect(summary(rail, { kind: "ok" }, 1)).toBe("1 voice needs you. 1 saved voice can be named.");
  });
});
