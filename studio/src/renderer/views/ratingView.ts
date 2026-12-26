import { StudioRpcError } from "../api.js";
import { clear, h } from "../dom.js";
import { formatSeconds } from "../format.js";
import { GATE_NOTICE } from "../layoutModel.js";
import type { WavPlayer, WavPlayState } from "../player.js";
import { audioUrlForPath } from "../../shared/protocol.js";
import type {
  GenerateCandidatesResult,
  PatternCandidate,
  PatternDocument,
  PatternRenderResult,
  PreferencesResult,
  RatingPairParams,
  RatingPairResult,
  RatingSummary,
  RatingTag,
  RatingVote,
  RatingVoteResult,
} from "../../shared/wire.js";
import type { StudioView, ViewContext } from "./types.js";

const STYLES = ["jungle", "DnB", "house", "groovier techno"] as const;
const TAGS: RatingTag[] = ["too-busy", "too-sparse", "stiff", "sloppy", "incoherent", "weak-groove", "great"];
const VOTES: { value: RatingVote; label: string }[] = [
  { value: "1", label: "Prefer first" },
  { value: "2", label: "Prefer second" },
  { value: "t", label: "Tie" },
  { value: "x", label: "Skip" },
];

function shortId(id: string): string {
  return id.slice(0, 12);
}

function scoreText(score: number | null): string {
  return score === null ? "—" : score.toFixed(3);
}

function field(label: string, control: HTMLElement): HTMLElement {
  return h("label", { className: "field" }, h("span", {}, label), control);
}

function ratingGateBanner(): HTMLElement {
  return h(
    "div",
    { className: "gate-notice", role: "note", "data-testid": "gate-notice" },
    h("strong", {}, "Audition only. "),
    "Votes append to the private pattern ratings log and prefs write learned weights JSON. ",
    GATE_NOTICE,
  );
}

export function renderRatingView(ctx: ViewContext): HTMLElement {
  let candidates: GenerateCandidatesResult | null = null;
  let selectedA: PatternCandidate | null = null;
  let selectedB: PatternCandidate | null = null;
  let trial: RatingPairResult | null = null;
  /** The vote on `trial`, never on an earlier one. */
  let voteResult: RatingVoteResult | null = null;
  /** Counts rating.pair requests, so only the newest one's answer is shown. */
  let pairRequest = 0;
  let player: WavPlayer | null = null;
  let playingLabel: string | null = null;

  const seed = h("input", { id: "cand-seed", type: "number", value: 7, "data-testid": "cand-seed" });
  const count = h("input", { id: "cand-count", type: "number", min: 1, max: 16, value: 8, "data-testid": "cand-count" });
  const style = h(
    "select",
    { id: "cand-style", "data-testid": "cand-style" },
    ...STYLES.map((name) => h("option", { value: name, selected: name === "jungle" }, name)),
  );
  const intensity = h("input", {
    id: "cand-intensity",
    type: "number",
    min: 0,
    max: 1,
    step: 0.1,
    value: 0.5,
    "data-testid": "cand-intensity",
  });
  const tempo = h("input", { id: "cand-tempo", type: "number", min: 1, step: "any", value: 170, "data-testid": "cand-tempo" });
  const scale = h(
    "select",
    { id: "cand-scale", "data-testid": "cand-scale" },
    h("option", { value: "1X", selected: true }, "1X"),
    h("option", { value: "1/2X" }, "1/2X"),
    h("option", { value: "1/4X" }, "1/4X"),
  );
  const rank = h("input", { id: "cand-rank", type: "checkbox", checked: true, "data-testid": "cand-rank" });

  const pairSeed = h("input", { id: "pair-seed", type: "number", value: 7, "data-testid": "pair-seed" });
  const pairIndex = h("input", { id: "pair-index", type: "number", min: 0, value: 0, "data-testid": "pair-index" });
  const pairPairs = h("input", { id: "pair-pairs", type: "number", min: 1, max: 15, value: 4, "data-testid": "pair-pairs" });
  const blindSeed = h("input", { id: "blind-seed", type: "number", min: 0, value: "", placeholder: "random", "data-testid": "blind-seed" });

  const candStatus = h("p", { className: "status", role: "status", "data-testid": "cand-status" });
  const candBody = h("div", { className: "results", "data-testid": "cand-results" });
  const trialStatus = h("p", { className: "status", role: "status", "data-testid": "trial-status" });
  const trialBody = h("div", { className: "results", "data-testid": "trial-results" });
  const prefsStatus = h("p", { className: "status", role: "status", "data-testid": "prefs-status" });
  const prefsBody = h("div", { className: "results", "data-testid": "prefs-results" });

  const tagInputs = new Map<RatingTag, HTMLInputElement>();
  const tagBox = h("div", { className: "tag-grid", "data-testid": "tag-grid" });
  for (const tag of TAGS) {
    const box = h("input", { type: "checkbox", value: tag, "data-testid": `tag-${tag}` }) as HTMLInputElement;
    tagInputs.set(tag, box);
    tagBox.append(h("label", { className: "tag" }, box, ` ${tag}`));
  }
  const notes = h("input", { id: "vote-notes", type: "text", maxlength: 1000, "data-testid": "vote-notes", placeholder: "optional notes" });

  function selectedTags(): RatingTag[] {
    return TAGS.filter((tag) => tagInputs.get(tag)?.checked);
  }

  const root = h("section", { className: "view", "data-view": "rating" });

  function onPlayState(state: WavPlayState): void {
    playingLabel = state.mode === "playing" ? state.label : null;
    for (const button of root.querySelectorAll<HTMLButtonElement>("button[data-play]")) {
      button.classList.toggle("playing", playingLabel !== null && button.dataset.play === playingLabel);
    }
  }

  async function ensurePlayer(sampleRate: number): Promise<WavPlayer> {
    if (!player) {
      player = ctx.createWavPlayer(sampleRate);
      player.onChange(onPlayState);
    }
    return player;
  }

  async function auditionRender(label: string, render: PatternRenderResult): Promise<void> {
    const url = audioUrlForPath(render.path);
    if (url === null) throw new StudioRpcError(-32603, "render path is not a cache WAV");
    const wav = await ensurePlayer(render.sample_rate);
    if ((await wav.load(url, render.duration_s)) === null) return;
    await wav.play(label);
  }

  async function auditionPattern(label: string, pattern: PatternDocument): Promise<void> {
    const render = await ctx.api.patternRender({
      pattern,
      tempo: Number(tempo.value) || undefined,
      scale: scale.value as "1X" | "1/2X" | "1/4X",
    });
    await auditionRender(label, render);
  }

  function paintCandidates(): void {
    clear(candBody);
    if (!candidates) return;
    const meta = candidates.preferences.available
      ? `ranked by preferences (${candidates.preferences.source}, n=${candidates.preferences.sample_count})`
      : "generation order (no preferences yet)";
    candBody.append(
      h(
        "p",
        { className: "summary", "data-testid": "cand-summary" },
        `${candidates.count} candidates from seed ${candidates.seed}. ${candidates.ranked ? "Ranked" : "Unranked"}: ${meta}.`,
      ),
    );
    if (candidates.warnings.length) {
      candBody.append(
        h("ul", { className: "issues", "data-testid": "cand-warnings" }, ...candidates.warnings.map((w) => h("li", { className: "issue warning" }, w))),
      );
    }
    const rows = candidates.candidates.map((cand) => {
      const audition = h("button", { type: "button", "data-play": `cand-${cand.index}`, "data-testid": `audition-${cand.index}` }, "Audition");
      audition.addEventListener("click", () => void run(async () => {
        if (cand.preview) await auditionRender(`cand-${cand.index}`, cand.preview);
        else await auditionPattern(`cand-${cand.index}`, cand.pattern);
      }, candStatus));
      const pickA = h("button", { type: "button", "data-testid": `pick-a-${cand.index}` }, "A");
      const pickB = h("button", { type: "button", "data-testid": `pick-b-${cand.index}` }, "B");
      pickA.addEventListener("click", () => {
        selectedA = cand;
        paintCandidates();
        paintTrial();
      });
      pickB.addEventListener("click", () => {
        selectedB = cand;
        paintCandidates();
        paintTrial();
      });
      const mark =
        selectedA?.index === cand.index && selectedB?.index === cand.index
          ? "A+B"
          : selectedA?.index === cand.index
            ? "A"
            : selectedB?.index === cand.index
              ? "B"
              : "";
      return h(
        "tr",
        { "data-selected": mark || undefined },
        h("td", {}, audition),
        h("td", {}, pickA, " ", pickB),
        h("td", {}, mark || "—"),
        h("td", {}, cand.rank === null ? "—" : String(cand.rank)),
        h("td", {}, scoreText(cand.score)),
        h("td", {}, String(cand.pattern.style)),
        h("td", {}, String(cand.pattern.bpm_hint)),
        h("td", {}, shortId(cand.pattern_id)),
      );
    });
    candBody.append(
      h(
        "table",
        { className: "candidates", "data-testid": "cand-table" },
        h("thead", {}, h("tr", {}, ...["", "Pick", "Side", "Rank", "Score", "Style", "BPM", "Pattern"].map((t) => h("th", {}, t)))),
        h("tbody", {}, ...rows),
      ),
      h(
        "p",
        { className: "muted", "data-testid": "selection-summary" },
        `A: ${selectedA ? shortId(selectedA.pattern_id) : "none"}; B: ${selectedB ? shortId(selectedB.pattern_id) : "none"}.`,
      ),
    );
  }

  function paintTrial(): void {
    clear(trialBody);
    if (!trial) {
      trialBody.append(
        h(
          "p",
          { className: "muted", "data-testid": "trial-empty" },
          selectedA && selectedB
            ? "Ready: start a blind trial from the selected A/B patterns, or use seed mode."
            : "Start a seeded blind trial, or pick two candidates as A and B.",
        ),
      );
      return;
    }
    const playFirst = h("button", { type: "button", "data-play": "first", "data-testid": "play-first" }, "Play first");
    const playSecond = h("button", { type: "button", "data-play": "second", "data-testid": "play-second" }, "Play second");
    const stop = h("button", { type: "button", "data-testid": "stop-trial" }, "Stop");
    playFirst.addEventListener("click", () => void run(async () => {
      await auditionRender("first", {
        path: trial!.first.path,
        sha256: trial!.first.sha256,
        pattern_id: "",
        tempo: trial!.tempo,
        scale: trial!.scale,
        frames: trial!.first.frames,
        sample_rate: trial!.first.sample_rate,
        channels: trial!.first.channels,
        bit_depth: trial!.first.bit_depth,
        duration_s: trial!.first.duration_s,
        rms: trial!.first.rms,
        peak: trial!.first.peak,
        render_version: trial!.first.render_version,
      });
    }, trialStatus));
    playSecond.addEventListener("click", () => void run(async () => {
      await auditionRender("second", {
        path: trial!.second.path,
        sha256: trial!.second.sha256,
        pattern_id: "",
        tempo: trial!.tempo,
        scale: trial!.scale,
        frames: trial!.second.frames,
        sample_rate: trial!.second.sample_rate,
        channels: trial!.second.channels,
        bit_depth: trial!.second.bit_depth,
        duration_s: trial!.second.duration_s,
        rms: trial!.second.rms,
        peak: trial!.second.peak,
        render_version: trial!.second.render_version,
      });
    }, trialStatus));
    stop.addEventListener("click", () => player?.stop());

    const voteButtons = VOTES.map(({ value, label }) => {
      const button = h("button", { type: "button", "data-testid": `vote-${value}` }, label);
      button.addEventListener("click", () => void castVote(value));
      if (voteResult) button.setAttribute("disabled", "");
      return button;
    });

    trialBody.append(
      h(
        "p",
        { className: "summary", "data-testid": "trial-summary" },
        `Blind trial ${shortId(trial.trial_id)} at ${trial.tempo} BPM ${trial.scale}. ` +
          `First ${formatSeconds(trial.first.duration_s)}, second ${formatSeconds(trial.second.duration_s)}. ` +
          `LUFS matched to ${trial.lufs.target}.`,
      ),
      h("div", { className: "ab-panels", "data-testid": "ab-panels" },
        h("div", { className: "ab-panel" }, h("h3", {}, "First"), h("p", {}, `${trial.first.sample_rate} Hz, ${trial.first.bit_depth}-bit`), playFirst),
        h("div", { className: "ab-panel" }, h("h3", {}, "Second"), h("p", {}, `${trial.second.sample_rate} Hz, ${trial.second.bit_depth}-bit`), playSecond),
      ),
      h("div", { className: "actions" }, stop),
      h("h3", {}, "Vote"),
      h("p", { className: "muted" }, "Vote relative to play order. The sidecar reveals which pattern was which after the vote."),
      tagBox,
      field("Notes", notes),
      h("div", { className: "actions", "data-testid": "vote-actions" }, ...voteButtons),
    );
    if (voteResult) {
      trialBody.append(
        h(
          "p",
          { className: "summary", "data-testid": "vote-revealed" },
          `Recorded vote ${voteResult.vote}. Revealed: first=${shortId(voteResult.revealed["1"])}, second=${shortId(voteResult.revealed["2"])}` +
            (voteResult.winner_id ? `, winner=${shortId(voteResult.winner_id)}` : "") +
            ".",
        ),
      );
    }
  }

  function paintPrefs(prefs: PreferencesResult, summary: RatingSummary): void {
    clear(prefsBody);
    prefsBody.append(
      h(
        "p",
        { className: "summary", "data-testid": "rating-summary" },
        `${summary.total} ratings (${summary.fitted} fitted, ${summary.ties} ties, ${summary.skipped} skipped), ` +
          `${summary.patterns} patterns, ${summary.sessions} sessions` +
          (summary.corrupt_count ? `, ${summary.corrupt_count} corrupt lines` : "") +
          ".",
      ),
      h(
        "p",
        { className: "muted", "data-testid": "vote-counts" },
        `Votes 1=${summary.votes["1"] ?? 0}, 2=${summary.votes["2"] ?? 0}, t=${summary.votes.t ?? 0}, x=${summary.votes.x ?? 0}.`,
      ),
    );
    if (!prefs.available) {
      prefsBody.append(h("p", { "data-testid": "prefs-unavailable" }, "No learned preferences yet. Record votes, then fit."));
      return;
    }
    prefsBody.append(
      h(
        "p",
        { className: "summary", "data-testid": "prefs-summary" },
        `Preferences available from ${prefs.source ?? "unknown"}: ${prefs.sample_count} samples, ` +
          `λ=${prefs.lambda}` +
          (prefs.held_out_accuracy === null ? "" : `, held-out=${prefs.held_out_accuracy.toFixed(3)}`) +
          (prefs.consistency === null ? "" : `, consistency=${prefs.consistency.toFixed(3)}`) +
          ".",
      ),
      h("h3", {}, "Top positive"),
      weightList(prefs.top_positive, "top-positive"),
      h("h3", {}, "Top negative"),
      weightList(prefs.top_negative, "top-negative"),
    );
    if (prefs.warnings.length) {
      prefsBody.append(
        h("ul", { className: "issues", "data-testid": "prefs-warnings" }, ...prefs.warnings.map((w) => h("li", { className: "issue warning" }, w))),
      );
    }
  }

  function weightList(items: { feature: string; weight: number }[], testId: string): HTMLElement {
    if (!items.length) return h("p", { className: "muted", "data-testid": testId }, "None.");
    return h(
      "ul",
      { className: "weights", "data-testid": testId },
      ...items.map((item) => h("li", {}, `${item.feature}: ${item.weight.toFixed(4)}`)),
    );
  }

  /** The newest action on each status line. An older one that finishes later must not clear its text. */
  const newestAction = new Map<HTMLElement, () => Promise<void>>();

  async function run(action: () => Promise<void>, status: HTMLElement): Promise<void> {
    newestAction.set(status, action);
    status.className = "status";
    status.textContent = "Working...";
    try {
      await action();
      if (newestAction.get(status) === action) status.textContent = "";
    } catch (error) {
      status.className = "status error";
      status.textContent = error instanceof StudioRpcError ? error.message : "Request failed.";
    }
  }

  async function generate(): Promise<void> {
    await run(async () => {
      player?.stop();
      candidates = await ctx.api.generateCandidates({
        seed: Number(seed.value),
        count: Number(count.value),
        styles: [style.value],
        groove: { intensity: Number(intensity.value) },
        rank: rank.checked,
        preview: {
          tempo: Number(tempo.value) || undefined,
          scale: scale.value as "1X" | "1/2X" | "1/4X",
        },
      });
      selectedA = null;
      selectedB = null;
      paintCandidates();
    }, candStatus);
  }

  /** The rating.pair request for a new trial. Throws when the A/B selection cannot be rated. */
  function pairParams(mode: "seed" | "patterns"): RatingPairParams {
    const common = {
      tempo: Number(tempo.value) || undefined,
      scale: scale.value as "1X" | "1/2X" | "1/4X",
      session_id: "studio",
      ...(blindSeed.value === "" ? {} : { blind_seed: Number(blindSeed.value) }),
    };
    if (mode === "seed") {
      return {
        seed: Number(pairSeed.value),
        pairs: Number(pairPairs.value),
        index: Number(pairIndex.value),
        style: style.value,
        groove_intensity: Number(intensity.value),
        ...common,
      };
    }
    if (!selectedA || !selectedB) throw new StudioRpcError(-32602, "pick two different candidates as A and B");
    if (selectedA.pattern_id === selectedB.pattern_id) {
      throw new StudioRpcError(-32602, "A and B must be different patterns");
    }
    return { pattern_a: selectedA.pattern, pattern_b: selectedB.pattern, ...common };
  }

  async function startTrial(mode: "seed" | "patterns"): Promise<void> {
    await run(async () => {
      player?.stop();
      const params = pairParams(mode);
      const request = ++pairRequest;
      let next: RatingPairResult;
      try {
        next = await ctx.api.ratingPair(params);
      } catch (error) {
        if (request !== pairRequest) return;
        throw error;
      }
      if (request !== pairRequest) return;
      // The old trial can still be voted on while the pair renders, so reset the vote only now.
      trial = next;
      voteResult = null;
      for (const box of tagInputs.values()) box.checked = false;
      (notes as HTMLInputElement).value = "";
      paintTrial();
    }, trialStatus);
  }

  async function castVote(vote: RatingVote): Promise<void> {
    const voted = trial;
    if (!voted) return;
    await run(async () => {
      const result = await ctx.api.ratingVote({
        trial_id: voted.trial_id,
        vote,
        tags: selectedTags(),
        notes: (notes as HTMLInputElement).value || null,
      });
      // The vote is recorded either way, but its reveal belongs only to the trial it was cast on.
      if (trial === voted) {
        voteResult = result;
        paintTrial();
      }
      await refreshPrefs();
    }, trialStatus);
  }

  async function refreshPrefs(fit = false, reload = false): Promise<void> {
    await run(async () => {
      const prefs = fit ? await ctx.api.prefsFit() : reload ? await ctx.api.prefsReload() : await ctx.api.prefsGet();
      const summary = await ctx.api.ratingSummary();
      paintPrefs(prefs, summary);
    }, prefsStatus);
  }

  const generateBtn = h("button", { type: "button", "data-testid": "generate-candidates" }, "Generate candidates");
  generateBtn.addEventListener("click", () => void generate());
  const trialSeedBtn = h("button", { type: "button", "data-testid": "start-seed-trial" }, "Start seeded A/B trial");
  trialSeedBtn.addEventListener("click", () => void startTrial("seed"));
  const trialPatternBtn = h("button", { type: "button", "data-testid": "start-pattern-trial" }, "Start A/B from selected");
  trialPatternBtn.addEventListener("click", () => void startTrial("patterns"));
  const loadPrefsBtn = h("button", { type: "button", "data-testid": "load-prefs" }, "Load preferences");
  loadPrefsBtn.addEventListener("click", () => void refreshPrefs());
  const fitPrefsBtn = h("button", { type: "button", "data-testid": "fit-prefs" }, "Fit preferences");
  fitPrefsBtn.addEventListener("click", () => void refreshPrefs(true));
  const reloadPrefsBtn = h("button", { type: "button", "data-testid": "reload-prefs" }, "Reload from disk");
  reloadPrefsBtn.addEventListener("click", () => void refreshPrefs(false, true));

  root.append(
    h("h2", {}, "Pattern rating & audition"),
    h(
      "p",
      { className: "muted" },
      "Generate, audition and rate pattern breaks through ghostbreak-rpc. All DSP and Bradley–Terry maths stay in Python.",
    ),
    ratingGateBanner(),
    h("h3", {}, "Candidates"),
    h(
      "div",
      { className: "form" },
      field("Seed", seed),
      field("Count", count),
      field("Style", style),
      field("Groove intensity", intensity),
      field("Preview tempo", tempo),
      field("Scale", scale),
      h("label", { className: "field" }, h("span", {}, "Rank by preferences"), rank),
    ),
    h("div", { className: "actions" }, generateBtn),
    candStatus,
    candBody,
    h("h3", {}, "Blind A/B trial"),
    h(
      "div",
      { className: "form" },
      field("Pair seed", pairSeed),
      field("Pairs", pairPairs),
      field("Pair index", pairIndex),
      field("Blind seed", blindSeed),
    ),
    h("div", { className: "actions" }, trialSeedBtn, trialPatternBtn),
    trialStatus,
    trialBody,
    h("h3", {}, "Preference summary"),
    h("p", { className: "muted" }, "Learned weights come from prefs.*; this panel never recomputes them."),
    h("div", { className: "actions" }, loadPrefsBtn, fitPrefsBtn, reloadPrefsBtn),
    prefsStatus,
    prefsBody,
  );

  paintTrial();
  void refreshPrefs();
  return root;
}

export const ratingView: StudioView = {
  id: "rating",
  title: "Pattern rating",
  render: renderRatingView,
};
