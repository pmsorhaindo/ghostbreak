import type { AllowedMethod, RpcEnvelope, StudioBridge } from "../shared/protocol.js";
import type {
  ChainPreviewParams,
  GenerateCandidatesParams,
  GenerateCandidatesResult,
  KitLayoutParams,
  LayoutComparison,
  PatternRenderParams,
  PatternRenderResult,
  PreferencesResult,
  PrefsFitParams,
  PrefsParams,
  ProcessCommitParams,
  ProcessCommitResult,
  ProcessPreviewParams,
  ProcessPreviewResult,
  RatingListParams,
  RatingListResult,
  RatingPairParams,
  RatingPairResult,
  RatingSummary,
  RatingVoteParams,
  RatingVoteResult,
  SlicePlayback,
} from "../shared/wire.js";

export class StudioRpcError extends Error {
  constructor(
    readonly code: number,
    message: string,
    readonly detail?: string,
  ) {
    super(detail ? `${message}: ${detail}` : message);
    this.name = "StudioRpcError";
  }
}

function unwrap<T>(envelope: RpcEnvelope): T {
  if (!envelope.ok) throw new StudioRpcError(envelope.error.code, envelope.error.message, envelope.error.detail);
  return envelope.result as T;
}

/** Reads one cached WAV. A 404 body must not reach the audio decoder. */
export async function fetchAudioBytes(
  url: string,
  fetchUrl: (url: string) => Promise<Response> = (target) => fetch(target),
): Promise<ArrayBuffer> {
  const response = await fetchUrl(url);
  if (response.status === 404) {
    throw new StudioRpcError(404, "Cached audio is missing", "render it again to restore the file");
  }
  if (!response.ok) throw new StudioRpcError(response.status, "Cached audio could not be read");
  return response.arrayBuffer();
}

/** Typed wrappers over allow-listed RPC methods. No DSP or Bradley–Terry maths here. */
export class StudioApi {
  constructor(private readonly bridge: StudioBridge) {}

  /** One allow-listed call, for typed wrappers kept in their own module (see `kitApi.ts` and `patternBankApi.ts`). */
  async call<T>(method: AllowedMethod, params: object = {}): Promise<T> {
    return unwrap<T>(await this.bridge.rpc(method, params));
  }

  get canPickFolder(): boolean {
    return this.bridge.pickFolder !== undefined;
  }

  async pickFolder(): Promise<string | null> {
    return (await this.bridge.pickFolder?.()) ?? null;
  }

  async kitLayoutCompare(params: Omit<KitLayoutParams, "layout">): Promise<LayoutComparison> {
    const result = unwrap<LayoutComparison>(await this.bridge.rpc("kit.layout", { ...params, layout: "compare" }));
    if (result.schema !== "ghostbreak.kit-layout-comparison") {
      throw new StudioRpcError(-32603, "unexpected kit.layout result", result.schema);
    }
    return result;
  }

  async chainPreview(params: ChainPreviewParams): Promise<SlicePlayback> {
    const result = unwrap<SlicePlayback>(await this.bridge.rpc("kit.chain_preview", params));
    if (result.schema !== "ghostbreak.slice-playback") {
      throw new StudioRpcError(-32603, "unexpected kit.chain_preview result", result.schema);
    }
    return result;
  }

  async patternRender(params: PatternRenderParams): Promise<PatternRenderResult> {
    return unwrap<PatternRenderResult>(await this.bridge.rpc("pattern.render", params));
  }

  async generateCandidates(params: GenerateCandidatesParams = {}): Promise<GenerateCandidatesResult> {
    return unwrap<GenerateCandidatesResult>(await this.bridge.rpc("generate.candidates", params));
  }

  async ratingPair(params: RatingPairParams): Promise<RatingPairResult> {
    return unwrap<RatingPairResult>(await this.bridge.rpc("rating.pair", params));
  }

  async ratingVote(params: RatingVoteParams): Promise<RatingVoteResult> {
    return unwrap<RatingVoteResult>(await this.bridge.rpc("rating.vote", params));
  }

  async ratingList(params: RatingListParams = {}): Promise<RatingListResult> {
    return unwrap<RatingListResult>(await this.bridge.rpc("rating.list", params));
  }

  async ratingSummary(): Promise<RatingSummary> {
    return unwrap<RatingSummary>(await this.bridge.rpc("rating.summary", {}));
  }

  async prefsGet(params: PrefsParams = {}): Promise<PreferencesResult> {
    return unwrap<PreferencesResult>(await this.bridge.rpc("prefs.get", params));
  }

  async prefsFit(params: PrefsFitParams = {}): Promise<PreferencesResult> {
    return unwrap<PreferencesResult>(await this.bridge.rpc("prefs.fit", params));
  }

  async prefsReload(params: PrefsParams = {}): Promise<PreferencesResult> {
    return unwrap<PreferencesResult>(await this.bridge.rpc("prefs.reload", params));
  }

  async processPreview(params: ProcessPreviewParams): Promise<ProcessPreviewResult> {
    const result = unwrap<ProcessPreviewResult>(await this.bridge.rpc("process.preview", params));
    if (result.schema !== "ghostbreak.process-preview") {
      throw new StudioRpcError(-32603, "unexpected process.preview result", result.schema);
    }
    return result;
  }

  async processCommit(params: ProcessCommitParams): Promise<ProcessCommitResult> {
    const result = unwrap<ProcessCommitResult>(await this.bridge.rpc("process.commit", params));
    if (result.schema !== "ghostbreak.process-commit") {
      throw new StudioRpcError(-32603, "unexpected process.commit result", result.schema);
    }
    return result;
  }
}
