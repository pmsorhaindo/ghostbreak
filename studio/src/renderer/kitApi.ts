import type {
  GenreInfo,
  KitDeleteResult,
  KitEvaluateParams,
  KitEvaluateResult,
  KitGenerateParams,
  KitGenerateResult,
  KitGenresResult,
  KitGetResult,
  KitLearnResult,
  KitListResult,
  KitRateParams,
  KitRateResult,
  KitScanResult,
  KitSourcesResult,
  KitSummary,
  SampleSourceInput,
} from "../shared/kitWire.js";
import type { ProcessPreviewResult } from "../shared/wire.js";
import type { StudioApi } from "./api.js";

/** New files measured per scan call, at about 10 ms each. The sidecar answers nothing else meanwhile. */
export const SCAN_LIMIT = 500;
export const LIST_PAGE = 500;
export const KIT_NOT_FOUND = -32005;

/** Typed wrappers over `kits.*`. Scores, ratings and learning all stay in Python. */
export class KitApi {
  constructor(private readonly api: StudioApi) {}

  get canPickFolder(): boolean {
    return this.api.canPickFolder;
  }

  pickFolder(): Promise<string | null> {
    return this.api.pickFolder();
  }

  async genres(): Promise<GenreInfo[]> {
    return (await this.api.request<KitGenresResult>("kits.genres")).genres;
  }

  sources(): Promise<KitSourcesResult> {
    return this.api.request("kits.sources.list");
  }

  /** Replaces the whole list. */
  setSources(roots: SampleSourceInput[]): Promise<KitSourcesResult> {
    return this.api.request("kits.sources.set", { roots });
  }

  scan(limit: number = SCAN_LIMIT): Promise<KitScanResult> {
    return this.api.request("kits.sources.scan", { limit });
  }

  generate(params: KitGenerateParams): Promise<KitGenerateResult> {
    return this.api.request("kits.generate", params);
  }

  /** Every stored kit, newest first, and the ids of kits whose files cannot be read. */
  async listAll(): Promise<{ kits: KitSummary[]; unreadable: string[] }> {
    const kits = new Map<string, KitSummary>();
    let offset = 0;
    for (;;) {
      const page = await this.api.request<KitListResult>("kits.list", { limit: LIST_PAGE, offset });
      for (const kit of page.kits) kits.set(kit.kit_id, kit);
      offset += page.kits.length;
      if (page.kits.length === 0 || offset >= page.total) {
        return { kits: [...kits.values()], unreadable: page.unreadable };
      }
    }
  }

  get(kitId: string): Promise<KitGetResult> {
    return this.api.request("kits.get", { kit_id: kitId });
  }

  delete(kitId: string): Promise<KitDeleteResult> {
    return this.api.request("kits.delete", { kit_id: kitId });
  }

  evaluate(params: KitEvaluateParams): Promise<KitEvaluateResult> {
    return this.api.request("kits.evaluate", params);
  }

  rate(params: KitRateParams): Promise<KitRateResult> {
    return this.api.request("kits.rate", params);
  }

  learn(): Promise<KitLearnResult> {
    return this.api.request("kits.learn");
  }

  /**
   * A playable cache WAV of one kit sample. With no recipe, `process.preview` only converts it to
   * 44.1 kHz, which also makes AIFF samples playable: Chromium cannot decode those.
   */
  previewSample(path: string): Promise<ProcessPreviewResult> {
    return this.api.processPreview({ source: { kind: "path", path } });
  }
}
