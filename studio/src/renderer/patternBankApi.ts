import type {
  BankBuildParams,
  BankBuildResult,
  BankPlan,
  BankPlanParams,
  ComboRateParams,
  ComboRateResult,
  ComboRatingsResult,
  GenerateFamilyParams,
  GenerateFamilyResult,
  GenreTreeResult,
  KitsListResult,
  PatternAuditionParams,
  PatternAuditionResult,
  PatternsListParams,
  PatternsListResult,
  StoredKitSummary,
} from "../shared/patternBankWire.js";
import type { StudioApi } from "./api.js";

/** The most `kits.list` returns at once. */
export const KITS_PAGE = 500;

/** Typed wrappers for the pattern library, stored kits, star ratings and custom banks. */
export class PatternBankApi {
  constructor(private readonly api: StudioApi) {}

  genres(): Promise<GenreTreeResult> {
    return this.api.call("kits.genres");
  }

  /** Every stored kit, newest first. */
  async kits(): Promise<{ kits: StoredKitSummary[]; unreadable: string[] }> {
    const kits: StoredKitSummary[] = [];
    for (;;) {
      const page = await this.api.call<KitsListResult>("kits.list", { limit: KITS_PAGE, offset: kits.length });
      kits.push(...page.kits);
      if (page.kits.length === 0 || kits.length >= page.total) return { kits, unreadable: page.unreadable };
    }
  }

  deleteKit(kitId: string): Promise<{ deleted: true; kit_id: string }> {
    return this.api.call("kits.delete", { kit_id: kitId });
  }

  generateFamily(params: GenerateFamilyParams): Promise<GenerateFamilyResult> {
    return this.api.call("patterns.generate_family", params);
  }

  patterns(params: PatternsListParams = {}): Promise<PatternsListResult> {
    return this.api.call("patterns.list", params);
  }

  deletePatterns(target: { pattern_id: string } | { family_id: string }): Promise<{ deleted: string[]; count: number }> {
    return this.api.call("patterns.delete", target);
  }

  audition(params: PatternAuditionParams): Promise<PatternAuditionResult> {
    return this.api.call("patterns.audition", params);
  }

  rate(params: ComboRateParams): Promise<ComboRateResult> {
    return this.api.call("combo.rate", params);
  }

  ratings(): Promise<ComboRatingsResult> {
    return this.api.call("combo.ratings");
  }

  previewBank(params: BankPlanParams): Promise<BankPlan> {
    return this.api.call("banks.preview_plan", params);
  }

  buildBank(params: BankBuildParams): Promise<BankBuildResult> {
    return this.api.call("banks.build", params);
  }
}
