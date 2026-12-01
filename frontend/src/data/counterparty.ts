import type { Figure } from "./core";
import type { Labelled, Series } from "./stress";

/**
 * Dataset "counterparty": the two dealer relationships, the modelled default of a dealer,
 * expected credit losses, wrong-way dependence and the effect of a forced dealer default on
 * the fund's liquidity. Amounts in USD millions; shares and rates are fractions. Default
 * settings are synthetic.
 */

export type Trade = {
  instrument: Labelled;
  /** The fund's side of the trade. */
  position: Labelled;
  notional: Figure;
  /** Independent amount required per unit of notional. */
  independentAmountRate: Figure;
};

/** One dealer relationship: one netting set, no netting across dealers. */
export type Dealer = Labelled & {
  trades: Trade[];
  variationMargin: {
    /** Eligible collateral for variation margin. */
    collateral: string;
    threshold: Figure;
    minimumTransfer: Figure;
    /** Business days from valuation to the margin call. */
    callLagDays: Figure;
    /** Time of the call, "HH:MM". */
    callTime: string;
    /** Settlement deadline, "HH:MM". */
    settlementTime: string;
    /** Whether cash margin received can be used by the fund. */
    receivedCashUsable: boolean;
  };
  independentAmount: {
    /** Required independent amount posted by the fund: rate times notional, summed. */
    required: Figure;
    /** True when held at a segregated custodian (stays the fund's property at a default). */
    segregated: boolean;
    /** Shortfall below which no call is made. */
    callThreshold: Figure;
    /** Treasuries posted at the custodian, at opening market value. */
    postedSecurities: (Labelled & { marketValue: Figure })[];
  };
};

export type DefaultPreset = Labelled & {
  /** Plain comparison with observed credit quality. */
  comparison: string;
  /** Default intensity a year. */
  annualIntensity: Figure;
  /** Probability of default within the 30 business days. */
  horizonDefaultProbability: Figure;
  /** Cumulative default probability by day 0 to 30. */
  cumulativeDefaultProbability: Series;
};

/** A close-out figure with the trials behind it, stated apart. */
export type CloseOutFigure = Figure & {
  /** Trials the figure is taken over, as a figure of its own (record field `n_paths`). */
  trialCount: Figure;
  /** Trials on which the figure is not defined (the fund failed first, or close-out fell after day 30). */
  notDefined: Figure;
  /** Trials excluded after a calculation error. */
  computational: Figure;
};

/** Effect on the reference fund of a forced default of Dealer A. */
export type DefaultEffect = {
  key: string;
  /** Display label: market, funding, policy, dependence setting. */
  label: string;
  fund: Labelled;
  market: Labelled;
  funding: Labelled;
  policy: Labelled;
  /** The dealer forced to default. */
  dealer: Labelled;
  /** Dependence setting of the default timing. */
  setting: Labelled;
  trials: Figure;
  /** Failure incidence without the default (weighted). */
  failureWithout: Figure;
  /** Failure incidence with the default. */
  failureWith: Figure;
  /** With less without, unit "pp", 95% interval. */
  failureChange: Figure;
  /** Mean minimum headroom without the default, USD millions. */
  headroomWithout: Figure;
  /** Mean minimum headroom with the default. */
  headroomWith: Figure;
  /** With less without, with 95% interval. */
  headroomChange: Figure;
  /** Share of trials whose close-out settles within the 30 days. */
  closeOutInHorizon: CloseOutFigure;
  /** Mean fund collateral held by the defaulted dealer, USD millions. */
  trappedCollateral: CloseOutFigure;
  /** Mean cash the fund pays at close-out, USD millions. */
  cashPayable: CloseOutFigure;
  adjustedP: Figure;
};

export type CounterpartyData = {
  notes: {
    creditLoss: string;
    dependence: string;
    weak: string;
    closeOut: string;
    forcedDefault: string;
    solvency: string;
  };
  /** Dealer A then Dealer B; every `byDealer` array follows this order. */
  dealers: Dealer[];
  defaultModel: {
    description: string;
    dependence: string;
    closeOut: string;
    /** Recovery on an amount owed to the fund by a defaulted dealer. */
    recoveryRate: Figure;
    presets: DefaultPreset[];
  };
  /** Share of trials on which each dealer defaulted within 30 days, by setting. */
  defaultsSampled: {
    key: string;
    label: string;
    preset: Labelled;
    setting: Labelled;
    /** Share of trials with a default; `events` defaults of `trials`, exact 95% interval. */
    byDealer: Figure[];
  }[];
  /** Expected credit loss over 30 days on the fund's book; lower and upper are the range across calibration sets. */
  creditLosses: {
    key: string;
    label: string;
    preset: Labelled;
    setting: Labelled;
    /** `after`: after collateral; `before`: before collateral. */
    byDealer: { after: Figure; before: Figure }[];
  }[];
  /** Wrong-way dependence measure (unit "ratio"; 1 = none, above 1 = exposure higher at default). */
  dependence: {
    /** Default-intensity setting of every figure here. */
    preset: Labelled;
    law: Labelled;
    /** `byCloseOut` follows this order. */
    closeOutPeriods: Labelled[];
    books: Labelled[];
    rows: {
      key: string;
      label: string;
      book: Labelled;
      setting: Labelled;
      /** A dealer, or both dealers together. */
      dealer: Labelled;
      /** After or before collateral. */
      basis: Labelled;
      /** Measure with 95% interval; `events` defaults sampled, `trials` trials. */
      byCloseOut: Figure[];
    }[];
  };
  defaultEffects: DefaultEffect[];
};
