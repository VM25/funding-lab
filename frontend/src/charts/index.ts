/*
  The chart kit. Import from "../../charts" in a view. Every chart takes figures straight from
  the datasets, carries their source attributes on every mark and label it draws, works by
  pointer and keyboard, and has an "Exact figures" table. See the comment at the top of each
  file for its props and data shape.
*/

/* Foundations */
export { ChartFrame, PlotSvg, useFrame, type Frame, type Margin } from "./ChartFrame";
export { AxisX, AxisY, yTickWidth, linearTicks, dayTicks } from "./Axis";
export { ExactFigures, isFigure, type ExactTable, type ExactColumn, type ExactCell } from "./ExactFigures";
export { ChartToggle } from "./Toggle";
export { Marker, markerPath, HatchDefs, useHatch, HSpan, PolicySwatch, type HatchIds } from "./glyphs";
export { ChartNum, valueText, rangeText, figureValueText } from "./num";
export { shareGloss, boundGloss, figureGloss } from "./gloss";
export { useWidth, useActive, stepKey, textWidth, dodge, nearestIndex } from "./interaction";
export { shareScale, signedScale, scaleWords, type ScaleKind, type ValueScale } from "./scales";
export { seriesPoint, seriesPath, bandPath, seriesExtent } from "./series";
export { EASE, DUR_STATE, DUR_REVEAL, policyStyle, policyKey, byPolicyOrder, niceCeil, pctTick, numTick, type MarkerShape, type PolicyStyle } from "./theme";

/* Charts */
export { TrialField, TrialFieldGroup, isWeighted, type TrialFieldProps, type TrialFieldItem } from "./TrialField";
export { IntervalCompare, type IntervalRow } from "./IntervalCompare";
export { Runway, type RunwayDay, type RunwayObligation, type RunwayFailure } from "./Runway";
export { DayClock, type ClockEvent } from "./DayClock";
export { SurvivalCurves, type SurvivalRow } from "./SurvivalCurves";
export { Distribution, type DistRow, type DistMark } from "./Distribution";
export { Dumbbell, crossesZero, type DumbbellRow } from "./Dumbbell";
export { ChangeBars, type ChangeRow } from "./ChangeBars";
export { ExposureFan, type ExposureProfileRow } from "./ExposureFan";
export { Inventory, InventoryKey, type InventoryRow } from "./Inventory";
export { BreakingMap } from "./BreakingMap";
export { ShockCompass } from "./ShockCompass";
export { LeverBars, type LeverRow } from "./LeverBars";
export { PathLines, type MarketPanel, type PathLine } from "./PathLines";

