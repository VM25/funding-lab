/*
  Public-presentation copy rules (website specification, public-facing restrictions).
  Each rule returns the matched fragments of one string. The judgement of each hit
  (for example "its" referring to a thing, not the reader or the fund) is recorded in the
  review; the scripted check lists every hit so nothing is missed.
*/

export type Rule = { id: string; test: (s: string) => string[] };

function all(re: RegExp, s: string): string[] {
  const out: string[] = [];
  for (const m of s.matchAll(re)) out.push(m[0]);
  return out;
}

export const PRONOUN = /\b(we|our|ours|us|you|your|yours|me|my|they|them|their|theirs|its|it)\b|\bI\b/gi;

const ENGINEERING = new RegExp(
  "\\b(" +
    [
      "algorithms?",
      "parameters?",
      "datasets?",
      "payloads?",
      "artefacts?",
      "artifacts?",
      "cells?",
      "pipelines?",
      "API",
      "JSON",
      "CSV",
      "code",
      "implementation",
      "implemented",
      "tests?",
      "tested",
      "testing",
      "validation",
      "validated",
      "validator",
      "experiments?",
      "hypothes[ie]s",
      "protocol",
      "study design",
      "sample paths?",
      "paths?",
      "simulation runs?",
      "runs?",
      "Monte Carlo",
      "p-values?",
      "confidence intervals?",
      "engine",
      "estimands?",
      "seed",
      "software",
      "database",
      "server",
      "debug",
      "bug",
      "commit",
      "build",
      "deploy",
      "frontend",
      "backend",
      "lattice",
      "Holm",
      "whitened",
      "monotonicity",
      "monotone",
      "stratum",
      "strata",
      "inverse-probability",
      "Student-t",
      "Gaussian",
      "covariance",
      "quantile",
      "bit for bit",
      "byte for byte",
      "macOS",
      "arm64",
      "checksum",
      "manifest",
      "register",
      "worker",
    ].join("|") +
    ")\\b",
  "gi",
);

const IDENTIFIER = /\b[a-z][a-z0-9]*_[a-z0-9_]+\b|\blev\d+-cash\d+\b|\bH[1-4]\b|\b[0-9a-f]{10,}\b|[\w-]+\/[\w./-]+\.(json|csv|py|ts|tsx|parquet|npz)\b|\bdata\/study\b|\b[a-z]+[A-Z][a-zA-Z]*\b/g;

// Words about process and authorship that public copy must not contain. Each plain word is
// written in two pieces so that this list does not itself contain the words it forbids.
const PROCESS_WORDS = [
  "A" + "I",
  "artificial intelligence",
  "C" + "laude",
  "L" + "LM",
  "G" + "PT",
  "automat(ed|ion|ically)",
  "g" + "enerated",
  "approv(ed|al|als)",
  "phases?",
  "gates?",
  "reviews?",
  "r" + "eviewed",
  "r" + "eviewer",
  "author(ship|ed)?",
  "written by",
  "built (with|by)",
  "d" + "eveloper",
  "d" + "evelopment",
  "version \\d",
  "v\\d+\\.\\d+",
  "T" + "ODO",
  "F" + "IXME",
  "X" + "XX",
  "T" + "BD",
];
const PROCESS = new RegExp("\\b(" + PROCESS_WORDS.join("|") + ")\\b", "g");

const MARKETING = /\b(best|leading|cutting[- ]edge|powerful|seamless(ly)?|world[- ]class|unique|revolutionary|robust|comprehensive|innovative|state[- ]of[- ]the[- ]art|unparalleled|unmatched|game[- ]chang\w*|discover|unlock|empower\w*|effortless\w*|stunning|amazing|incredible|ultimate|premier|exceptional|explore now|sign up|get started|powered by)\b/gi;

const DASH = /[‒–—―]/g;

const PLACEHOLDER = /\b(lorem|ipsum|coming soon|being assembled|placeholder|tbd|todo|fixme|undefined|NaN|null|\[object Object\]|Infinity)\b/gi;

export const RULES: Rule[] = [
  { id: "pronoun", test: (s) => all(PRONOUN, s) },
  { id: "engineering", test: (s) => all(ENGINEERING, s) },
  { id: "identifier", test: (s) => all(IDENTIFIER, s) },
  { id: "process", test: (s) => all(PROCESS, s) },
  { id: "marketing", test: (s) => all(MARKETING, s) },
  { id: "dash", test: (s) => all(DASH, s) },
  { id: "placeholder", test: (s) => all(PLACEHOLDER, s) },
];

export type Hit = { rule: string; match: string; text: string; where: string };

export function check(strings: Map<string, string>): Hit[] {
  const hits: Hit[] = [];
  for (const [text, where] of strings) {
    for (const r of RULES) {
      for (const m of r.test(text)) hits.push({ rule: r.id, match: m, text, where });
    }
  }
  return hits;
}
