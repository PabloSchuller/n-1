import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

import { SimilarTicketFinder, type ExportedModel } from "./similar-tickets.ts";

const load = (name: string) =>
  JSON.parse(readFileSync(new URL(`../modelo/${name}`, import.meta.url), "utf8"));

interface ParitySample {
  text: string;
  neighbors: { index: number; similarity: number }[];
  intent: string;
  probability: number;
}

const model: ExportedModel = load("similar_tickets_knn.json");
const samples: ParitySample[] = load("parity_samples.json");
const finder = new SimilarTicketFinder(model);

test("finds the same neighbors and intent as scikit-learn on every exported sample", () => {
  let ties = 0;
  for (const sample of samples) {
    const result = finder.classify(sample.text);
    const expected = sample.neighbors.map((n) => n.similarity);
    const actual = result.neighbors.map((n) => n.similarity);
    assert.equal(actual.length, expected.length, sample.text);
    actual.forEach((s, i) => assert.ok(Math.abs(s - expected[i]) < 1e-9, `${sample.text}: similarity ${i}`));

    // When several base examples tie at the k-th place, which of them make the cut is arbitrary in
    // scikit-learn too: messages with no known words (every similarity is 0) or base examples that
    // differ only in punctuation. The similarities above still match; the vote is compared only when
    // the neighbor set is well defined.
    const hasTieAtCutoff = finder.neighbors(sample.text, model.k + 1).at(-1)!.similarity === actual.at(-1);
    if (hasTieAtCutoff) {
      ties += 1;
      continue;
    }
    const sameSet = (a: number[], b: number[]) => a.length === b.length && a.every((x) => b.includes(x));
    assert.ok(sameSet(result.neighbors.map((n) => n.index), sample.neighbors.map((n) => n.index)), sample.text);
    assert.equal(result.intent, sample.intent, sample.text);
    assert.ok(Math.abs(result.probability - sample.probability) < 1e-9, sample.text);
  }
  assert.ok(ties < samples.length * 0.02, `${ties} samples with tied neighbors`);
});

test("suggests for in-scope messages and stays silent below the similarity threshold", () => {
  const suggestion = finder.suggest("I need to download my invoice");
  assert.ok(suggestion);
  assert.match(suggestion.intent, /invoice/);
  assert.equal(suggestion.neighbors.length, model.k);
  assert.ok(suggestion.neighbors[0].response.length > 0);

  assert.equal(finder.suggest("what is the weather like tomorrow"), null);
});
