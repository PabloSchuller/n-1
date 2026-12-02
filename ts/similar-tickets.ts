// KNN over TF-IDF vectors with cosine distance, reproducing scikit-learn's
// TfidfVectorizer() + KNeighborsClassifier(metric="cosine", algorithm="brute").
// The model JSON is produced by tickets_similares_knn.ipynb (section 11).

export interface BaseExample {
  text: string;
  intent: string;
  response: string;
}

export interface ExportedModel {
  k: number;
  weights: "uniform" | "distance";
  minSimilarity: number;
  vocabulary: string[];
  idf: number[];
  base: BaseExample[];
}

export interface Neighbor extends BaseExample {
  index: number;
  similarity: number;
}

export interface Suggestion {
  intent: string;
  probability: number;
  neighbors: Neighbor[];
}

type SparseVector = Map<number, number>;

// scikit-learn's default token_pattern (?u)\b\w\w+\b: runs of 2+ word characters,
// where Python's \w is any Unicode letter or number plus "_".
const WORD = /[\p{L}\p{N}_]+/gu;

export class SimilarTicketFinder {
  private readonly model: ExportedModel;
  private readonly termIndex: Map<string, number>;
  private readonly baseVectors: SparseVector[];
  private readonly classes: string[];

  constructor(model: ExportedModel) {
    this.model = model;
    this.termIndex = new Map(model.vocabulary.map((term, i) => [term, i]));
    this.baseVectors = model.base.map((example) => this.vectorize(example.text));
    // scikit-learn orders classes with np.unique and breaks vote ties by taking the first one.
    this.classes = [...new Set(model.base.map((example) => example.intent))].sort();
  }

  vectorize(text: string): SparseVector {
    const counts: SparseVector = new Map();
    for (const [token] of text.toLowerCase().matchAll(WORD)) {
      if ([...token].length < 2) continue;
      const index = this.termIndex.get(token);
      if (index !== undefined) counts.set(index, (counts.get(index) ?? 0) + 1);
    }
    let norm = 0;
    for (const [index, count] of counts) {
      const weight = count * this.model.idf[index];
      counts.set(index, weight);
      norm += weight * weight;
    }
    norm = Math.sqrt(norm);
    if (norm > 0) for (const [index, weight] of counts) counts.set(index, weight / norm);
    return counts;
  }

  /** The k most similar base examples, most similar first. */
  neighbors(text: string, k = this.model.k): Neighbor[] {
    const query = this.vectorize(text);
    const scored = this.baseVectors.map((vector, index) => {
      let dot = 0;
      for (const [term, weight] of query) dot += weight * (vector.get(term) ?? 0);
      // scikit-learn clips cosine distances to [0, 2].
      const distance = Math.min(2, Math.max(0, 1 - dot));
      return { index, distance };
    });
    scored.sort((a, b) => a.distance - b.distance || a.index - b.index);
    return scored.slice(0, k).map(({ index, distance }) => ({
      ...this.model.base[index],
      index,
      similarity: 1 - distance,
    }));
  }

  /** Neighbors plus the voted intent; equivalent to predict_proba's top class. */
  classify(text: string): Suggestion {
    const neighbors = this.neighbors(text);
    const distances = neighbors.map((n) => 1 - n.similarity);
    const exactMatch = distances.some((d) => d === 0);
    const votes = new Map<string, number>();
    neighbors.forEach((neighbor, i) => {
      let weight = 1;
      // Distance weighting: 1/d, except that exact matches (d = 0) take all the weight.
      if (this.model.weights === "distance") weight = exactMatch ? Number(distances[i] === 0) : 1 / distances[i];
      votes.set(neighbor.intent, (votes.get(neighbor.intent) ?? 0) + weight);
    });
    const total = [...votes.values()].reduce((a, b) => a + b, 0);
    let intent = this.classes[0];
    let best = -1;
    for (const candidate of this.classes) {
      const vote = votes.get(candidate) ?? 0;
      if (vote > best) [intent, best] = [candidate, vote];
    }
    return { intent, probability: best / total, neighbors };
  }

  /** Like classify, but null when nothing in the base is similar enough to suggest. */
  suggest(text: string, minSimilarity = this.model.minSimilarity): Suggestion | null {
    const suggestion = this.classify(text);
    const top = suggestion.neighbors[0]?.similarity ?? 0;
    return top >= minSimilarity ? suggestion : null;
  }
}
