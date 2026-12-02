/**
 * The chain rule written out (ADR-121). For a weight of a hidden-layer network, `weightChain` lists every path from
 * that weight to the loss and, along each path, every local derivative: what expression it comes from, which values
 * of the forward pass it uses, its formula and its number. The gradient is the sum over paths of the product along
 * each path. The values substituted are the engine's forward values (`gradients.ts`); the tests check that the result
 * equals the engine's own back-propagated gradient for every weight.
 *
 * `introChain` is Section 2's illustrative chain x → a → L with a = 2x and L = a², x = 3: not a network, and x is an
 * input rather than a trainable weight.
 */
import { NODES, type Layer, type NetId } from './experiment';
import { f3 } from './format';
import type { Trace } from './gradients';

export interface Sym {
  /** Identifies the symbol in the equation and in the graph. */
  id: string;
  text: string;
  sub?: string;
  /** What the symbol is, with its forward value. */
  meaning: string;
  /** Graph nodes (or edges, as "from-to") it corresponds to. */
  marks: string[];
}

export interface Term {
  key: string;
  num: Sym;
  den: Sym;
  /** The expression this local derivative differentiates. */
  expr: string;
  /** The forward-pass values it uses. */
  uses: string;
  /** Its formula. */
  formula: string;
  /** The formula with the forward values substituted, when that is more than the value itself. */
  sub?: string;
  value: number;
  /** What it measures. */
  meaning: string;
  /** Graph elements on its step of the path. */
  marks: string[];
  /**
   * What kind of step it is, and the full-precision numbers it is built from (for the detailed explanations of
   * ADR-124): the loss, the output's linear sum, a sigmoid, a weighted sum, or the weight's own input.
   */
  kind?: 'loss' | 'out' | 'sigmoid' | 'between' | 'weight';
  /** The neuron the step is about (for 'weight': the neuron the weight feeds), and the earlier neuron or input. */
  at?: string;
  from?: string;
  nums?: Record<string, number>;
}

export interface ChainRow {
  /** The path, e.g. "through G1". */
  label: string;
  terms: Term[];
  product: number;
}
export interface Chain {
  lhs: { num: Sym; den: Sym; meaning: string };
  rows: ChainRow[];
  total: number;
}

const prod = (ts: Term[]) => ts.reduce((p, t) => p * t.value, 1);

/* ------------------------------------------------------------------ Section 2: x → a → L */

export function introChain(x = 3) {
  const a = 2 * x;
  const L = a * a;
  const X: Sym = {
    id: 'x',
    text: 'x',
    meaning: `the input: x = ${x}. (An input, not a weight the network learns.)`,
    marks: ['x'],
  };
  const A: Sym = {
    id: 'a',
    text: 'a',
    meaning: `the intermediate value: a = 2x = 2 × ${x} = ${a}`,
    marks: ['a'],
  };
  const Ls: Sym = {
    id: 'L',
    text: 'L',
    meaning: `the final result, the loss: L = a² = ${a}² = ${L}`,
    marks: ['L'],
  };
  const dLda: Term = {
    key: 'dL/da',
    num: Ls,
    den: A,
    expr: 'L = a²',
    uses: `a = ${a} (from the forward computation)`,
    formula: '2a',
    sub: `2 × ${a}`,
    value: 2 * a,
    meaning: 'How much L changes when a changes slightly.',
    marks: ['a-L', 'L'],
  };
  const dadx: Term = {
    key: 'da/dx',
    num: A,
    den: X,
    expr: 'a = 2x',
    uses: 'the coefficient 2',
    formula: '2',
    value: 2,
    meaning: 'How much a changes when x changes slightly.',
    marks: ['x-a', 'a'],
  };
  return {
    x,
    a,
    L,
    chain: {
      lhs: { num: Ls, den: X, meaning: 'How much the loss L changes when the input x changes slightly.' },
      rows: [{ label: '', terms: [dLda, dadx], product: dLda.value * dadx.value }],
      total: dLda.value * dadx.value,
    } as Chain,
  };
}

/* ------------------------------------------------------------------ networks */

/** Where a node sits: its layer (0 = inputs) and index. */
function at(net: NetId, id: string): [number, number] {
  const layers = NODES[net];
  for (let l = 0; l < layers.length; l++) {
    const j = layers[l].indexOf(id);
    if (j >= 0) return [l, j];
  }
  throw new Error(`no node ${id}`);
}

/** A node's output value in the forward pass (an input's value for layer 0). */
function out(net: NetId, t: Trace, id: string): number {
  const [l, j] = at(net, id);
  return l === 0 ? t.x[j] : t.layers[l - 1].a[j];
}

export interface WeightInfo {
  from: string;
  to: string;
  /** The weight's value. */
  w: number;
  /** Index of the layer it belongs to (0-based, as in `Layer[]`). */
  layer: number;
  j: number;
  i: number;
}

export function weightInfo(net: NetId, layers: Layer[], from: string, to: string): WeightInfo {
  const [lt, j] = at(net, to);
  const [lf, i] = at(net, from);
  if (lf !== lt - 1) throw new Error(`${from}→${to} is not a connection`);
  return { from, to, w: layers[lt - 1].w[j][i], layer: lt - 1, j, i };
}

/** Every path of hidden neurons from `id` (a hidden neuron) forward to the output. */
function pathsToOut(net: NetId, id: string): string[][] {
  const layers = NODES[net];
  const [l] = at(net, id);
  if (l === layers.length - 1) return [[]];
  if (l === layers.length - 2) return [[id]];
  return layers[l + 1].flatMap((next) => pathsToOut(net, next).map((p) => [id, ...p]));
}

/** The chain rule for one weight, on one house's trace. */
export function weightChain(net: NetId, layers: Layer[], t: Trace, from: string, to: string): Chain {
  const W = weightInfo(net, layers, from, to);
  const sym = {
    L: {
      id: 'L',
      text: 'L',
      meaning: `the loss for this house: L = (ŷ − y)² = (${f3(t.yhat)} − ${t.y})² = ${f3(t.loss)}`,
      marks: ['L'],
    },
    yhat: {
      id: 'yhat',
      text: 'ŷ',
      meaning: `the prediction (the output neuron, which has no activation): ŷ = ${f3(t.yhat)}`,
      marks: ['Out'],
    },
    a: (n: string): Sym => {
      const [l] = at(net, n);
      return l === 0
        ? { id: `x_${n}`, text: 'x', sub: n, meaning: `input ${n} = ${f3(out(net, t, n))}`, marks: [n] }
        : {
            id: `a_${n}`,
            text: 'a',
            sub: n,
            meaning: `${n}'s output: a = σ(z) = ${f3(out(net, t, n))}`,
            marks: [n],
          };
    },
    z: (n: string): Sym => {
      const [l, j] = at(net, n);
      return {
        id: `z_${n}`,
        text: 'z',
        sub: n,
        meaning: `${n}'s pre-activation: z = ${f3(t.layers[l - 1].z[j])}`,
        marks: [n],
      };
    },
    w: (): Sym => ({
      id: 'w',
      text: 'w',
      sub: `${from}→${to}`,
      meaning: `the weight from ${from} to ${to}: w = ${f3(W.w)}`,
      marks: [`${from}-${to}`],
    }),
  };
  const lossTerm: Term = {
    key: 'dL/dyhat',
    num: sym.L,
    den: sym.yhat,
    expr: 'L = (ŷ − y)²',
    uses: `ŷ = ${f3(t.yhat)}, y = ${t.y}`,
    formula: '2(ŷ − y)',
    sub: `2 × (${f3(t.yhat)} − ${t.y})`,
    value: 2 * (t.yhat - t.y),
    meaning: 'How much the loss changes when the prediction changes slightly.',
    marks: ['L', 'Out', 'Out-L'],
    kind: 'loss',
    at: 'Out',
    nums: { yhat: t.yhat, y: t.y, loss: t.loss },
  };
  const outW = (n: string): Term => {
    const [, j] = at(net, n);
    const v = layers[layers.length - 1].w[0][j];
    return {
      key: `dyhat/da_${n}`,
      num: sym.yhat,
      den: sym.a(n),
      expr: 'ŷ = Σ v·a + c (the output neuron)',
      uses: `the weight from ${n} to Out: ${f3(v)}`,
      formula: `w(${n}→Out)`,
      value: v,
      meaning: `How much the prediction changes when ${n}'s output changes slightly.`,
      marks: [`${n}-Out`, 'Out'],
      kind: 'out',
      at: n,
      nums: { w: v, a: out(net, t, n), yhat: t.yhat },
    };
  };
  const act = (n: string): Term => {
    const a = out(net, t, n);
    return {
      key: `da_${n}/dz_${n}`,
      num: sym.a(n),
      den: sym.z(n),
      expr: `a = σ(z) (${n}'s sigmoid)`,
      uses: `a = ${f3(a)}`,
      formula: 'a(1 − a)',
      sub: `${f3(a)} × (1 − ${f3(a)})`,
      value: a * (1 - a),
      meaning: `How much ${n}'s output changes when its pre-activation changes slightly.`,
      marks: [n],
      kind: 'sigmoid',
      at: n,
      nums: { a, z: t.layers[at(net, n)[0] - 1].z[at(net, n)[1]] },
    };
  };
  const between = (prev: string, n: string): Term => {
    const [l, j] = at(net, n);
    const [, i] = at(net, prev);
    const w = layers[l - 1].w[j][i];
    return {
      key: `dz_${n}/da_${prev}`,
      num: sym.z(n),
      den: sym.a(prev),
      expr: `z = Σ w·a + b (${n})`,
      uses: `the weight from ${prev} to ${n}: ${f3(w)}`,
      formula: `w(${prev}→${n})`,
      value: w,
      meaning: `How much ${n}'s pre-activation changes when ${prev}'s output changes slightly.`,
      marks: [`${prev}-${n}`, n],
      kind: 'between',
      at: n,
      from: prev,
      nums: { w, a: out(net, t, prev) },
    };
  };
  const wrtW = (): Term => {
    const v = out(net, t, from);
    const [lf] = at(net, from);
    const target = to === 'Out' ? sym.yhat : sym.z(to);
    return {
      key: `d${to === 'Out' ? 'yhat' : `z_${to}`}/dw`,
      num: target,
      den: sym.w(),
      expr: to === 'Out' ? 'ŷ = Σ w·a + c (the output neuron)' : `z = Σ w·a + b (${to})`,
      uses: lf === 0 ? `input ${from} = ${f3(v)}` : `${from}'s output a = ${f3(v)}`,
      formula: lf === 0 ? `x(${from})` : `a(${from})`,
      value: v,
      meaning: `How much ${to === 'Out' ? 'the prediction' : `${to}'s pre-activation`} changes when this weight changes slightly: by the value it multiplies.`,
      marks: [`${from}-${to}`, to],
      kind: 'weight',
      at: to,
      from,
      nums: { x: v, w: W.w },
    };
  };
  const rows: ChainRow[] =
    to === 'Out'
      ? [{ label: '', terms: [lossTerm, wrtW()], product: 0 }]
      : pathsToOut(net, to).map((path) => {
          // path = [to, …, last hidden]; walk back from the loss.
          const last = path[path.length - 1];
          const terms: Term[] = [lossTerm, outW(last)];
          for (let k = path.length - 1; k >= 0; k--) {
            terms.push(act(path[k]));
            if (k > 0) terms.push(between(path[k - 1], path[k]));
          }
          terms.push(wrtW());
          return { label: path.length > 1 ? `through ${path.slice(1).join(', ')}` : '', terms, product: 0 };
        });
  rows.forEach((r) => (r.product = prod(r.terms)));
  return {
    lhs: {
      num: sym.L,
      den: sym.w(),
      meaning: `How much this house's loss changes when the weight from ${from} to ${to} changes slightly: its gradient.`,
    },
    rows,
    total: rows.reduce((s, r) => s + r.product, 0),
  };
}

/** Every weight of a network, as [from, to] pairs, layer by layer. */
export function allWeights(net: NetId): [string, string][] {
  const L = NODES[net];
  return L.slice(1).flatMap((ids, l) =>
    ids.flatMap((to) => L[l].map((from) => [from, to] as [string, string])),
  );
}

/** Every node and connection on a weight's paths to the loss: the weight's source, the weight, and onwards. */
export function chainMarks(chain: Chain, from?: string): string[] {
  const s = new Set<string>(from ? [from] : []);
  chain.rows.forEach((r) => r.terms.forEach((t) => t.marks.forEach((m) => s.add(m))));
  return [...s];
}

/** The nodes and connections of one path (row) of a weight's chain. */
export function rowMarks(row: ChainRow, from?: string): string[] {
  const s = new Set<string>(from ? [from] : []);
  row.terms.forEach((t) => t.marks.forEach((m) => s.add(m)));
  return [...s];
}
