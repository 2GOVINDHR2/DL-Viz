/**
 * Stage 2, Section 5 (ADR-125): every relationship a backward-pass card writes out holds for the engine's own
 * numbers, for every house: ∂L/∂ŷ = 2(ŷ − y); ∂L/∂a_G = ∂L/∂ŷ × w(G→Out); ∂L/∂z = ∂L/∂a × a(1 − a);
 * ∂L/∂a_H = Σ_G ∂L/∂z_G × w(H→G); ∂L/∂w(i→j) = ∂L/∂z_j × a_i. And inspecting changes no parameter.
 */
import { describe, expect, it } from 'vitest';
import { HOUSES, START_NETS, getNet } from '../../src/learn/learning/experiment';
import { traceHouse } from '../../src/learn/learning/gradients';

const net = START_NETS.n2221;
const [L1, L2, L3] = net;

describe('the backward pass the cards write out', () => {
  for (const h of HOUSES)
    it(`${h.area} m²: every card's formula gives the engine's value`, () => {
      const t = traceHouse(net, h);
      const aH = t.layers[0].a;
      const aG = t.layers[1].a;
      expect(t.dyhat).toBeCloseTo(2 * (t.yhat - h.actual), 10);
      for (let k = 0; k < 2; k++) {
        expect(t.back[2].dIn[k]).toBeCloseTo(t.dyhat * L3.w[0][k], 9);
        expect(t.back[1].dz[k]).toBeCloseTo(t.back[2].dIn[k] * aG[k] * (1 - aG[k]), 9);
      }
      for (let j = 0; j < 2; j++) {
        const parts = [0, 1].map((q) => t.back[1].dz[q] * L2.w[q][j]);
        expect(t.back[1].dIn[j]).toBeCloseTo(parts[0] + parts[1], 9);
        expect(t.back[0].dz[j]).toBeCloseTo(t.back[1].dIn[j] * aH[j] * (1 - aH[j]), 9);
      }
      // The ten weights: ∂L/∂z at the destination times the value at the source.
      for (let j = 0; j < 2; j++)
        for (let i = 0; i < 2; i++) expect(t.back[0].dw[j][i]).toBeCloseTo(t.back[0].dz[j] * t.x[i], 9);
      for (let q = 0; q < 2; q++)
        for (let i = 0; i < 2; i++) expect(t.back[1].dw[q][i]).toBeCloseTo(t.back[1].dz[q] * aH[i], 9);
      for (let k = 0; k < 2; k++) expect(t.back[2].dw[0][k]).toBeCloseTo(t.dyhat * aG[k], 9);
      // Forward values the forward-pass cards write: z = Σ w·a + b, a = σ(z), ŷ linear, L squared.
      for (let j = 0; j < 2; j++) {
        expect(t.layers[0].z[j]).toBeCloseTo(L1.w[j][0] * t.x[0] + L1.w[j][1] * t.x[1] + L1.b[j], 10);
        expect(t.layers[1].z[j]).toBeCloseTo(L2.w[j][0] * aH[0] + L2.w[j][1] * aH[1] + L2.b[j], 10);
      }
      expect(t.yhat).toBeCloseTo(L3.w[0][0] * aG[0] + L3.w[0][1] * aG[1] + L3.b[0], 10);
      expect(t.loss).toBeCloseTo((t.yhat - h.actual) ** 2, 10);
    });

  it('computing traces leaves the network’s parameters as they were', () => {
    const before = JSON.stringify(getNet('n2221'));
    for (const h of HOUSES) traceHouse(getNet('n2221'), h);
    expect(JSON.stringify(getNet('n2221'))).toBe(before);
    expect(getNet('n2221')).toEqual(START_NETS.n2221);
  });
});
