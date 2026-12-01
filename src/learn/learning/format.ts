/** Number formatting for the Learning phase (ADR-120): prices in lakh, squared errors in lakh². */
const trim = (v: number, d: number) => {
  const s = (Math.round(v * 10 ** d) / 10 ** d).toFixed(d).replace(/\.?0+$/, '');
  return s === '-0' ? '0' : s.replace('-', '−');
};
/** A price or an error in lakh: "₹45 lakh" style numbers without the unit (up to 2 decimals). */
export const lakh = (v: number) => trim(v, 2);
/** A signed value with an explicit sign: +5, −5, 0. */
export const signed = (v: number) => (v > 0 ? `+${trim(v, 2)}` : trim(v, 2));
/** A squared quantity (up to 2 decimals). */
export const sq = (v: number) => trim(v, 2);
