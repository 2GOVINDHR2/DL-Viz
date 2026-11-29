/**
 * Level 1, Orientation: the three definitions are the approved wording, each with its example set apart, its key
 * phrase emphasised, and the diagram's caption guarding against "all AI is ML" and "all ML is deep learning".
 */
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { Orientation } from '../../src/learn/pages/Orientation';

const APPROVED = {
  ai: {
    meaning:
      'Artificial Intelligence is about making computers perform tasks that are typically associated with human intelligence.',
    example:
      'For example, a computer that can play chess, recognize faces, or respond to spoken commands is using AI to make decisions or respond to information.',
    key: 'perform tasks that are typically associated with human intelligence',
  },
  ml: {
    meaning:
      'Machine Learning is a way of teaching computers to learn patterns from examples instead of requiring humans to manually define every rule.',
    example:
      'For example, if we show a computer thousands of pictures labelled as cats and dogs, it can learn to distinguish between them and classify new pictures it has never seen before.',
    key: 'learn patterns from examples',
  },
  dl: {
    meaning:
      'Deep Learning is a type of machine learning that uses neural networks made up of multiple layers to learn complex patterns from data. These layers can help the network learn increasingly useful representations.',
    example:
      'For example, when identifying a cat in an image, a deep learning network may learn to detect simple patterns such as edges and textures, which can be combined into more complex features that help it recognize the animal.',
    key: 'neural networks made up of multiple layers to learn complex patterns',
  },
};

const html = renderToStaticMarkup(createElement(Orientation));
const plain = (h: string) =>
  h
    .replace(/<[^>]+>/g, '')
    .replace(/&#x27;|&#39;/g, "'")
    .replace(/&quot;/g, '"')
    .replace(/&amp;/g, '&')
    .replace(/\s+/g, ' ')
    .trim();
/** The inner HTML of the first `<tag class="…cls…">` in `h`. */
const inner = (h: string, tag: string, cls: string): string => {
  const open = new RegExp(`<${tag}[^>]*class="[^"]*\\b${cls}\\b[^"]*"[^>]*>`).exec(h);
  if (!open) return '';
  const start = open.index + open[0].length;
  return h.slice(start, h.indexOf(`</${tag}>`, start));
};
const card = (term: string) => {
  const at = html.indexOf(`data-term="${term}"`);
  return at < 0 ? '' : html.slice(at, html.indexOf('</dd>', at));
};

describe('Orientation definitions', () => {
  for (const [term, want] of Object.entries(APPROVED))
    it(`${term}: the approved definition and example, separately, with the key phrase emphasised`, () => {
      const c = card(term);
      const meaning = inner(c, 'p', 'lv-or-meaning');
      expect(plain(meaning)).toBe(want.meaning);
      expect(plain(inner(c, 'p', 'lv-or-example'))).toBe(want.example);
      expect(plain(/<strong>([\s\S]*?)<\/strong>/.exec(meaning)![1])).toBe(want.key);
    });

  it('the terms appear in nesting order, and the diagram says neither inclusion is total', () => {
    expect([...html.matchAll(/data-term="(\w+)"/g)].map((m) => m[1])).toEqual(['ai', 'ml', 'dl']);
    const caption = plain(inner(html, 'figcaption', 'lv-or-caption'));
    expect(caption).toContain('Some AI follows rules written by people instead of learning from examples');
    expect(caption).toContain('some machine learning does not use deep neural networks');
    expect(plain(/<title[^>]*>([\s\S]*?)<\/title>/.exec(html)![1])).toContain(
      'deep learning sits inside machine learning',
    );
  });
});
