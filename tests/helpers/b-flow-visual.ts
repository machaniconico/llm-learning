import { expect, type Page } from '@playwright/test';
import { THEME_KEY } from './b-flow';

/** Sets the persisted theme before any page script runs (the 1A storage key). */
export async function presetTheme(page: Page, theme: 'light' | 'dark'): Promise<void> {
  await page.addInitScript(
    ([key, value]) => {
      window.localStorage.setItem(key as string, value as string);
    },
    [THEME_KEY, theme],
  );
}

/** Returns human-readable findings for the anti-slop and layout rules. Empty means clean. */
export async function collectFindings(page: Page): Promise<string[]> {
  return page.evaluate(() => {
    const out: string[] = [];
    const emojiRe = /[\u{1F000}-\u{1FAFF}\u{2600}-\u{27BF}\u{FE0F}\u{20E3}]|\p{Emoji_Presentation}/u;

    const clone = document.body.cloneNode(true) as HTMLElement;
    clone.querySelectorAll('script, style, noscript').forEach((n) => n.remove());
    const text = clone.textContent ?? '';
    if (text.includes('\u2014')) out.push('em dash in text');
    const emoji = emojiRe.exec(text);
    if (emoji !== null) out.push(`emoji in text: ${emoji[0]}`);

    const attrNames = ['alt', 'title', 'aria-label', 'placeholder'];
    document.querySelectorAll('*').forEach((el) => {
      for (const a of attrNames) {
        const v = el.getAttribute(a);
        if (v === null) continue;
        if (v.includes('\u2014')) out.push(`em dash in ${a}`);
        if (emojiRe.test(v)) out.push(`emoji in ${a}`);
      }
    });

    const families = new Set<string>();
    document.body.querySelectorAll('*').forEach((el) => families.add(getComputedStyle(el).fontFamily));
    for (const fam of families) {
      for (const part of fam.split(',')) {
        if (part.replace(/["']/g, '').trim().toLowerCase() === 'inter') out.push(`font Inter in ${fam}`);
      }
    }
    for (const face of Array.from(document.fonts)) {
      if (face.family.replace(/["']/g, '').trim().toLowerCase() === 'inter') out.push('FontFace Inter');
    }

    const root = document.documentElement;
    if (root.scrollWidth > window.innerWidth + 1) out.push(`horizontal scroll ${root.scrollWidth} > ${window.innerWidth}`);

    document.querySelectorAll('svg.lucide').forEach((svg) => {
      const w = parseFloat(getComputedStyle(svg).strokeWidth);
      if (w !== 1.5) out.push(`lucide stroke ${w}`);
    });
    document.querySelectorAll('[data-radius="panel"]').forEach((el) => {
      if (getComputedStyle(el).borderTopLeftRadius !== '6px') out.push('panel radius is not 6px');
    });
    document.querySelectorAll('[data-radius="control"]').forEach((el) => {
      if (getComputedStyle(el).borderTopLeftRadius !== '4px') out.push('control radius is not 4px');
    });
    document.querySelectorAll('button').forEach((el) => {
      const r = el.getBoundingClientRect();
      if (r.width === 0 || r.height === 0 || el.hasAttribute('data-radius-exempt')) return;
      if (getComputedStyle(el).borderTopLeftRadius !== '4px') out.push(`button radius ${getComputedStyle(el).borderTopLeftRadius}`);
    });
    document.querySelectorAll('[data-metric]').forEach((el) => {
      if (!getComputedStyle(el).fontVariantNumeric.includes('tabular-nums')) out.push('metric without tabular-nums');
    });
    document.querySelectorAll('.katex-error').forEach(() => out.push('katex error'));
    document.querySelectorAll('img').forEach((img) => {
      if (!img.hasAttribute('alt')) out.push(`img without alt ${img.getAttribute('src') ?? ''}`);
    });
    return out;
  });
}

export async function expectImagesLoaded(page: Page): Promise<void> {
  const imgs = page.locator('img');
  const n = await imgs.count();
  for (let i = 0; i < n; i += 1) {
    const img = imgs.nth(i);
    await img.scrollIntoViewIfNeeded().catch(() => undefined);
    await expect
      .poll(async () => img.evaluate((el) => (el as HTMLImageElement).complete && (el as HTMLImageElement).naturalWidth > 0), {
        message: `image ${i} loads`,
      })
      .toBe(true);
  }
}
