import {ASTRONOMY_TERMS} from './astronomy-terms-data.js';

const aliases = new Map();
for (const term of ASTRONOMY_TERMS) {
  for (const name of [term.zh, ...(term.aliases ?? [])]) {
    if (!aliases.has(name)) aliases.set(name, term);
  }
}
const escapePattern = value => value.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
const pattern = new RegExp([...aliases.keys()].sort((a, b) => b.length - a.length).map(escapePattern).join('|'), 'g');
const rendered = new WeakMap();
const cache = new Map();
const englishPresent = (text, en) => new RegExp(`(^|[^a-zA-Z0-9])${escapePattern(en)}($|[^a-zA-Z0-9])`, 'i').test(text);

function pieces(value, context = value) {
  const text = String(value ?? '');
  const result = [], seen = new Set();
  let end = 0;
  for (const match of text.matchAll(pattern)) {
    const term = aliases.get(match[0]);
    // Do not repeat English already present in the source or expand a nested term.
    if (seen.has(term.en) || englishPresent(String(context), term.en)) continue;
    seen.add(term.en);
    result.push(text.slice(end, match.index), {zh: match[0], en: term.en});
    end = match.index + match[0].length;
  }
  result.push(text.slice(end));
  return result;
}

export function englishNames(value) {
  const names = new Set();
  for (const match of String(value ?? '').matchAll(pattern)) names.add(aliases.get(match[0]).en);
  return [...names].join(' · ');
}

export function bilingualLabel(value) {
  const text = String(value ?? '');
  if (cache.has(text)) return cache.get(text);
  const result = pieces(text).map(piece => typeof piece === 'string' ? piece : `${piece.zh} (${piece.en})`).join('');
  // Changing simulation readouts must not grow a per-frame text cache forever.
  if (result !== text) {
    if (cache.size >= 1000) cache.delete(cache.keys().next().value);
    cache.set(text, result);
  }
  return result;
}

function fragment(doc, parts) {
  const output = doc.createDocumentFragment();
  for (const part of parts) {
    if (typeof part === 'string') { output.append(doc.createTextNode(part)); continue; }
    const term = doc.createElement('span');
    term.className = 'astronomy-term';
    term.append(doc.createTextNode(part.zh));
    const english = doc.createElement('span');
    english.className = 'english-name';
    english.lang = 'en';
    english.textContent = ` (${part.en})`;
    term.append(english);
    output.append(term);
  }
  return output;
}

/** Keep source text separate from presentation, including frequently updated labels. */
export function annotateText(element, value) {
  if (!element) return;
  const source = String(value ?? '');
  const previous = rendered.get(element);
  if (previous?.source === source && previous.output === element.textContent) return;
  if (element.matches('option, optgroup')) {
    element.textContent = bilingualLabel(source);
  } else if (element.classList.contains('position-marker')) {
    const english = englishNames(source);
    const zh = element.ownerDocument.createElement('span');
    zh.className = 'marker-name';
    zh.dataset.englishSkip = '';
    zh.textContent = source;
    element.replaceChildren(zh);
    if (english && !englishPresent(source, english)) {
      const en = element.ownerDocument.createElement('span');
      en.className = 'english-name marker-english';
      en.lang = 'en';
      en.textContent = english;
      element.append(en);
    }
    element.title = bilingualLabel(source);
  } else {
    element.replaceChildren(fragment(element.ownerDocument, pieces(source)));
  }
  rendered.set(element, {source, output: element.textContent});
}

const skipSelector = 'script,style,textarea,input,code,pre,svg,[contenteditable],.astronomy-term,.english-name,[data-english-skip],#sky-catalog-license,#primary-navigation,#navigation-menu';

/** Annotate static copy and event-driven panel updates, never frame/style attributes. */
export function installEnglishAnnotations(root) {
  const doc = root.ownerDocument;
  function visit(node) {
    const parent = node.nodeType === 1 ? node : node.parentElement;
    if (!parent || parent.closest(skipSelector)) return;
    if (node.nodeType === 3) {
      if (!node.data.trim()) return;
      if (parent.classList.contains('position-marker')) { annotateText(parent, parent.textContent); return; }
      if (parent.matches('option')) {
        const output = bilingualLabel(node.data);
        if (node.data !== output) node.data = output;
        return;
      }
      // A paragraph displays each English term once, including across inline tags.
      const context = parent.closest('p, h1, h2, h3, button, label, dt, dd') ?? parent;
      const parts = pieces(node.data, context.textContent);
      if (parts.some(part => typeof part !== 'string')) node.replaceWith(fragment(doc, parts));
      return;
    }
    if (node.nodeType !== 1) return;
    if (node.classList.contains('position-marker')) { annotateText(node, node.textContent); return; }
    for (const child of [...node.childNodes]) visit(child);
  }
  visit(root);
  const observer = new MutationObserver(records => {
    for (const record of records) {
      if (record.type === 'characterData') visit(record.target);
      else for (const node of record.addedNodes) if (node.isConnected) visit(node);
    }
  });
  observer.observe(root, {subtree: true, childList: true, characterData: true});
  return () => observer.disconnect();
}
