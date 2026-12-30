export type Document = { pages: string[]; current: number; pdf?: string };
export const empty: Document = { pages: [], current: 0 };

export type Action =
  | { type: 'add'; pages: string[] }
  | { type: 'select'; index: number }
  | { type: 'move'; by: -1 | 1 }
  | { type: 'remove' }
  | { type: 'exported'; pdf: string }
  | { type: 'reset' };

// Only changes to the page list invalidate the cached PDF. A cancelled capture
// or share leaves the current selection and document available for retry.
export function update(doc: Document, action: Action): Document {
  const { current, pages } = doc;
  switch (action.type) {
    case 'add':
      return action.pages.length
        ? { pages: pages.concat(action.pages), current: pages.length }
        : doc;
    case 'select':
      return pages[action.index] ? { ...doc, current: action.index } : doc;
    case 'move': {
      const target = current + action.by;
      if (!pages[target]) return doc;
      const ordered = pages.slice();
      ordered.splice(target, 0, ...ordered.splice(current, 1));
      return { pages: ordered, current: target };
    }
    case 'remove': {
      const remaining = pages.filter((_, index) => index !== current);
      return remaining.length ? { pages: remaining, current: Math.min(current, remaining.length - 1) } : empty;
    }
    case 'exported':
      return { ...doc, pdf: action.pdf };
    case 'reset':
      return empty;
  }
}
