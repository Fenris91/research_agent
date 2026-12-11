// Agent suggestions for the workspace document.
//
// A suggestion is a pair of marks sharing one id: `deletion` on the text the
// agent wants gone and `insertion` on the text it wants added. Both stay in
// the document until the person accepts or rejects them, so a pending
// suggestion survives autosave and reload.
//
// Accept = drop the deleted text, keep the inserted text.
// Reject = drop the inserted text, keep the deleted text.

import { Extension, Mark } from '@tiptap/core'
import { closeHistory } from '@tiptap/pm/history'
import { DOMParser as PMDOMParser, Fragment } from '@tiptap/pm/model'
import { Plugin, PluginKey } from '@tiptap/pm/state'
import { Decoration, DecorationSet } from '@tiptap/pm/view'

const INS = 'insertion'
const DEL = 'deletion'
const WORD_CHAR = /[\p{L}\p{N}_'’-]/u

function suggestionMark(name, tag, inclusive) {
  return Mark.create({
    name,
    inclusive,
    addAttributes() {
      return {
        id: {
          default: null,
          parseHTML: (el) => el.getAttribute('data-suggestion'),
          renderHTML: (attrs) => ({ 'data-suggestion': attrs.id }),
        },
      }
    },
    parseHTML() {
      // Priority beats StarterKit's strike rule, which also claims <del>.
      return [{ tag: `${tag}[data-suggestion]`, priority: 100 }]
    },
    renderHTML({ HTMLAttributes }) {
      return [tag, { ...HTMLAttributes, class: `sg sg-${tag}` }, 0]
    },
  })
}

// Typing at the edge of proposed text extends it; typing next to struck text does not.
export const Insertion = suggestionMark(INS, 'ins', true)
export const Deletion = suggestionMark(DEL, 'del', false)

// ---------------------------------------------------------------------------
// Pure helpers on nodes

function pendingMark(node, name) {
  return node.marks.find((m) => m.type.name === name)
}

/** Add `mark` to every inline node under `node` whose parent allows it. */
function markAll(node, mark, parentAllows = true) {
  if (node.isInline) {
    return parentAllows ? node.mark(mark.addToSet(node.marks)) : node
  }
  const allows = node.type.allowsMarkType(mark.type)
  const children = []
  node.forEach((child) => children.push(markAll(child, mark, allows)))
  return node.copy(Fragment.fromArray(children))
}

function markFragment(fragment, mark, parentAllows = true) {
  const children = []
  fragment.forEach((child) => children.push(markAll(child, mark, parentAllows)))
  return Fragment.fromArray(children)
}

/**
 * The node as it would read once pending suggestions are resolved.
 * resolve = 'accept' keeps insertions and drops deletions; 'reject' is the reverse.
 */
export function resolvePending(node, resolve) {
  const dropName = resolve === 'accept' ? DEL : INS
  const keepName = resolve === 'accept' ? INS : DEL
  const walk = (n) => {
    if (n.isInline) {
      if (pendingMark(n, dropName)) return null
      const keep = pendingMark(n, keepName)
      return keep ? n.mark(keep.removeFromSet(n.marks)) : n
    }
    const children = []
    n.forEach((child) => {
      const next = walk(child)
      if (next) children.push(next)
    })
    return n.copy(Fragment.fromArray(children))
  }
  return walk(node)
}

function hasPending(node) {
  let found = false
  node.descendants((n) => {
    if (found) return false
    if (n.isInline && (pendingMark(n, INS) || pendingMark(n, DEL))) found = true
    return !found
  })
  return found
}

/** Id of the insertion covering every inline node in `node`, or null. */
function whollyInsertedId(node) {
  let id = null
  let all = true
  let any = false
  node.descendants((n) => {
    if (!n.isInline) return true
    any = true
    const mark = pendingMark(n, INS)
    if (!mark) all = false
    else if (id === null) id = mark.attrs.id
    return false
  })
  return any && all ? id : null
}

/** Inline ranges carrying the given suggestion mark, merged per textblock. */
function suggestionRanges(doc, name, id) {
  const ranges = []
  doc.descendants((node, pos) => {
    if (!node.isInline) return true
    const mark = pendingMark(node, name)
    if (mark && (id == null || mark.attrs.id === id)) {
      const last = ranges[ranges.length - 1]
      if (last && last.to === pos && last.id === mark.attrs.id) last.to = pos + node.nodeSize
      else ranges.push({ from: pos, to: pos + node.nodeSize, id: mark.attrs.id })
    }
    return false
  })
  return ranges
}

export function pendingIds(doc) {
  const ids = []
  for (const name of [INS, DEL]) {
    for (const range of suggestionRanges(doc, name, null)) {
      if (!ids.includes(range.id)) ids.push(range.id)
    }
  }
  return ids
}

/**
 * Delete an inline range. When it is the whole content of its textblock the
 * block goes too, and so does any ancestor that would be left with nothing.
 */
function deleteInlineRange(tr, from, to) {
  const $from = tr.doc.resolve(from)
  const $to = tr.doc.resolve(to)
  const wholeBlock =
    $from.sameParent($to) && $from.parentOffset === 0 && $to.parentOffset === $to.parent.content.size
  if (!wholeBlock) {
    tr.delete(from, to)
    return
  }
  let depth = $from.depth
  while (depth > 1 && $from.node(depth - 1).childCount === 1) depth -= 1
  if (depth === 0 || (depth === 1 && tr.doc.childCount === 1)) {
    // Never empty the document: leave the block, clear its text.
    tr.delete(from, to)
    return
  }
  tr.delete($from.before(depth), $from.after(depth))
}

function removeRanges(tr, name, id) {
  const ranges = suggestionRanges(tr.doc, name, id)
  for (let i = ranges.length - 1; i >= 0; i -= 1) {
    deleteInlineRange(tr, ranges[i].from, ranges[i].to)
  }
}

function unmark(tr, schema, name, id) {
  for (const range of suggestionRanges(tr.doc, name, id)) {
    tr.removeMark(range.from, range.to, schema.marks[name])
  }
}

// ---------------------------------------------------------------------------
// Resolving suggestions

function resolveInto(tr, schema, id, accept) {
  unmark(tr, schema, accept ? INS : DEL, id)
  removeRanges(tr, accept ? DEL : INS, id)
}

/** Accept or reject one suggestion as a single undo step. */
export function resolveSuggestion(view, id, accept) {
  const tr = closeHistory(view.state.tr)
  resolveInto(tr, view.state.schema, id, accept)
  if (!tr.docChanged) return false
  view.dispatch(tr.setMeta('suggestion', accept ? 'accept' : 'reject'))
  return true
}

/** Accept or reject every pending suggestion as a single undo step. */
export function resolveAll(view, accept) {
  const ids = pendingIds(view.state.doc)
  if (!ids.length) return 0
  const tr = closeHistory(view.state.tr)
  for (const id of ids) resolveInto(tr, view.state.schema, id, accept)
  view.dispatch(tr.setMeta('suggestion', accept ? 'accept' : 'reject'))
  return ids.length
}

// ---------------------------------------------------------------------------
// Applying the agent's edit operations

function parseBlocks(schema, html) {
  // DOMParser documents are inert: nothing in the agent's HTML loads or runs.
  const body = new window.DOMParser().parseFromString(html || '', 'text/html').body
  const doc = PMDOMParser.fromSchema(schema).parse(body)
  const blocks = []
  doc.forEach((node) => {
    if (node.content.size > 0 || node.isLeaf) blocks.push(node)
  })
  return blocks
}

function leafText(node) {
  return node.textBetween(0, node.content.size, undefined, '￼')
}

/** Mark only the changed span of a textblock, widened to whole words. */
function diffTextblock(tr, oldNode, pos, newNode, marks) {
  let start = oldNode.content.findDiffStart(newNode.content)
  if (start == null) return false
  let { a: endA, b: endB } = oldNode.content.findDiffEnd(newNode.content)
  const overlap = start - Math.min(endA, endB)
  if (overlap > 0) {
    endA += overlap
    endB += overlap
  }
  const oldText = leafText(oldNode)
  while (start > 0 && WORD_CHAR.test(oldText[start - 1])) start -= 1
  while (endA < oldText.length && WORD_CHAR.test(oldText[endA])) {
    endA += 1
    endB += 1
  }
  const base = pos + 1
  if (endA > start) tr.addMark(base + start, base + endA, marks.del)
  if (endB > start) {
    tr.insert(base + endA, markFragment(newNode.content.cut(start, endB), marks.ins))
  }
  return true
}

/** Show `newNode` as a suggested replacement for `oldNode` at `pos`. */
function diffNode(tr, oldNode, pos, newNode, marks) {
  if (oldNode.eq(newNode)) return false
  const sameShape = oldNode.sameMarkup(newNode)
  if (sameShape && oldNode.isTextblock && oldNode.type.allowsMarkType(marks.ins.type)) {
    return diffTextblock(tr, oldNode, pos, newNode, marks)
  }
  if (sameShape && !oldNode.isLeaf && oldNode.childCount === newNode.childCount) {
    // Same structure (a list with the same number of items, say): recurse so
    // only the children that differ are marked. Last child first keeps
    // earlier positions valid.
    const offsets = []
    oldNode.forEach((_child, offset) => offsets.push(offset))
    let changed = false
    for (let i = oldNode.childCount - 1; i >= 0; i -= 1) {
      changed = diffNode(tr, oldNode.child(i), pos + 1 + offsets[i], newNode.child(i), marks) || changed
    }
    return changed
  }
  const steps = tr.steps.length
  tr.insert(pos + oldNode.nodeSize, markAll(newNode, marks.ins))
  if (tr.steps.length === steps) return false // the new node does not fit here
  tr.addMark(pos, pos + oldNode.nodeSize, marks.del)
  return true
}

const OP_ORDER = { insert_after: 0, replace: 1, delete: 1 }

/**
 * Turn the agent's edit operations into pending suggestions.
 *
 * `snapshot` is what the agent was shown: `{ blocks: [{ pos, node }], mapping }`
 * where `mapping` has collected every document change since. An operation whose
 * block was edited or removed in the meantime is skipped, never guessed at.
 *
 * Returns `{ applied, skipped }`; nothing here enters the undo history, so
 * Ctrl+Z keeps undoing the person's own typing.
 */
export function applyOps(view, snapshot, ops, turnId) {
  const { state } = view
  const { schema } = state
  const tr = state.tr
  const skipped = []
  let applied = 0

  const ordered = ops
    .map((op, index) => ({ ...op, index }))
    .sort((a, b) => b.block - a.block || OP_ORDER[a.op] - OP_ORDER[b.op] || b.index - a.index)

  for (const op of ordered) {
    const id = `${turnId}-${op.index + 1}`
    const marks = {
      ins: schema.marks[INS].create({ id }),
      del: schema.marks[DEL].create({ id }),
    }

    if (op.op === 'insert_after' && op.block === 0) {
      const blocks = parseBlocks(schema, op.html)
      if (!blocks.length) continue
      tr.insert(0, Fragment.fromArray(blocks.map((node) => markAll(node, marks.ins))))
      applied += 1
      continue
    }

    const snap = snapshot.blocks[op.block - 1]
    if (!snap) {
      skipped.push({ op, reason: 'unknown-block' })
      continue
    }
    const mapped = snapshot.mapping.mapResult(snap.pos, 1)
    const live = mapped.deleted ? null : state.doc.nodeAt(mapped.pos)
    if (!live) {
      skipped.push({ op, reason: 'removed' })
      continue
    }
    const pos = mapped.pos

    if (op.op === 'insert_after') {
      const blocks = parseBlocks(schema, op.html)
      if (!blocks.length) continue
      // New text goes above an empty line rather than below it, so a blank
      // document does not keep a blank first line.
      const blank = live.isTextblock && live.content.size === 0
      tr.insert(blank ? pos : pos + live.nodeSize, Fragment.fromArray(blocks.map((node) => markAll(node, marks.ins))))
      applied += 1
      continue
    }

    if (!live.eq(snap.node)) {
      skipped.push({ op, reason: 'edited' })
      continue
    }

    const blocks = op.op === 'replace' ? parseBlocks(schema, op.html) : []

    // A new proposal for a block replaces whatever was pending there.
    let current = live
    const insertedId = whollyInsertedId(live)
    if (insertedId !== null) {
      // The block is itself still a proposal: swap the proposal.
      const again = schema.marks[INS].create({ id: insertedId })
      tr.replaceWith(pos, pos + live.nodeSize, Fragment.fromArray(blocks.map((node) => markAll(node, again))))
      applied += 1
      continue
    }
    if (hasPending(live)) {
      current = resolvePending(live, 'reject')
      tr.replaceWith(pos, pos + live.nodeSize, current)
    }

    if (!blocks.length) {
      if (current.textContent.length === 0) {
        skipped.push({ op, reason: 'empty' })
        continue
      }
      tr.addMark(pos, pos + current.nodeSize, marks.del)
      applied += 1
      continue
    }

    // Extra blocks go in first, behind the block being replaced.
    const [first, ...rest] = blocks
    if (rest.length) {
      tr.insert(pos + current.nodeSize, Fragment.fromArray(rest.map((node) => markAll(node, marks.ins))))
    }
    const changed = diffNode(tr, current, pos, first, marks)
    if (changed || rest.length) applied += 1
    else skipped.push({ op, reason: 'unchanged' })
  }

  if (tr.docChanged) {
    view.dispatch(tr.setMeta('addToHistory', false).setMeta('suggestion', 'propose'))
  }
  return { applied, skipped }
}

/**
 * Insert agent-written HTML as one suggestion: after the block holding the
 * cursor, or at the end of the document when `atEnd` is set.
 */
export function proposeInsert(view, html, id, { atEnd = false } = {}) {
  const { state } = view
  const blocks = parseBlocks(state.schema, html)
  if (!blocks.length) return false
  const mark = state.schema.marks[INS].create({ id })
  const { $to } = state.selection
  let pos = !atEnd && $to.depth > 0 ? $to.after(1) : state.doc.content.size
  const last = state.doc.lastChild
  if (pos === state.doc.content.size && last && last.isTextblock && last.content.size === 0) {
    // Keep the empty trailing paragraph at the bottom.
    pos -= last.nodeSize
  }
  const tr = state.tr.insert(pos, Fragment.fromArray(blocks.map((node) => markAll(node, mark))))
  view.dispatch(tr.setMeta('addToHistory', false).setMeta('suggestion', 'propose').scrollIntoView())
  return true
}

// ---------------------------------------------------------------------------
// In-document accept / reject controls

function controls(view, id) {
  const wrap = document.createElement('span')
  wrap.className = 'sg-controls'
  wrap.contentEditable = 'false'
  for (const [action, label, title] of [
    ['accept', '✓', 'Accept this suggestion'],
    ['reject', '✕', 'Reject this suggestion'],
  ]) {
    const button = document.createElement('button')
    button.type = 'button'
    button.className = `sg-btn sg-${action}`
    button.dataset.suggestionAction = action
    button.dataset.suggestionId = id
    button.textContent = label
    button.title = title
    button.setAttribute('aria-label', title)
    // Keep the caret where it is; act on click so keyboard activation works too.
    button.addEventListener('mousedown', (event) => event.preventDefault())
    button.addEventListener('click', () => resolveSuggestion(view, id, action === 'accept'))
    wrap.appendChild(button)
  }
  return wrap
}

const controlsKey = new PluginKey('suggestionControls')

/** One ✓ / ✕ pair after the last piece of every pending suggestion. */
export const SuggestionControls = Extension.create({
  name: 'suggestionControls',
  addProseMirrorPlugins() {
    return [
      new Plugin({
        key: controlsKey,
        props: {
          decorations(state) {
            const ends = new Map()
            for (const name of [INS, DEL]) {
              for (const range of suggestionRanges(state.doc, name, null)) {
                ends.set(range.id, Math.max(ends.get(range.id) || 0, range.to))
              }
            }
            const widgets = []
            for (const [id, pos] of ends) {
              widgets.push(
                Decoration.widget(pos, (view) => controls(view, id), {
                  side: 1,
                  key: `sg-${id}`,
                  ignoreSelection: true,
                  stopEvent: () => true,
                }),
              )
            }
            return DecorationSet.create(state.doc, widgets)
          },
        },
      }),
    ]
  },
})

const holdKey = new PluginKey('selectionHold')

/** Keep the selection visible while the person is typing in the chat box. */
export const SelectionHold = Extension.create({
  name: 'selectionHold',
  addProseMirrorPlugins() {
    return [
      new Plugin({
        key: holdKey,
        state: {
          init: () => false,
          apply: (tr, value) => {
            const meta = tr.getMeta(holdKey)
            return meta === undefined ? value : meta
          },
        },
        props: {
          decorations(state) {
            const { from, to } = state.selection
            if (!holdKey.getState(state) || from === to) return null
            return DecorationSet.create(state.doc, [Decoration.inline(from, to, { class: 'sel-hold' })])
          },
          handleDOMEvents: {
            blur(view) {
              view.dispatch(view.state.tr.setMeta(holdKey, true).setMeta('addToHistory', false))
              return false
            },
            focus(view) {
              view.dispatch(view.state.tr.setMeta(holdKey, false).setMeta('addToHistory', false))
              return false
            },
          },
        },
      }),
    ]
  },
})
