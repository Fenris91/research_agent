// Workspace shell: the document editor in the centre, wired to the htmx chat panel.

import { Editor } from '@tiptap/core'
import { CodeBlock } from '@tiptap/extension-code-block'
import { Placeholder } from '@tiptap/extensions'
import { DOMSerializer } from '@tiptap/pm/model'
import { Mapping } from '@tiptap/pm/transform'
import StarterKit from '@tiptap/starter-kit'
import TurndownService from 'turndown'

import {
  applyOps,
  Deletion,
  Insertion,
  pendingIds,
  proposeInsert,
  resolveAll,
  resolvePending,
  SelectionHold,
  SuggestionControls,
} from './suggestions.js'

const $ = (selector, root = document) => root.querySelector(selector)
const $$ = (selector, root = document) => Array.from(root.querySelectorAll(selector))

const SKIP_REASONS = {
  edited: 'you edited that passage while I was writing',
  removed: 'that passage is no longer in the document',
  'unknown-block': 'it pointed at a passage that does not exist',
  unchanged: 'it matched what is already there',
  empty: 'there was nothing there to remove',
}

// ---------------------------------------------------------------------------
// Editor

const root = $('#editor')
const docId = root.dataset.docId

const editor = new Editor({
  element: root,
  extensions: [
    StarterKit.configure({ codeBlock: false, link: { openOnClick: false } }),
    // Suggestions have to be able to mark code as well as prose.
    CodeBlock.extend({ marks: 'insertion deletion' }),
    Placeholder.configure({
      placeholder: 'Write here, or ask the agent to draft something…',
    }),
    Insertion,
    Deletion,
    SuggestionControls,
    SelectionHold,
  ],
  content: $('#doc-initial').dataset.html,
  editorProps: { attributes: { class: 'doc-body', 'aria-label': 'Document', spellcheck: 'true' } },
})

const turndown = new TurndownService({
  headingStyle: 'atx',
  bulletListMarker: '-',
  codeBlockStyle: 'fenced',
  emDelimiter: '*',
})

/** Markdown for one block, read as if every pending suggestion were accepted. */
function blockMarkdown(node) {
  const serializer = DOMSerializer.fromSchema(editor.schema)
  const holder = document.createElement('div')
  holder.appendChild(serializer.serializeNode(resolvePending(node, 'accept')))
  return turndown.turndown(holder).trim()
}

// What the agent was shown, per chat turn, kept in step with later edits.
const snapshots = new Map()
let editorTouched = false

function takeSnapshot(turn) {
  const blocks = []
  const sent = []
  editor.state.doc.forEach((node, pos, index) => {
    blocks.push({ pos, node })
    sent.push({ n: index + 1, md: blockMarkdown(node) })
  })
  snapshots.set(turn, { blocks, mapping: new Mapping() })
  return sent
}

function selectionInfo() {
  const { from, to, empty } = editor.state.selection
  if (empty) return null
  const text = editor.state.doc.textBetween(from, to, '\n').trim()
  if (!text) return null
  const blocks = []
  editor.state.doc.forEach((node, pos, index) => {
    if (pos < to && pos + node.nodeSize > from) blocks.push(index + 1)
  })
  return { text, blocks }
}

// ---------------------------------------------------------------------------
// Toolbar, suggestion count, selection chip

const COMMANDS = {
  undo: (chain) => chain.undo(),
  redo: (chain) => chain.redo(),
  bold: (chain) => chain.toggleBold(),
  italic: (chain) => chain.toggleItalic(),
  h1: (chain) => chain.toggleHeading({ level: 1 }),
  h2: (chain) => chain.toggleHeading({ level: 2 }),
  bullets: (chain) => chain.toggleBulletList(),
  numbers: (chain) => chain.toggleOrderedList(),
  quote: (chain) => chain.toggleBlockquote(),
}

const ACTIVE = {
  bold: () => editor.isActive('bold'),
  italic: () => editor.isActive('italic'),
  h1: () => editor.isActive('heading', { level: 1 }),
  h2: () => editor.isActive('heading', { level: 2 }),
  bullets: () => editor.isActive('bulletList'),
  numbers: () => editor.isActive('orderedList'),
  quote: () => editor.isActive('blockquote'),
}

for (const button of $$('[data-cmd]')) {
  button.addEventListener('mousedown', (event) => event.preventDefault())
  button.addEventListener('click', () => {
    COMMANDS[button.dataset.cmd](editor.chain().focus()).run()
  })
}

$('#accept-all').addEventListener('click', () => resolveAll(editor.view, true))
$('#reject-all').addEventListener('click', () => resolveAll(editor.view, false))

function refreshChrome() {
  for (const button of $$('[data-cmd]')) {
    const cmd = button.dataset.cmd
    if (ACTIVE[cmd]) button.classList.toggle('is-active', ACTIVE[cmd]())
    if (cmd === 'undo') button.disabled = !editor.can().undo()
    if (cmd === 'redo') button.disabled = !editor.can().redo()
  }
  const count = pendingIds(editor.state.doc).length
  $('#suggestion-bar').hidden = count === 0
  $('#suggestion-count').textContent = count === 1 ? '1 suggestion' : `${count} suggestions`

  const selection = selectionInfo()
  const chip = $('#selection-chip')
  chip.hidden = !selection
  if (selection) {
    const text = selection.text.replace(/\s+/g, ' ')
    $('#selection-text').textContent = text.length > 70 ? `${text.slice(0, 70)}…` : text
  }
}

$('#selection-clear').addEventListener('click', () => {
  editor.commands.setTextSelection(editor.state.selection.to)
})

// ---------------------------------------------------------------------------
// Autosave

const saveState = $('#save-state')
const titleInput = $('#doc-title')
let saveTimer = null
let saving = false
let dirty = false

async function save() {
  if (saving) {
    dirty = true
    return
  }
  saving = true
  dirty = false
  saveState.textContent = 'Saving…'
  try {
    const response = await fetch(`/api/docs/${docId}`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ title: titleInput.value, html: editor.getHTML() }),
    })
    if (!response.ok) throw new Error(`HTTP ${response.status}`)
    saveState.textContent = 'Saved'
    saveState.dataset.state = 'ok'
  } catch (error) {
    saveState.textContent = 'Not saved — will retry'
    saveState.dataset.state = 'error'
    dirty = true
  } finally {
    saving = false
    if (dirty) scheduleSave(3000)
  }
}

function scheduleSave(delay = 800) {
  saveState.textContent = 'Unsaved changes'
  saveState.dataset.state = 'pending'
  clearTimeout(saveTimer)
  saveTimer = setTimeout(save, delay)
}

titleInput.addEventListener('input', () => scheduleSave())
window.addEventListener('beforeunload', () => {
  if (saveTimer && saveState.dataset.state === 'pending') {
    navigator.sendBeacon(
      `/api/docs/${docId}/beacon`,
      new Blob([JSON.stringify({ title: titleInput.value, html: editor.getHTML() })], {
        type: 'application/json',
      }),
    )
  }
})

editor.on('transaction', ({ transaction }) => {
  if (transaction.docChanged) {
    for (const snapshot of snapshots.values()) snapshot.mapping.appendMapping(transaction.mapping)
    scheduleSave()
  }
  refreshChrome()
})
editor.on('focus', () => {
  editorTouched = true
})
refreshChrome()

// ---------------------------------------------------------------------------
// Chat panel (htmx owns the requests; this adds the document to them)

const composer = $('#composer')
const input = $('#chat-input')
const log = $('#chat-log')

function newTurnId() {
  const bytes = crypto.getRandomValues(new Uint8Array(6))
  return Array.from(bytes, (b) => b.toString(16).padStart(2, '0')).join('')
}

composer.addEventListener('htmx:configRequest', (event) => {
  const turn = newTurnId()
  const params = event.detail.parameters
  params.turn = turn
  params.doc_id = docId
  params.blocks = JSON.stringify(takeSnapshot(turn))
  const selection = selectionInfo()
  params.selection = selection ? JSON.stringify(selection) : ''
})

composer.addEventListener('htmx:beforeRequest', (event) => {
  if (!input.value.trim()) event.preventDefault()
})

composer.addEventListener('htmx:afterRequest', (event) => {
  if (event.detail.successful) {
    input.value = ''
    input.style.height = ''
    // The selection belonged to this message; do not carry it into the next one.
    if (!editor.state.selection.empty) editor.commands.setTextSelection(editor.state.selection.to)
  }
})

input.addEventListener('keydown', (event) => {
  if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
    event.preventDefault()
    composer.requestSubmit()
  }
})

input.addEventListener('input', () => {
  input.style.height = 'auto'
  input.style.height = `${Math.min(input.scrollHeight, 180)}px`
})

function describeResult({ applied, skipped }) {
  const parts = []
  if (applied) {
    parts.push(
      applied === 1
        ? 'Proposed 1 change in the document.'
        : `Proposed ${applied} changes in the document.`,
    )
  }
  for (const reason of new Set(skipped.map((item) => item.reason))) {
    const count = skipped.filter((item) => item.reason === reason).length
    parts.push(`Skipped ${count === 1 ? '1 change' : `${count} changes`}: ${SKIP_REASONS[reason] || reason}.`)
  }
  return parts.join(' ')
}

/** Apply edit operations that arrived with an agent reply. */
function applyArrivedOps() {
  for (const holder of $$('.doc-ops:not([data-applied])', log)) {
    holder.dataset.applied = 'true'
    const turn = holder.dataset.turn
    const result = $('.ops-result', holder.parentElement)
    const snapshot = snapshots.get(turn)
    snapshots.delete(turn)
    let summary
    if (!snapshot) {
      summary = 'These changes were written for an earlier state of the document, so none were applied.'
    } else {
      let ops = []
      try {
        ops = JSON.parse(holder.dataset.ops)
      } catch (error) {
        ops = []
      }
      summary = describeResult(applyOps(editor.view, snapshot, ops, turn))
      if (ops.length) showTab('document')
    }
    if (result && summary) {
      result.textContent = summary
      result.hidden = false
    }
  }
  log.scrollTop = log.scrollHeight
}

new MutationObserver(applyArrivedOps).observe(log, { childList: true, subtree: true })

// A turn that produced no edits still has to release its snapshot.
document.body.addEventListener('htmx:sseClose', (event) => {
  const turn = event.target.dataset?.turn
  if (turn) snapshots.delete(turn)
})

log.addEventListener('click', (event) => {
  const button = event.target.closest('[data-add-to-doc]')
  if (!button) return
  const answer = $('.msg-md', button.closest('.msg'))
  if (!answer) return
  if (proposeInsert(editor.view, answer.innerHTML, `add-${newTurnId()}`, { atEnd: !editorTouched })) {
    showTab('document')
    button.textContent = 'Added as a suggestion'
    button.disabled = true
  }
})

// ---------------------------------------------------------------------------
// Layout: centre tabs and the mirrored chat side

function showTab(name) {
  for (const tab of $$('[data-tab]')) {
    const selected = tab.dataset.tab === name
    tab.classList.toggle('is-active', selected)
    tab.setAttribute('aria-selected', String(selected))
  }
  for (const panel of $$('[data-panel]')) panel.hidden = panel.dataset.panel !== name
}

for (const tab of $$('[data-tab]')) tab.addEventListener('click', () => showTab(tab.dataset.tab))

const SIDE_KEY = 'workspace.chatSide'

function setSide(side) {
  document.body.dataset.chatSide = side
  $('#mirror').setAttribute('aria-label', side === 'left' ? 'Move chat to the right' : 'Move chat to the left')
  $('#mirror').title = $('#mirror').getAttribute('aria-label')
}

setSide(localStorage.getItem(SIDE_KEY) === 'right' ? 'right' : 'left')
$('#mirror').addEventListener('click', () => {
  const side = document.body.dataset.chatSide === 'left' ? 'right' : 'left'
  localStorage.setItem(SIDE_KEY, side)
  setSide(side)
})

log.scrollTop = log.scrollHeight
window.workspace = { editor }
