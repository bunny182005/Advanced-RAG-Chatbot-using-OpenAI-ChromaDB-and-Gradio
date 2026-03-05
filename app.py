import gradio as gr
from dotenv import load_dotenv
from answer import (
    rewrite_query, fetch_context_unranked, rerank,
    merge_chunks, FINAL_K, make_rag_messages, MODEL
)
from litellm import completion

load_dotenv(override=True)

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@700;800&family=JetBrains+Mono:ital,wght@0,300;0,400;0,500;0,700;1,400&display=swap');

:root {
  --ink:      #07080a;
  --ink2:     #0d0f12;
  --ink3:     #131519;
  --ink4:     #191c21;
  --ink5:     #1f2229;
  --wire:     #232830;
  --wire2:    #2d3340;
  --amber:    #f0a500;
  --amber2:   #ffb84d;
  --amber-lo: #f0a50010;
  --amber-md: #f0a50030;
  --amber-hi: #f0a50060;
  --teal:     #00c9a7;
  --teal-lo:  #00c9a710;
  --teal-md:  #00c9a730;
  --ember:    #ff5e1a;
  --text:     #d8d0c4;
  --text2:    #8a8070;
  --text3:    #3a3830;
  --mono:     'JetBrains Mono', monospace;
  --sans:     'Syne', sans-serif;
  --chat-font: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
}

/* ── RESET ── */
*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

body, .gradio-container {
  background: var(--ink) !important;
  font-family: var(--mono) !important;
  color: var(--text) !important;
}
.gradio-container {
  max-width: 100% !important;
  padding: 0 !important;
  min-height: 100vh !important;
}
footer, .built-with { display: none !important; }

/* scanlines */
body::after {
  content: '';
  position: fixed; inset: 0; pointer-events: none; z-index: 9000;
  background: repeating-linear-gradient(
    0deg, transparent 0px, transparent 3px,
    rgba(0,0,0,0.06) 3px, rgba(0,0,0,0.06) 4px
  );
}

/* ── GRADIO OVERRIDES ── */
.gradio-container > .main > .wrap { padding: 0 !important; gap: 0 !important; }
.gap-4, .gap-2 { gap: 0 !important; }
.padded { padding: 0 !important; }
.form { gap: 0 !important; }

/* ── HEADER ── */
#hdr {
  display: flex; align-items: center; justify-content: space-between;
  padding: 0 28px; height: 50px;
  background: var(--ink2);
  border-bottom: 2px solid var(--wire2);
  position: relative;
}
#hdr::after {
  content: '';
  position: absolute; bottom: -2px; left: 0; right: 0; height: 2px;
  background: linear-gradient(90deg, transparent 0%, var(--amber) 30%, var(--ember) 60%, transparent 100%);
}
.hdr-logo {
  font-family: var(--sans); font-size: 1.2rem; font-weight: 800;
  letter-spacing: 0.04em; color: var(--text);
}
.hdr-logo b { color: var(--amber); }
.hdr-sep { width: 1px; height: 20px; background: var(--wire2); margin: 0 14px; }
.hdr-tag { font-size: 0.55rem; letter-spacing: 0.22em; text-transform: uppercase; color: var(--text2); }
.hdr-right { display: flex; align-items: center; gap: 12px; }
.hdr-live {
  display: flex; align-items: center; gap: 6px;
  font-size: 0.55rem; letter-spacing: 0.16em; text-transform: uppercase; color: var(--teal);
}
.hdr-live-dot {
  width: 6px; height: 6px; border-radius: 50%;
  background: var(--teal); box-shadow: 0 0 8px var(--teal);
  animation: liveblink 2.4s ease-in-out infinite;
}
@keyframes liveblink { 0%,100%{opacity:1;box-shadow:0 0 8px var(--teal)} 50%{opacity:.25;box-shadow:none} }
.hdr-model {
  font-size: 0.52rem; letter-spacing: 0.1em; color: var(--text3);
  border: 1px solid var(--wire2); padding: 2px 8px; border-radius: 3px;
}

/* ── PANEL LABELS ── */
.plabel {
  display: flex; align-items: center; gap: 8px;
  padding: 8px 14px;
  background: var(--ink2);
  border-bottom: 1px solid var(--wire);
}
.plabel-dot {
  width: 4px; height: 4px; border-radius: 50%;
  background: var(--amber); flex-shrink: 0;
}
.plabel-dot.t { background: var(--teal); box-shadow: 0 0 4px var(--teal); }
.plabel-dot.e { background: var(--ember); }
.plabel-title {
  font-size: 0.54rem; letter-spacing: 0.2em;
  text-transform: uppercase; color: var(--text2); flex: 1;
}
.plabel-badge {
  font-size: 0.5rem; letter-spacing: 0.1em; color: var(--text3);
  border: 1px solid var(--wire2); padding: 1px 6px; border-radius: 2px;
}

/* ── TOP ROW ── */
#top-row {
  display: flex !important;
  flex-direction: row !important;
  height: 54vh !important;
  max-height: 54vh !important;
  border-bottom: 1px solid var(--wire) !important;
  overflow: hidden !important;
  flex-wrap: nowrap !important;
}

/* ── TOP LEFT COLUMN (CHAT AREA) ── */
#chat-col {
  flex: 0 0 62% !important;
  max-width: 62% !important;
  border-right: 1px solid var(--wire) !important;
  display: flex !important;
  flex-direction: column !important;
  height: 100% !important;
  overflow: hidden !important;
  padding: 0 !important;
}

#top-row > .gradio-column:last-child {
  flex: 0 0 38% !important;
  max-width: 38% !important;
  display: flex !important;
  flex-direction: column !important;
  height: 100% !important;
  overflow: hidden !important;
  padding: 0 !important;
  background: var(--ink2) !important;
}

/* ── CHATBOT SCROLL AREA (GEMINI STYLE) ── */
#chatbot {
  flex: 1 1 0% !important;
  min-height: 0 !important; 
  background: transparent !important;
  border: none !important;
  overflow-y: auto !important; 
  padding: 0 16px !important;
}

/* Space out the message containers heavily */
#chatbot .message-wrap { padding: 24px 16px !important; gap: 24px !important; }

/* The message bubbles themselves */
#chatbot .message {
  font-family: var(--chat-font) !important;
  font-size: 0.95rem !important;
  line-height: 1.6 !important;
  padding: 16px 24px !important;
  margin-bottom: 24px !important;
  box-shadow: 0 6px 16px rgba(0,0,0,0.15) !important;
  max-width: 88% !important;
}

/* User Message (Aligned Right, Subdued Gray/Wire) */
#chatbot .user .message {
  background: var(--wire) !important;
  border: 1px solid var(--wire2) !important;
  border-radius: 18px 18px 4px 18px !important;
  color: #e0e0e0 !important;
}

/* Bot Message (Aligned Left, Darker Ink with Accent) */
#chatbot .bot .message {
  background: var(--ink3) !important;
  border: 1px solid var(--wire) !important;
  border-radius: 18px 18px 18px 4px !important;
  color: var(--text) !important;
  border-left: 4px solid var(--teal) !important;
}

/* ── PINNED INPUT ROW ── */
#input-row {
  flex: 0 0 auto !important;
  padding: 12px 16px !important;
  background: var(--ink2) !important;
  border-top: 1px solid var(--wire) !important;
  gap: 12px !important;
  align-items: flex-end !important;
}
#msg-input textarea {
  background: var(--ink3) !important;
  border: 1px solid var(--wire2) !important;
  border-radius: 8px !important;
  color: var(--text) !important;
  font-family: var(--chat-font) !important;
  font-size: 0.9rem !important;
  resize: none !important;
  padding: 12px 16px !important;
  caret-color: var(--amber) !important;
  transition: border-color 0.2s, box-shadow 0.2s !important;
}
#msg-input textarea:focus {
  border-color: var(--amber) !important;
  box-shadow: 0 0 0 3px var(--amber-lo), 0 0 20px var(--amber-lo) !important;
  outline: none !important;
}
#msg-input textarea::placeholder { color: var(--text3) !important; font-style: italic !important; }
#send-btn {
  background: var(--amber) !important; border: none !important;
  border-radius: 8px !important; color: var(--ink) !important;
  font-family: var(--mono) !important; font-size: 0.65rem !important;
  font-weight: 700 !important; letter-spacing: 0.16em !important;
  text-transform: uppercase !important; padding: 12px 20px !important;
  cursor: pointer !important; white-space: nowrap !important;
  transition: background 0.15s, box-shadow 0.2s !important;
}
#send-btn:hover {
  background: var(--ember) !important;
  box-shadow: 0 0 20px var(--ember), 0 0 40px rgba(255,94,26,0.2) !important;
}

/* ── PIPELINE (EQUAL SPACING & PROGRESS BAR) ── */
#pipeline-html {
  flex: 1 1 0% !important;
  min-height: 0 !important;
  display: flex !important;
  flex-direction: column !important;
}

#pipe-wrap { 
  flex: 1; 
  display: flex; 
  flex-direction: row; 
  padding: 20px; 
  gap: 16px;
  overflow: hidden;
}

/* Vertical Progress Bar Track */
.pipe-track-container {
  display: flex;
  flex-direction: column;
  padding: 28px 0; /* Aligns track with center of top and bottom steps */
}
.pipe-track {
  width: 4px;
  height: 100%;
  background: var(--wire);
  border-radius: 4px;
  position: relative;
  overflow: hidden;
}
/* The Fill that goes down */
.pipe-fill {
  width: 100%;
  background: var(--amber);
  transition: height 0.5s cubic-bezier(0.4, 0, 0.2, 1);
  box-shadow: 0 0 12px var(--amber);
}

/* Steps Container */
.pipe-steps {
  flex: 1;
  display: flex;
  flex-direction: column;
  justify-content: space-between; /* MAGIC: Distributes them across the whole height! */
}

.pstep {
  display: flex; align-items: center; gap: 14px;
  padding: 12px 16px;
  border-radius: 8px; border: 1px solid var(--wire);
  background: var(--ink3);
  position: relative; overflow: hidden;
  transition: all 0.3s;
  flex: 0 1 auto;
}

/* Status variants */
.pstep.idle   { opacity: 0.4; }
.pstep.active {
  opacity: 1; background: var(--amber-lo); border-color: var(--amber-md);
  box-shadow: 0 0 20px var(--amber-lo);
}
.pstep.done   { opacity: 1; background: var(--teal-lo); border-color: var(--teal-md); }

.pstep-icon { 
  font-size: 1rem; flex-shrink: 0; 
  width: 32px; height: 32px; 
  display: flex; align-items: center; justify-content: center;
  background: var(--ink4); border-radius: 50%; border: 1px solid var(--wire2);
}
.pstep.active .pstep-icon { border-color: var(--amber); box-shadow: 0 0 10px var(--amber-lo); }
.pstep.done .pstep-icon { border-color: var(--teal); }

.pstep-body { flex: 1; min-width: 0; display: flex; flex-direction: column; justify-content: center; }
.pstep-title {
  font-size: 0.68rem; font-weight: 700; letter-spacing: 0.05em;
  margin-bottom: 2px; color: var(--text);
}
.pstep.active .pstep-title { color: var(--amber2); }
.pstep.done   .pstep-title { color: var(--teal); }

.pstep-status { display: flex; align-items: center; gap: 8px; }
.pstep-tag {
  font-size: 0.48rem; letter-spacing: 0.14em; text-transform: uppercase;
  padding: 2px 6px; border-radius: 2px;
}
.pstep.active .pstep-tag { background: var(--amber-md); color: var(--amber2); }
.pstep.done   .pstep-tag { background: var(--teal-md);  color: var(--teal); }
.pstep.idle   .pstep-tag { background: var(--wire); color: var(--text3); }

.pspin {
  width: 10px; height: 10px;
  border: 1.5px solid var(--amber-md); border-top-color: var(--amber);
  border-radius: 50%; animation: spin 0.6s linear infinite;
}
@keyframes spin { to { transform: rotate(360deg); } }
.pcheck { font-size: 0.7rem; color: var(--teal); font-weight: bold; }

/* ── BOTTOM ROW ── */
#bot-row {
  display: flex !important;
  flex-direction: row !important;
  height: calc(46vh - 50px) !important;
  max-height: calc(46vh - 50px) !important;
  overflow: hidden !important;
  flex-wrap: nowrap !important;
}
#bot-row > .gradio-column {
  flex: 0 0 50% !important;
  max-width: 50% !important;
  display: flex !important;
  flex-direction: column !important;
  height: 100% !important;
  overflow: hidden !important;
  padding: 0 !important;
}
#bot-row > .gradio-column:first-child {
  border-right: 1px solid var(--wire) !important;
}

/* chunk scroll areas */
#all-chunks-html, #top-chunks-html {
  flex: 1 1 auto !important;
  overflow: hidden !important;
  display: flex !important;
  flex-direction: column !important;
  min-height: 0 !important;
}

.scroll-wrap {
  flex: 1 1 auto;
  overflow-y: auto;
  padding: 8px 10px;
  display: flex;
  flex-direction: column;
}

/* chunk pills */
.cpill {
  position: relative;
  background: var(--ink3); border: 1px solid var(--wire);
  border-radius: 6px; margin-bottom: 6px; flex-shrink: 0;
  transition: border-color 0.2s, box-shadow 0.2s;
}
.cpill:hover { border-color: var(--amber-hi); box-shadow: 0 2px 20px var(--amber-lo); z-index: 20; }
.cpill-top { display: flex; align-items: center; gap: 7px; padding: 6px 9px 4px; }
.cn {
  font-size: 0.52rem; font-weight: 700; letter-spacing: 0.08em;
  background: var(--amber); color: var(--ink);
  padding: 1px 6px; border-radius: 2px; flex-shrink: 0;
}
.cn.g { background: var(--teal); }
.cs { font-size: 0.56rem; color: var(--text2); flex: 1; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.cp { font-size: 0.6rem; color: var(--text3); padding: 0 9px 6px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }

/* hover popup */
.cf {
  display: none;
  position: absolute; left: -1px; right: -1px; top: calc(100% + 4px);
  background: var(--ink4); border: 1px solid var(--amber-hi);
  border-radius: 6px; padding: 10px 12px;
  font-size: 0.65rem; line-height: 1.7; color: #a09080;
  white-space: pre-wrap; word-break: break-word;
  max-height: 240px; overflow-y: auto; z-index: 999;
  box-shadow: 0 16px 48px rgba(0,0,0,.8), 0 0 24px var(--amber-lo);
}
.cf-hd {
  font-size: 0.5rem; letter-spacing: 0.18em; text-transform: uppercase;
  color: var(--amber); margin-bottom: 8px; display: block;
}
.cpill:hover .cf { display: block; }

/* empty state */
.cempty {
  height: 100%; display: flex; flex-direction: column;
  align-items: center; justify-content: center; flex: 1;
  color: var(--text3); font-size: 0.62rem; font-style: italic; text-align: center; gap: 8px;
}
.cempty-glyph { font-size: 1.6rem; opacity: 0.2; }

/* scrollbars */
::-webkit-scrollbar { width: 4px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: var(--wire2); border-radius: 99px; }
::-webkit-scrollbar-thumb:hover { background: var(--amber); }
"""

# ── Pipeline ──────────────────────────────────────────────────────────────────
STEPS = [
    ("🔍", "Query Rewrite",          "Reformulating for optimal retrieval",          "NLP"),
    ("⚡", "Embed · Original",       "Encoding query → 3072-dim vector space",        "VEC"),
    ("⚡", "Embed · Rewritten",      "Encoding rewritten → 3072-dim vector space",    "VEC"),
    ("⚖️",  "LLM Reranker",           "Cross-encoder scoring all candidate chunks",    "RANK"),
    ("🤖", "Answer Generation",      "Synthesising from top-k context window",         "LLM"),
]

def render_pipeline(active: int) -> str:
    # Calculate progress percentage (4 steps = 0, 25, 50, 75, 100%)
    total_steps = len(STEPS) - 1
    if active == -1: pct = 0
    elif active == 99: pct = 100
    else: pct = int((active / total_steps) * 100)

    html = f'''<div id="pipe-wrap">
      <div class="pipe-track-container">
        <div class="pipe-track">
          <div class="pipe-fill" style="height: {pct}%"></div>
        </div>
      </div>
      <div class="pipe-steps">'''
      
    for i, (icon, title, desc, tag) in enumerate(STEPS):
        if active == 99 or i < active:
            cls = "done"
            ind = f'<span class="pcheck">✓</span>'
            t   = f'<span class="pstep-tag">{tag}</span>'
        elif i == active:
            cls = "active"
            ind = f'<div class="pspin"></div>'
            t   = f'<span class="pstep-tag">{tag}</span>'
        else:
            cls = "idle"
            ind = ""
            t   = f'<span class="pstep-tag">{tag}</span>'
            
        html += f'''<div class="pstep {cls}">
  <div class="pstep-icon">{icon}</div>
  <div class="pstep-body">
    <div class="pstep-title">{title}</div>
  </div>
  <div class="pstep-status">{t}{ind}</div>
</div>'''
    html += '</div></div>'
    return html

# ── Chunks ────────────────────────────────────────────────────────────────────
def _pill(i, doc, green=False):
    src  = doc.metadata.get("source","unknown") if hasattr(doc, 'metadata') else "unknown"
    body = doc.page_content.replace("&","&amp;").replace("<","&lt;").replace(">","&gt;") if hasattr(doc, 'page_content') else str(doc)
    prev = body[:120].replace("\n"," ")
    g    = " g" if green else ""
    
    # Handle both integers and strings (for original IDs) securely
    idx_str = f"#{i:02d}" if isinstance(i, int) else f"#{i}"
    
    return f'''<div class="cpill">
  <div class="cpill-top"><span class="cn{g}">{idx_str}</span><span class="cs">{src}</span></div>
  <div class="cp">{prev}…</div>
  <div class="cf"><span class="cf-hd">↳ {src}</span>{body}</div>
</div>'''

def render_all(chunks):
    if not chunks:
        return '<div class="scroll-wrap"><div class="cempty"><div class="cempty-glyph">◈</div>awaiting vector retrieval…</div></div>'
    inner = "".join(_pill(i+1,d) for i,d in enumerate(chunks))
    return f'<div class="scroll-wrap">{inner}</div>'

def render_top(chunks, all_chunks=None):
    if not chunks:
        return '<div class="scroll-wrap"><div class="cempty"><div class="cempty-glyph">◈</div>awaiting reranker output…</div></div>'
    
    inner = ""
    for d in chunks:
        # Search the original all_chunks list to find its starting index
        orig_idx = "?"
        if all_chunks:
            for idx, ac in enumerate(all_chunks):
                if ac.page_content == d.page_content:
                    orig_idx = f"{idx + 1:02d}" # format as 01, 02, etc.
                    break
        
        inner += _pill(orig_idx, d, green=True)
        
    return f'<div class="scroll-wrap">{inner}</div>'

# ── Helpers ───────────────────────────────────────────────────────────────────
def extract_text(c) -> str:
    if isinstance(c, str): return c
    if isinstance(c, dict): return c.get("text", str(c))
    if isinstance(c, list):
        return " ".join(x if isinstance(x,str) else x.get("text","") for x in c if isinstance(x,(str,dict)))
    return str(c)

def to_openai(history):
    out = []
    for m in history:
        if m["role"] not in ("user","assistant"): continue
        t = extract_text(m["content"])
        if t.strip(): out.append({"role":m["role"],"content":t})
    return out

IDLE_PIPE = render_pipeline(-1)
IDLE_ALL  = render_all([])
IDLE_TOP  = render_top([], [])

# ── Generator ─────────────────────────────────────────────────────────────────
def chat(history):
    if not history:
        yield history, IDLE_PIPE, IDLE_ALL, IDLE_TOP; return

    msg   = extract_text(history[-1]["content"])
    prior = to_openai(history[:-1])

    yield history, render_pipeline(0), IDLE_ALL, IDLE_TOP
    try:    rewritten = rewrite_query(msg, prior)
    except: rewritten = msg

    yield history, render_pipeline(1), IDLE_ALL, IDLE_TOP
    try:
        chunks1 = fetch_context_unranked(msg)
    except Exception as e:
        history.append({"role":"assistant","content":f"⚠️ {e}"})
        yield history, IDLE_PIPE, IDLE_ALL, IDLE_TOP; return

    yield history, render_pipeline(2), render_all(chunks1), IDLE_TOP
    try:    chunks2 = fetch_context_unranked(rewritten)
    except: chunks2 = []
    all_chunks = merge_chunks(chunks1, chunks2)

    yield history, render_pipeline(3), render_all(all_chunks), IDLE_TOP
    try:    reranked = rerank(msg, all_chunks)[:FINAL_K]
    except: reranked = all_chunks[:FINAL_K]

    # Pass all_chunks to render_top so it can look up the original index
    yield history, render_pipeline(4), render_all(all_chunks), render_top(reranked, all_chunks)
    try:
        response = completion(model=MODEL, messages=make_rag_messages(msg, prior, reranked))
        answer   = response.choices[0].message.content
    except Exception as e:
        answer = f"⚠️ {e}"

    history.append({"role":"assistant","content":answer})
    
    # Final yield
    yield history, render_pipeline(99), render_all(all_chunks), render_top(reranked, all_chunks)

def submit(msg, history):
    if not msg.strip(): return "", history
    return "", history + [{"role":"user","content":msg}]

# ── UI ────────────────────────────────────────────────────────────────────────
with gr.Blocks(title="Insurellm · RAG Terminal", css=CSS) as ui:

    # HEADER
    gr.HTML("""<div id="hdr">
      <div style="display:flex;align-items:center">
        <div class="hdr-logo">INSURE<b>LLM</b></div>
        <div class="hdr-sep"></div>
        <div class="hdr-tag">RAG Intelligence Terminal</div>
      </div>
      <div class="hdr-right">
        <div class="hdr-live"><div class="hdr-live-dot"></div>SYSTEM ONLINE</div>
        <div class="hdr-model">gpt-4.1-nano · text-embedding-3-large</div>
      </div>
    </div>""")

    # ── TOP ROW: Chat | Pipeline ──────────────────────────────────
    with gr.Row(elem_id="top-row"):

        with gr.Column(elem_id="chat-col"):
            gr.HTML("""<div class="plabel">
              <div class="plabel-dot"></div>
              <span class="plabel-title">Conversation</span>
            </div>""")
            chatbot = gr.Chatbot(
                elem_id="chatbot", height=None,
                show_label=False, type="messages"
            )
            with gr.Row(elem_id="input-row"):
                message  = gr.Textbox(placeholder="enter query…", show_label=False,
                                      lines=1, max_lines=4, elem_id="msg-input", scale=6)
                send_btn = gr.Button("EXECUTE", elem_id="send-btn", scale=1)

        with gr.Column():
            gr.HTML("""<div class="plabel">
              <div class="plabel-dot e"></div>
              <span class="plabel-title">Pipeline · Live Trace</span>
            </div>""")
            pipeline_html = gr.HTML(value=IDLE_PIPE, elem_id="pipeline-html")

    # ── BOTTOM ROW: All chunks | Top-4 ───────────────────────────
    with gr.Row(elem_id="bot-row"):

        with gr.Column():
            gr.HTML("""<div class="plabel">
              <div class="plabel-dot"></div>
              <span class="plabel-title">Vector DB · All Retrieved</span>
              <span class="plabel-badge">k=8 · hover→full</span>
            </div>""")
            all_chunks_html = gr.HTML(value=IDLE_ALL, elem_id="all-chunks-html")

        with gr.Column():
            gr.HTML("""<div class="plabel">
              <div class="plabel-dot t"></div>
              <span class="plabel-title">Reranked · Top 4 → LLM</span>
              <span class="plabel-badge">hover→full</span>
            </div>""")
            top_chunks_html = gr.HTML(value=IDLE_TOP, elem_id="top-chunks-html")

    # ── Events ───────────────────────────────────────────────────
    message.submit(submit, [message, chatbot], [message, chatbot]).then(
        chat, chatbot, [chatbot, pipeline_html, all_chunks_html, top_chunks_html]
    )
    send_btn.click(submit, [message, chatbot], [message, chatbot]).then(
        chat, chatbot, [chatbot, pipeline_html, all_chunks_html, top_chunks_html]
    )

if __name__ == "__main__":
    ui.launch(inbrowser=True)