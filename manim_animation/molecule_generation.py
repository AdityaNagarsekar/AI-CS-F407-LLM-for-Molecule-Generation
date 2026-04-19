"""
Manim: Transformer Molecule Generation
=======================================
• Architecture overview  — one question per scene: "what are the blocks?"
• Deep dive (step 1)     — token carries a visible hidden state through each
  operation: embedding → Q/K/V projection → attention flow → residual + FFN
  → logit lens.  A persistent progress strip shows where we are at all times.
• Steps 2–N             — 3-panel view: layer boxes | attention heatmap
  (row-highlighted, causal-masked, cell-scaled) | bar chart (top-1 gold, delta).

Render:
    manim -pql manim_animation/molecule_generation.py MoleculeGenerationFull
    manim -pqh manim_animation/molecule_generation.py MoleculeGenerationFull
"""
from __future__ import annotations
import json
import numpy as np
from pathlib import Path
from manim import *

# ── colour semantics ──────────────────────────────────────────────────────────
BG_COL     = "#0D1117"
Q_COL      = "#FF8C42"    # query
K_COL      = "#C77DFF"    # key
V_COL      = "#5CDB95"    # value
H_COL      = TEAL_B       # hidden state
LAYER_COLS = ["#339AF0","#74C0FC","#9B8FE8","#CF9FFF"]
GLOW_COL   = "#FFD700"    # gold — also rank-1 bar
DIM_COL    = "#1E2D40"
ACCENT_COL = "#58A6FF"
EMBED_COL  = "#63E6BE"
HEAD_COL   = "#FAB005"
UP_COL     = "#51CF66"
DN_COL     = "#FA5252"
# bar palette: rank-1 always gold, rest muted
BAR_PALETTE = [GLOW_COL, "#FFA94D", "#A9C4E8", "#8CE99A", "#74C0FC"]

# ── layout ────────────────────────────────────────────────────────────────────
LAYER_CENTER_X  = -4.0
LAYER_BOX_W     =  3.4
ATTN_CENTER_X   =  0.0
ATTN_CENTER_Y   =  1.2
CHART_BG_LEFT_X =  2.9
CHART_WIDTH     =  2.6
CHART_CENTER_Y  = -0.7
BAR_H           =  0.150
BAR_STEP        =  0.252
LBL_X           = -0.82
PCT_X_OFFSET    =  0.28
INPUT_Y         =  3.20
SELECTED_Y      = -3.10

LAYER_NOTES = [
    "Layer 1 — first pass: distribution is broad, many candidates",
    "Layer 2 — patterns emerge: top token gaining confidence",
    "Layer 3 — chemical grammar activates: distribution sharpens",
    "Layer 4 — final prediction: one token clearly dominant",
]
LAYER_TAKEAWAYS = [
    "The model has only seen ⟨BOS⟩.  All SELFIES tokens are possible next tokens.",
    "Interactions from Layer 1 compound.  A few candidates start to stand out.",
    "SELFIES grammar constrains what is chemically valid next.  The winner pulls ahead.",
    "Layer 4's distribution is sharp.  This token will be sampled.",
]

# ── sample data ───────────────────────────────────────────────────────────────
def _sample_trace():
    def mk(toks, base):
        s = sum(base); return [{"token":t,"prob":round(p/s,3)} for t,p in zip(toks,base)]
    def ltri(T, vals):
        m=[[0.]*T for _ in range(T)]; k=0
        for i in range(T):
            for j in range(i+1): m[i][j]=vals[k] if k<len(vals) else .05; k+=1
            s=sum(m[i]); m[i]=[v/s for v in m[i]]
        return m
    t1=["[C]","[N]","[O]","[=C]","[S]"]
    t2=["[=C]","[C]","[N]","[Branch1]","[Ring1]"]
    steps=[]
    rng=np.random.default_rng(1)
    for si in range(3):
        T=si+1; base=[[.28,.19,.13,.11,.07],[.35,.18,.12,.09,.06],[.45,.16,.10,.08,.05],[.57,.14,.08,.07,.04]]
        toks=t1 if si<2 else t2
        aw=[ltri(T,rng.dirichlet([2]*((T*(T+1))//2)).tolist()) for _ in range(4)]
        # 8 heads per layer, each independently random
        aw_heads=[[ltri(T,rng.dirichlet([2]*((T*(T+1))//2)).tolist()) for _ in range(8)]
                  for _ in range(4)]
        steps.append({"step":si+1,"input_tokens":["<BOS>"]+[f"T{j}" for j in range(si)],
                      "layer_top5":[mk(toks,base[li]) for li in range(4)],
                      "attn_weights":aw,"attn_weights_heads":aw_heads,"selected":toks[0]})
    N=48; rng2=np.random.default_rng(0)
    return {"model":"4-layer SELFIES Transformer (d_model=512)","steps":steps,
            "final_selfies":"[C][=C][C@@H][N]","final_smiles":"C=C[C@@H]N",
            "all_tokens":["<BOS>","[C]","[=C]","[C@@H]","[N]","<EOS>"],
            "deep_dive":{"n_dims":N,"tok_emb":rng2.uniform(-1,1,N).tolist(),
                         "pos_emb":rng2.uniform(-.5,.5,N).tolist()}}

def load_trace(path="generation_trace.json"):
    for p in [Path(path), Path(__file__).resolve().parents[1]/path]:
        if p.exists(): return json.loads(p.read_text(encoding="utf-8"))
    return _sample_trace()

# ── small mobject helpers ─────────────────────────────────────────────────────

def token_chip(text, color=BLUE_D, font_size=15):
    lbl=Text(text,font_size=font_size,color=WHITE)
    bg=RoundedRectangle(width=max(lbl.width+0.28,0.55),height=0.38,corner_radius=0.08,
                        fill_color=color,fill_opacity=0.85,stroke_color=color,stroke_width=1.5)
    return VGroup(bg,lbl)

def _cval(v, vmax=1.0):
    t=float(np.clip(v/(vmax+1e-8),-1,1)); t=(t+1)/2
    return interpolate_color(BLUE_E,WHITE,t*2) if t<.5 else interpolate_color(WHITE,RED,(t-.5)*2)

def vector_strip(values, n=40, cell_h=0.26):
    vals=list(values)[:n]; vmax=max(abs(v) for v in vals) if vals else 1.
    cells=VGroup(*[Square(side_length=cell_h,fill_color=_cval(v,vmax),fill_opacity=0.92,
                          stroke_color=GRAY_D,stroke_width=0.15) for v in vals])
    cells.arrange(RIGHT,buff=0.018); return cells

def vector_strip_numbered(values, n=8, cell_h=0.38):
    """Color cell + number printed inside — shows actual values."""
    vals = list(values)[:n]
    vmax = max(abs(v) for v in vals) if vals else 1.0
    grp = VGroup()
    for v in vals:
        col = _cval(v, vmax)
        sq  = Square(side_length=cell_h, fill_color=col, fill_opacity=0.90,
                     stroke_color=GRAY_D, stroke_width=0.5)
        lbl = Text(f"{v:+.2f}", font_size=int(cell_h * 21), color=WHITE)
        if lbl.width > cell_h * 0.86: lbl.scale_to_fit_width(cell_h * 0.86)
        grp.add(VGroup(sq, lbl))
    grp.arrange(RIGHT, buff=0.05)
    return grp

def num_col_strip(values, n=4, cell_h=0.38, col=WHITE):
    """Vertical column of numbered cells (for matrix column/row vectors)."""
    vals = list(values)[:n]
    vmax = max(abs(v) for v in vals) if vals else 1.0
    grp = VGroup()
    for v in vals:
        bg  = Square(side_length=cell_h, fill_color=_cval(v, vmax), fill_opacity=0.85,
                     stroke_color=col, stroke_width=0.8)
        lbl = Text(f"{v:+.2f}", font_size=int(cell_h * 19), color=WHITE)
        if lbl.width > cell_h * 0.86: lbl.scale_to_fit_width(cell_h * 0.86)
        grp.add(VGroup(bg, lbl))
    grp.arrange(DOWN, buff=0.05)
    return grp

def mini_matrix_mob(matrix_2d, fs=9, col=WHITE):
    """Plain-text grid of floats (no LaTeX) with bracket lines."""
    rows = VGroup()
    for row in matrix_2d:
        r = VGroup(*[Text(f"{v:+.2f}", font_size=fs, color=col) for v in row])
        r.arrange(RIGHT, buff=0.18)
        rows.add(r)
    rows.arrange(DOWN, buff=0.12)
    # bracket lines using Line
    h = rows.height + 0.14; w_off = 0.12
    lx = rows.get_left()[0] - w_off; rx = rows.get_right()[0] + w_off
    cy = rows.get_center()[1]; seg = h * 0.28
    lb = VGroup(Line([lx, cy+h/2, 0], [lx+seg, cy+h/2, 0], stroke_width=1.5, color=GRAY_B),
                Line([lx, cy+h/2, 0], [lx,     cy-h/2, 0], stroke_width=1.5, color=GRAY_B),
                Line([lx, cy-h/2, 0], [lx+seg, cy-h/2, 0], stroke_width=1.5, color=GRAY_B))
    rb = VGroup(Line([rx, cy+h/2, 0], [rx-seg, cy+h/2, 0], stroke_width=1.5, color=GRAY_B),
                Line([rx, cy+h/2, 0], [rx,     cy-h/2, 0], stroke_width=1.5, color=GRAY_B),
                Line([rx, cy-h/2, 0], [rx-seg, cy-h/2, 0], stroke_width=1.5, color=GRAY_B))
    return VGroup(lb, rows, rb)

def softmax_strip(logits, temperature=1.0):
    """Returns (weights_list, mobject) showing exp(x)/Σexp with actual numbers."""
    x = np.array(logits, dtype=float) / temperature
    x -= x.max()          # numeric stability
    e = np.exp(x); s = e.sum()
    ws = (e / s).tolist()
    grp = VGroup()
    for i, (xi, ei, wi) in enumerate(zip(x.tolist(), e.tolist(), ws)):
        row = VGroup(
            Text(f"exp({xi:+.2f})", font_size=9, color=GRAY_B),
            Text(f"= {ei:.3f}", font_size=9, color=GRAY_A),
            Text(f"→ {wi:.3f}", font_size=10,
                 color=GLOW_COL if i == int(np.argmax(ws)) else WHITE),
        ).arrange(RIGHT, buff=0.12)
        grp.add(row)
    grp.arrange(DOWN, buff=0.10)
    return ws, grp

def layer_box(label, color, width=LAYER_BOX_W):
    H=0.60; cd=[("LN",BLUE_D),("Attn",YELLOW_D),("LN",BLUE_D),("FFN",GREEN_D)]
    rect=RoundedRectangle(width=width,height=H,corner_radius=0.10,
                          fill_color=color,fill_opacity=0.18,stroke_color=color,stroke_width=2.)
    chips=VGroup()
    for x,(nm,c) in zip(np.linspace(-width/2+.50,width/2-.50,len(cd)),cd):
        chip=RoundedRectangle(width=0.55,height=0.28,corner_radius=0.05,
                              fill_color=c,fill_opacity=.50,stroke_color=c,stroke_width=1).move_to([x,0,0])
        chips.add(chip,Text(nm,font_size=10,color=WHITE).move_to([x,0,0]))
    name_t=Text(label,font_size=13,color=color,weight=BOLD); name_t.next_to(rect,LEFT,buff=0.18)
    return VGroup(rect,chips,name_t), rect

def progress_strip(current_idx):
    """Bottom-of-screen pipeline indicator. 0=Embed, 1-4=Layers, 5=Sample."""
    stages=["Embed","Layer 1","Layer 2","Layer 3","Layer 4","Sample"]
    items=VGroup()
    for i,name in enumerate(stages):
        if   i <  current_idx: col,op,w=GRAY_C, 0.55, NORMAL
        elif i == current_idx: col,op,w=GLOW_COL,1.0,  BOLD
        else:                  col,op,w=GRAY_D, 0.30, NORMAL
        t=Text(name,font_size=12,color=col,weight=w).set_opacity(op)
        items.add(t)
        if i<len(stages)-1:
            items.add(Text("→",font_size=11,color=GRAY_D).set_opacity(0.35))
    items.arrange(RIGHT,buff=0.14)
    items.to_edge(DOWN,buff=0.14)
    return items

# ── attention heatmap (enhanced) ──────────────────────────────────────────────

def attn_heatmap(weights, tokens, active_row=None, max_grid=2.0,
                 show_legend=True, show_labels=True):
    """
    Head-averaged T×T heatmap.
    active_row (default = last row): highlighted with gold border; other rows dimmed.
    Upper triangle (masked future) shown with dark cross-hatched overlay.
    Cell size scaled by attention value on the active row for perceptual clarity.
    Fixed legend below.
    """
    T    = len(weights)
    cell = min(0.50, max_grid / max(T, 1))
    if active_row is None:
        active_row = T - 1      # last token = current prediction position
    grp  = VGroup()

    # ── cells ─────────────────────────────────────────────────────────────────
    for i in range(T):
        for j in range(T):
            val  = float(weights[i][j])
            c    = interpolate_color(ManimColor("#FFFFFF"), ManimColor("#0A2463"), val**0.40)
            # scale cells by value only on the active (query) row
            s    = cell * 0.93 * (0.70 + 0.30 * val**0.40) if i == active_row else cell * 0.85
            alpha= 1.0 if i == active_row else 0.40
            sq   = Square(side_length=s, fill_color=c, fill_opacity=alpha,
                          stroke_color=GRAY_D, stroke_width=max(0.3, 0.6*alpha))
            sq.move_to([j*cell, -i*cell, 0])
            grp.add(sq)
            # show values only when big enough and on active row
            if cell >= 0.38 and i == active_row:
                vt = Text(f"{val:.2f}", font_size=int(cell*15),
                          color=WHITE if val > 0.5 else "#333333")
                vt.move_to(sq); grp.add(vt)

    # ── active-row highlight border ────────────────────────────────────────────
    hl = Rectangle(width=T*cell+0.08, height=cell*0.93+0.06,
                   fill_opacity=0., stroke_color=GLOW_COL, stroke_width=1.8)
    hl.move_to([(T-1)*cell/2, -active_row*cell, 0])
    grp.add(hl)

    # ── causal mask overlay (upper triangle) ──────────────────────────────────
    for i in range(T):
        for j in range(i+1, T):
            mask = Square(side_length=cell*0.87, fill_color="#000000",
                          fill_opacity=0.65, stroke_opacity=0)
            mask.move_to([j*cell, -i*cell, 0])
            grp.add(mask)
    # one-time "masked" label over the upper triangle (only if T>1)
    if T > 1:
        mid_i, mid_j = 0, T//2+1 if T > 2 else 1
        if mid_j < T:
            ml = Text("masked", font_size=8, color=GRAY_D).move_to([mid_j*cell, -mid_i*cell, 0])
            grp.add(ml)

    # ── token labels ──────────────────────────────────────────────────────────
    if show_labels:
        fsize = max(8, int(cell*16))
        short = [t[:4] for t in tokens]
        for j,lbl in enumerate(short):
            grp.add(Text(lbl,font_size=fsize,color=GRAY_B).move_to([j*cell, cell*0.70, 0]))
        for i,lbl in enumerate(short):
            cl = GLOW_COL if i == active_row else GRAY_B
            grp.add(Text(lbl,font_size=fsize,color=cl).move_to([-cell*0.70, -i*cell, 0]))
        pred_lbl = Text("q→", font_size=7, color=GLOW_COL)
        pred_lbl.next_to(hl, LEFT, buff=0.04)
        grp.add(pred_lbl)

    # ── fixed mini-legend ─────────────────────────────────────────────────────
    if show_legend:
        legend = VGroup(
            Text("■", font_size=10, color="#0A2463"),
            Text("= high attn  ", font_size=9, color=GRAY_D),
            Text("rows = queries  ·  cols = keys  ·  uniform ≠ uncertain",
                 font_size=9, color=GRAY_D),
        ).arrange(RIGHT, buff=0.12)
        legend.next_to(grp, DOWN, buff=0.14)
        grp.add(legend)

    return grp

# ── 8-head attention grid ────────────────────────────────────────────────────

def attn_heatmap_grid(weights_all_heads, tokens, active_row=None,
                      max_per_head=1.0, compact=False, n_cols=4):
    """
    Draw all heads in an n_cols-wide grid.
    compact=True  → no token labels, tighter spacing (for side-panel use).
    compact=False → token labels on every head, shared legend below (for full-screen).
    """
    n_heads = len(weights_all_heads)
    cells = VGroup()
    for hi, hw in enumerate(weights_all_heads):
        hm = attn_heatmap(hw, tokens, active_row=active_row,
                          max_grid=max_per_head,
                          show_legend=False,
                          show_labels=(not compact))
        lbl = Text(f"H{hi+1}", font_size=8 if compact else 10,
                   color=LAYER_COLS[hi % 4], weight=BOLD)
        lbl.next_to(hm, UP, buff=0.06)
        cells.add(VGroup(lbl, hm))

    rows = VGroup()
    for r in range(0, n_heads, n_cols):
        row = VGroup(*[cells[k] for k in range(r, min(r+n_cols, n_heads))])
        row.arrange(RIGHT, buff=0.14 if compact else 0.22)
        rows.add(row)
    rows.arrange(DOWN, buff=0.14 if compact else 0.22)

    if not compact:
        legend = VGroup(
            Text("■", font_size=9, color="#0A2463"),
            Text("= high  ·  □ = low  ·  gold border = query row  ·  uniform ≠ uncertain",
                 font_size=8, color=GRAY_D),
        ).arrange(RIGHT, buff=0.10)
        legend.next_to(rows, DOWN, buff=0.16)
        return VGroup(rows, legend)
    return rows

# ── bar chart (rank-1 always gold; optional delta hints) ──────────────────────

def bar_chart(probs, prev_probs=None):
    """
    Horizontal bar chart.
    • Rank-1 bar always gold.
    • If prev_probs supplied, small ▲/▼ indicator where prob changed > 3 pp.
    • Consistent 4-submobject structure (bg, bar, tok, pct) for clean Transform.
    """
    grp=VGroup()
    ys=[-i*BAR_STEP for i in range(len(probs))]

    # build a lookup for prev probs by token
    prev_map = {p["token"]: p["prob"] for p in prev_probs} if prev_probs else {}

    for i,p in enumerate(probs):
        y=ys[i]; w=max(p["prob"]*CHART_WIDTH,0.04)
        col=BAR_PALETTE[i]          # rank-1 = gold, rest muted

        bg=Rectangle(width=CHART_WIDTH,height=BAR_H,
                     fill_color=DIM_COL,fill_opacity=0.75,stroke_opacity=0)
        bg.move_to([CHART_BG_LEFT_X+CHART_WIDTH/2,y,0])

        bar=Rectangle(width=w,height=BAR_H,fill_color=col,fill_opacity=0.92,stroke_opacity=0)
        bar.move_to([CHART_BG_LEFT_X+w/2,y,0])

        tok=Text(p["token"],font_size=12,color=WHITE)
        if tok.width>0.78: tok.scale_to_fit_width(0.78)
        tok.move_to([CHART_BG_LEFT_X+LBL_X,y,0])

        # pct text + tiny delta indicator concatenated (keep as single Text for Transform)
        diff = p["prob"] - prev_map.get(p["token"], p["prob"])
        if   diff >  0.03: pct_str = f"{p['prob']*100:.0f}%▲"
        elif diff < -0.03: pct_str = f"{p['prob']*100:.0f}%▼"
        else:              pct_str = f"{p['prob']*100:.0f}%"
        pct_col = UP_COL if diff > 0.03 else (DN_COL if diff < -0.03 else LIGHT_GRAY)
        pct=Text(pct_str,font_size=10,color=pct_col)
        pct.move_to([CHART_BG_LEFT_X+CHART_WIDTH+PCT_X_OFFSET,y,0])

        grp.add(bg,bar,tok,pct)

    grp.shift(UP*(CHART_CENTER_Y-grp.get_center()[1]))
    return grp

# ── Q/K/V mini-diagram ────────────────────────────────────────────────────────

def qkv_diagram(h_vals, n=16):
    """
    Show h (hidden), then three projections Q, K, V as colored vector strips.
    Uses the actual embedding values for h; Q/K/V are toy re-colorings to convey
    the idea of linear projection without requiring stored weight matrices.
    """
    rng = np.random.default_rng(7)
    q_vals = [v + rng.uniform(-0.15, 0.15) for v in h_vals[:n]]
    k_vals = [v + rng.uniform(-0.15, 0.15) for v in h_vals[:n]]
    v_vals = [v + rng.uniform(-0.15, 0.15) for v in h_vals[:n]]

    def labeled_strip(vals, label, col):
        strip = vector_strip(vals, n=n, cell_h=0.22)
        strip.set_width(3.8)
        lbl = Text(label, font_size=14, color=col, weight=BOLD)
        return VGroup(lbl, strip).arrange(RIGHT, buff=0.22)

    h_row = labeled_strip(h_vals[:n], "h₀", H_COL)
    q_row = labeled_strip(q_vals,     "Q  = W_Q · LN(h)", Q_COL)
    k_row = labeled_strip(k_vals,     "K  = W_K · LN(h)", K_COL)
    v_row = labeled_strip(v_vals,     "V  = W_V · LN(h)", V_COL)

    return VGroup(h_row, q_row, k_row, v_row).arrange(DOWN, buff=0.28)

# ── attention flow: arrows from last token to all keys ────────────────────────

def attention_arrows(token_positions, weights_row, cell):
    """
    Horizontal arrows pointing LEFT from the active (last) token position
    to each earlier token, opacity/thickness proportional to weight.
    token_positions: list of 2D points (centers of token chips in world coords)
    weights_row: list of floats, one per previous token
    """
    arrows = VGroup()
    n = len(weights_row)
    if n < 2:
        return arrows
    src = token_positions[-1]   # active token
    for j in range(n):
        w = float(weights_row[j])
        if w < 0.03:
            continue
        tgt = token_positions[j]
        col = interpolate_color(GRAY_D, ManimColor(GLOW_COL), w**0.4)
        stroke = 1.0 + 3.5 * w
        arr = Arrow(
            start=np.array([*src, 0.]), end=np.array([*tgt, 0.]),
            buff=0.22, stroke_width=stroke,
            color=col, tip_length=0.12,
            max_stroke_width_to_length_ratio=100,
        )
        wt = Text(f"{w:.2f}", font_size=9, color=col)
        wt.next_to(arr, UP, buff=0.04)
        arrows.add(arr, wt)
    return arrows

# ── main scene ────────────────────────────────────────────────────────────────

class MoleculeGenerationFull(Scene):
    def construct(self):
        self.camera.background_color = BG_COL
        trace = load_trace()
        steps = trace["steps"]

        self._title_card(trace)
        self._architecture_overview()
        self._deep_dive_step(steps[0], trace.get("deep_dive", {}))
        for step in steps[1:]:
            self._one_step(step)
        self._molecule_reveal(trace)

    # ── scene management ─────────────────────────────────────────────────────

    def _clear_screen(self, run_time=0.22):
        """Fade out everything currently on screen — safety net for leaking mobjects."""
        mobs = list(self.mobjects)
        if mobs:
            self.play(*[FadeOut(m) for m in mobs], run_time=run_time)

    # ── animated numeric helpers ──────────────────────────────────────────────

    def _anim_embedding_addition(self, tv, pv, cv, n=6):
        self._clear_screen()
        title = Text("Dimension-wise addition  (first 6 of 512 dims)",
                     font_size=16, color=GRAY_B).to_edge(UP, buff=0.35)

        # column headers
        hdr = VGroup(
            Text("dim", font_size=10, color=GRAY_C),
            Text("E(t₀)",  font_size=10, color=EMBED_COL),
            Text("+  p₀",  font_size=10, color=EMBED_COL),
            Text("=  x₀",  font_size=10, color=WHITE),
        ).arrange(RIGHT, buff=0.55)

        rows = VGroup()
        cell_objs = []  # (tok_cell, pos_cell, sum_cell) per row
        for i in range(n):
            t_val, p_val, c_val = tv[i], pv[i], cv[i]
            dim_lbl = Text(f"[{i}]", font_size=9, color=GRAY_D)

            def _cell(v, col):
                bg = Square(side_length=0.30,
                            fill_color=_cval(v, max(abs(v) for v in tv[:n]+pv[:n]+cv[:n])+1e-8),
                            fill_opacity=0.85, stroke_color=col, stroke_width=0.8)
                lb = Text(f"{v:+.3f}", font_size=7, color=WHITE)
                if lb.width > 0.28: lb.scale_to_fit_width(0.28)
                return VGroup(bg, lb)

            tc = _cell(t_val, EMBED_COL)
            pc = _cell(p_val, EMBED_COL)
            sc = _cell(c_val, WHITE).set_opacity(0)   # hidden until revealed
            plus  = Text("+", font_size=9, color=GRAY_C)
            eq    = Text("=", font_size=9, color=GRAY_C)
            row = VGroup(dim_lbl, tc, plus, pc, eq, sc).arrange(RIGHT, buff=0.28)
            rows.add(row)
            cell_objs.append((tc, pc, sc))

        block = VGroup(hdr, rows).arrange(DOWN, buff=0.20)
        block.next_to(title, DOWN, buff=0.12)
        self.play(FadeIn(title), FadeIn(hdr), run_time=0.4)
        self.play(FadeIn(rows), run_time=0.4)

        for tc, pc, sc in cell_objs:
            self.play(
                Indicate(tc, color=EMBED_COL, scale_factor=1.25),
                Indicate(pc, color=EMBED_COL, scale_factor=1.25),
                run_time=0.22,
            )
            self.play(sc.animate.set_opacity(1), run_time=0.18)

        self.wait(0.5)
        self.play(FadeOut(VGroup(title, block)), run_time=0.4)

    def _anim_qkv_matmul(self, h_vals, col=None):
        self._clear_screen()
        if col is None: col = LAYER_COLS[0]
        n = 4
        rng = np.random.default_rng(42)
        W   = rng.normal(0, 0.08, (n, n))
        h4  = np.array(h_vals[:n])
        q4  = W @ h4

        title = Text("q = W_Q · LN(h)  —  4-dim slice  (512 in full model)",
                     font_size=16, color=col).to_edge(UP, buff=0.35)

        h_mob  = num_col_strip(h4.tolist(), n=n, col=H_COL)
        h_lbl  = Text("h", font_size=13, color=H_COL, weight=BOLD)
        h_grp  = VGroup(h_lbl, h_mob).arrange(DOWN, buff=0.14)

        W_mob  = mini_matrix_mob(W.tolist(), fs=8, col=WHITE)
        # W_mob structure: VGroup(left_bracket, rows_vgroup, right_bracket)
        W_rows_grp = W_mob[1]   # the VGroup of row VGroups
        W_lbl  = Text("W_Q", font_size=13, color=Q_COL, weight=BOLD)
        W_grp  = VGroup(W_lbl, W_mob).arrange(DOWN, buff=0.14)

        q_cells = num_col_strip([0.0]*n, n=n, col=Q_COL)   # placeholder values
        q_lbl   = Text("q", font_size=13, color=Q_COL, weight=BOLD)
        q_grp   = VGroup(q_lbl, q_cells).arrange(DOWN, buff=0.14)

        mul_sym = Text("×", font_size=18, color=GRAY_B)
        eq_sym  = Text("=", font_size=18, color=GRAY_B)
        row_mob = VGroup(W_grp, mul_sym, h_grp, eq_sym, q_grp).arrange(RIGHT, buff=0.38)
        row_mob.next_to(title, DOWN, buff=0.22)

        # show q_grp dimmed (to be filled) so Transform has a target already on screen
        for cell in q_cells: cell.set_opacity(0.25)
        self.play(FadeIn(title), FadeIn(row_mob), run_time=0.5)

        dot_anchor = VGroup()   # invisible anchor placed below row_mob once
        dot_anchor.next_to(row_mob, DOWN, buff=0.20)
        dot_texts = VGroup()

        for i in range(n):
            w_row_cells = W_rows_grp[i]
            self.play(
                Indicate(w_row_cells, color=Q_COL, scale_factor=1.15),
                Indicate(h_mob,       color=H_COL, scale_factor=1.10),
                run_time=0.28,
            )
            terms = "  +  ".join(f"({W[i,j]:+.2f})({h4[j]:+.2f})" for j in range(n))
            dp_text = Text(f"q[{i}] = {terms} = {q4[i]:+.3f}", font_size=7, color=GRAY_A)
            if dp_text.width > 12.5: dp_text.scale_to_fit_width(12.5)
            # stack below previous texts
            if len(dot_texts) == 0:
                dp_text.next_to(row_mob, DOWN, buff=0.22)
            else:
                dp_text.next_to(dot_texts[-1], DOWN, buff=0.10)
            self.play(FadeIn(dp_text), run_time=0.18)
            dot_texts.add(dp_text)

            real_cell = num_col_strip([q4[i]], n=1, col=Q_COL)
            real_cell.move_to(q_cells[i])
            self.play(
                Transform(q_cells[i], real_cell),
                q_cells[i].animate.set_opacity(1.0),
                run_time=0.20,
            )

        self.wait(0.6)
        self.play(FadeOut(VGroup(title, row_mob, dot_texts)), run_time=0.4)

    def _anim_attention_score(self, q_vals, k_vals, attn_weight, n=4):
        self._clear_screen()
        dk = 64
        q4 = np.array(q_vals[:n]); k4 = np.array(k_vals[:n])
        products = (q4 * k4).tolist()
        raw_score = float(q4 @ k4) / (dk ** 0.5)

        title = Text("Score(BOS→BOS)  =  q · k  /  √64",
                     font_size=17, color=LAYER_COLS[0]).to_edge(UP, buff=0.35)

        q_strip = vector_strip_numbered(q4.tolist(), n=n, cell_h=0.36)
        k_strip = vector_strip_numbered(k4.tolist(), n=n, cell_h=0.36)
        q_lbl = Text("q:", font_size=13, color=Q_COL, weight=BOLD)
        k_lbl = Text("k:", font_size=13, color=K_COL, weight=BOLD)
        q_row = VGroup(q_lbl, q_strip).arrange(RIGHT, buff=0.18)
        k_row = VGroup(k_lbl, k_strip).arrange(RIGHT, buff=0.18)
        strips = VGroup(q_row, k_row).arrange(DOWN, buff=0.28)
        strips.next_to(title, DOWN, buff=0.22)

        self.play(FadeIn(title), FadeIn(strips), run_time=0.5)

        # flash each q[i] × k[i] pair
        sum_val = 0.0
        prod_texts = VGroup()
        for i in range(n):
            self.play(
                Indicate(q_strip[i], color=Q_COL, scale_factor=1.2),
                Indicate(k_strip[i], color=K_COL, scale_factor=1.2),
                run_time=0.22,
            )
            sum_val += products[i]
            pt = Text(f"({q4[i]:+.3f})×({k4[i]:+.3f}) = {products[i]:+.4f}   Σ={sum_val:+.4f}",
                      font_size=8, color=GRAY_A)
            if len(prod_texts) == 0:
                pt.next_to(strips, DOWN, buff=0.22)
            else:
                pt.next_to(prod_texts[-1], DOWN, buff=0.10)
            if pt.width > 12: pt.scale_to_fit_width(12)
            self.play(FadeIn(pt), run_time=0.18)
            prod_texts.add(pt)

        # divide by √dk
        more = Text(f"+ 60 more dims …  full Σ ≈ {sum_val * (dk/n)**0.5:+.3f}",
                    font_size=8, color=GRAY_D)
        more.next_to(prod_texts, DOWN, buff=0.10)
        score_line = Text(
            f"raw score  =  Σ / √{dk}  =  {raw_score:+.4f}   →  softmax  →  w = {attn_weight:.4f}",
            font_size=10, color=GLOW_COL, weight=BOLD,
        )
        score_line.next_to(more, DOWN, buff=0.14)
        if score_line.width > 12: score_line.scale_to_fit_width(12)
        self.play(FadeIn(more), FadeIn(score_line), run_time=0.4)
        self.wait(0.8)
        self.play(FadeOut(VGroup(title, strips, prod_texts, more, score_line)), run_time=0.4)

    def _anim_softmax(self, probs, temperature=0.7):
        self._clear_screen()
        title = Text("Softmax — converting raw scores to probabilities",
                     font_size=17, color=HEAD_COL).to_edge(UP, buff=0.35)

        p = np.array([e["prob"] for e in probs], dtype=float)
        p = np.clip(p, 1e-9, 1)
        logits = np.log(p) * temperature   # approx back-compute

        ws, sfx_mob = softmax_strip(logits.tolist(), temperature=temperature)
        sfx_lbl = Text("top-5 logits  →  exp  →  normalised weight",
                       font_size=10, color=GRAY_C)
        block = VGroup(sfx_lbl, sfx_mob).arrange(DOWN, buff=0.16)
        block.next_to(title, DOWN, buff=0.22)

        denom_txt = Text(
            f"Σ exp(logit) = {sum(np.exp(logits.tolist())):+.4f}  "
            f"(over full {len(probs)}-token vocab shown as top-5 here)",
            font_size=9, color=GRAY_D,
        )
        denom_txt.next_to(block, DOWN, buff=0.20)
        if denom_txt.width > 13: denom_txt.scale_to_fit_width(13)

        self.play(FadeIn(title), FadeIn(sfx_lbl), run_time=0.35)
        for row in sfx_mob:
            self.play(FadeIn(row), run_time=0.18)
        self.play(FadeIn(denom_txt), run_time=0.30)
        self.wait(0.8)
        self.play(FadeOut(VGroup(title, block, denom_txt)), run_time=0.4)

    # ── title ─────────────────────────────────────────────────────────────────
    def _title_card(self, trace):
        title = Text("Transformer Molecule Generation",
                     font_size=40, color=ACCENT_COL, weight=BOLD)
        subs = VGroup(
            Text(trace.get("model","4-layer SELFIES Transformer"),
                 font_size=19, color=GRAY_A),
            Text("Autoregressive generation  ·  SELFIES alphabet",
                 font_size=16, color=GRAY_B),
            Text("Logit-lens per layer  ·  Head-averaged attention  ·  Causal mask",
                 font_size=14, color=GRAY_C),
        ).arrange(DOWN, buff=0.18).next_to(title, DOWN, buff=0.32)
        self.play(Write(title), run_time=1.0)
        self.play(FadeIn(subs), run_time=0.7)
        self.wait(1.8)
        self.play(FadeOut(VGroup(title, subs)))

    # ── architecture overview ──────────────────────────────────────────────────
    def _architecture_overview(self):
        title = Text("What are the blocks?",
                     font_size=30, color=ACCENT_COL, weight=BOLD).to_edge(UP, buff=0.35)

        rows = [
            ("Embedding",  "Token ID  +  Position  →  512-d hidden state", EMBED_COL),
            ("Layer 1",    "LN  →  Causal Self-Attention  →  LN  →  FFN (GELU)", LAYER_COLS[0]),
            ("Layer 2",    "LN  →  Causal Self-Attention  →  LN  →  FFN (GELU)", LAYER_COLS[1]),
            ("Layer 3",    "LN  →  Causal Self-Attention  →  LN  →  FFN (GELU)", LAYER_COLS[2]),
            ("Layer 4",    "LN  →  Causal Self-Attention  →  LN  →  FFN (GELU)", LAYER_COLS[3]),
            ("Output",     "LN  →  lm_head  →  Softmax  →  Sample", HEAD_COL),
        ]

        boxes = VGroup()
        for short, desc, col in rows:
            rect = RoundedRectangle(width=10.0, height=0.56, corner_radius=0.10,
                                    fill_color=col, fill_opacity=0.16,
                                    stroke_color=col, stroke_width=1.8)
            ls = Text(short, font_size=13, color=col, weight=BOLD)
            ls.move_to(rect).shift(LEFT*3.7)
            ld = Text(desc, font_size=12, color=WHITE)
            ld.move_to(rect).shift(RIGHT*0.8)
            boxes.add(VGroup(rect, ls, ld))

        boxes.arrange(DOWN, buff=0.10).next_to(title, DOWN, buff=0.28)
        arrows = VGroup(*[Arrow(a.get_bottom(),b.get_top(),buff=0.04,
                                stroke_width=1.8,color=GRAY_C,tip_length=0.11)
                          for a,b in zip(boxes[:-1],boxes[1:])])
        caption = Text("Each layer refines the token representation.  "
                       "The output head reads the final state and picks the next token.",
                       font_size=13, color=GRAY_C)
        caption.to_edge(DOWN, buff=0.28)

        self.play(Write(title), run_time=0.6)
        for box, arr in zip(boxes, [*arrows, None]):
            self.play(FadeIn(box), run_time=0.22)
            if arr: self.play(GrowArrow(arr), run_time=0.12)
        self.play(FadeIn(caption), run_time=0.4)
        self.wait(1.8)
        self.play(FadeOut(VGroup(title, boxes, arrows, caption)))

    # ── deep dive ─────────────────────────────────────────────────────────────
    def _deep_dive_step(self, step, dd):
        self._dd_intro()
        self._dd_embedding(dd)
        self._dd_layer_full(step, dd)         # Layer 1: QKV + attn + logit lens
        for li in range(1, len(step["layer_top5"])):
            self._dd_layer_compact(li, step)  # Layers 2-4: compact
        self._dd_final(step)

    def _dd_intro(self):
        title = Text("Deep Dive — Generating Token 1",
                     font_size=32, color=GLOW_COL, weight=BOLD).to_edge(UP, buff=0.38)
        q = Text("How does a single ⟨BOS⟩ token become a next-token prediction?",
                 font_size=18, color=WHITE)
        q.next_to(title, DOWN, buff=0.30)

        stages = ["Embed", "Layer 1", "Layer 2", "Layer 3", "Layer 4", "Sample"]
        flow = VGroup()
        for i, s in enumerate(stages):
            col = EMBED_COL if i==0 else (LAYER_COLS[i-1] if i<=4 else HEAD_COL)
            flow.add(Text(s, font_size=14, color=col))
            if i < len(stages)-1:
                flow.add(Text("→", font_size=13, color=GRAY_D))
        flow.arrange(RIGHT, buff=0.16).next_to(q, DOWN, buff=0.45)

        chip = token_chip("⟨BOS⟩", color=EMBED_COL, font_size=22)
        note = Text("Token ID 2  ·  position 0  ·  entering the transformer",
                    font_size=13, color=GRAY_C)
        chip.next_to(flow, DOWN, buff=0.50)
        note.next_to(chip, DOWN, buff=0.20)

        once = Text("This walkthrough runs once.  Steps 2–N show a compact view.",
                    font_size=12, color=GRAY_D).to_edge(DOWN, buff=0.20)

        self.play(Write(title), run_time=0.8)
        self.play(FadeIn(q), run_time=0.5)
        self.play(FadeIn(flow), run_time=0.4)
        self.play(FadeIn(chip), FadeIn(note), run_time=0.4)
        self.play(FadeIn(once), run_time=0.3)
        self.wait(2.0)
        self.play(FadeOut(VGroup(title, q, flow, chip, note, once)))

    def _dd_embedding(self, dd):
        strip = progress_strip(0)
        title = Text("How do we get the first hidden state?",
                     font_size=26, color=EMBED_COL, weight=BOLD).to_edge(UP, buff=0.35)

        formula = Text("xᵢ  =  E(tᵢ)  +  pᵢ", font_size=32, color=WHITE)
        formula.next_to(title, DOWN, buff=0.28)

        N   = dd.get("n_dims", 48)
        tv  = dd.get("tok_emb", [0]*N)
        pv  = dd.get("pos_emb", [0]*N)
        cv  = [a+b for a,b in zip(tv, pv)]

        def make_row(vals, label, col, sym=""):
            s = vector_strip(vals, n=min(N,40)); s.set_width(7.5)
            l = Text(sym+label, font_size=13, color=col)
            return VGroup(l, s).arrange(RIGHT, buff=0.25)

        tok_row = make_row(tv, "Token embedding   E(t₀)", EMBED_COL)
        pos_row = make_row(pv, "Position encoding  p₀",   EMBED_COL, "+ ")
        com_row = make_row(cv, "Hidden state  x₀",         WHITE,    "= ")

        rows = VGroup(tok_row, pos_row, com_row).arrange(DOWN, buff=0.35)
        rows.next_to(formula, DOWN, buff=0.35)

        leg = VGroup(
            Square(side_length=0.22, fill_color=BLUE_E, fill_opacity=.9, stroke_opacity=0),
            Text("negative", font_size=10, color=GRAY_C),
            Square(side_length=0.22, fill_color=WHITE,  fill_opacity=.9, stroke_opacity=0),
            Text("≈ 0",      font_size=10, color=GRAY_C),
            Square(side_length=0.22, fill_color=RED,    fill_opacity=.9, stroke_opacity=0),
            Text("positive", font_size=10, color=GRAY_C),
        ).arrange(RIGHT, buff=0.14)
        leg.next_to(rows, DOWN, buff=0.20)

        takeaway = Text("Token ID and position are combined into one 512-d vector.",
                        font_size=14, color=GRAY_B)
        takeaway.next_to(leg, DOWN, buff=0.18)

        self.play(Write(title), FadeIn(strip), run_time=0.6)
        self.play(Write(formula), run_time=0.5)
        self.play(FadeIn(tok_row), run_time=0.45)
        self.play(FadeIn(pos_row), run_time=0.45)
        self.play(FadeIn(com_row), run_time=0.45)
        self.play(FadeIn(leg), run_time=0.3)
        self.play(FadeIn(takeaway), run_time=0.3)
        self.wait(1.2)
        self.play(FadeOut(VGroup(title, strip, formula, rows, leg, takeaway)), run_time=0.4)
        # ── numeric addition animation (clean screen) ─────────────────────────
        self._anim_embedding_addition(tv, pv, cv, n=6)

    def _dd_layer_full(self, step, dd):
        """Layer 1 — three sub-scenes: QKV · Attention · Logit-lens."""
        li   = 0
        col  = LAYER_COLS[li]
        probs  = step["layer_top5"][li]
        attn_w = (step.get("attn_weights") or [[[ 1.0]]])[li]
        tokens = step["input_tokens"]
        N = dd.get("n_dims", 48)
        h_vals = [a+b for a,b in zip(dd.get("tok_emb",[0]*N), dd.get("pos_emb",[0]*N))]

        # ── QKV sub-scene: coloured strips show what Q/K/V look like ─────────
        strip1 = progress_strip(1)
        t1 = Text("Layer 1  —  Q, K, V Projections",
                  font_size=28, color=col, weight=BOLD).to_edge(UP, buff=0.35)
        q1 = Text("The hidden state splits into three roles: Query · Key · Value",
                  font_size=16, color=GRAY_B).next_to(t1, DOWN, buff=0.28)

        diag = qkv_diagram(h_vals)
        diag.move_to(ORIGIN).shift(DOWN * 0.3)
        if diag.width > 11.0: diag.scale_to_fit_width(11.0)

        take1 = Text("Each of the 8 heads does this independently  (d_k = 64 per head)",
                     font_size=14, color=GRAY_C).to_edge(DOWN, buff=0.45)

        self.play(Write(t1), FadeIn(strip1), run_time=0.6)
        self.play(FadeIn(q1), run_time=0.4)
        self.play(LaggedStart(*[FadeIn(diag[j]) for j in range(len(diag))], lag_ratio=0.15),
                  run_time=1.0)
        self.play(FadeIn(take1), run_time=0.4)
        self.wait(1.5)
        self.play(FadeOut(t1), FadeOut(strip1), FadeOut(q1),
                  FadeOut(take1), *[FadeOut(diag[j]) for j in range(len(diag))],
                  run_time=0.4)
        self.clear()   # ensure nothing leaks from LaggedStart submobjects

        # ── matmul numeric animation (clean screen) ───────────────────────────
        self._anim_qkv_matmul(h_vals, col=col)

        # ── Attention sub-scene: score computation numbers ────────────────────
        rng_qk = np.random.default_rng(7)
        q_anim = [v + rng_qk.uniform(-0.1, 0.1) for v in h_vals[:8]]
        k_anim = [v + rng_qk.uniform(-0.1, 0.1) for v in h_vals[:8]]
        diag_attn_w = float(attn_w[0][0]) if attn_w and len(attn_w[0]) > 0 else 0.5
        self._anim_attention_score(q_anim, k_anim, diag_attn_w, n=4)

        # ── Attention heatmap (clean screen) ─────────────────────────────────
        strip2 = progress_strip(1)
        t2 = Text("Layer 1  —  All 8 attention heads",
                  font_size=28, color=col, weight=BOLD).to_edge(UP, buff=0.35)
        mask_note = Text("Each head learns different routing.  Gold border = query row.  Dark = causal mask.",
                         font_size=12, color=GRAY_C).to_edge(DOWN, buff=0.40)

        attn_heads_step = (step.get("attn_weights_heads") or [None]*4)[li]
        if attn_heads_step:
            hmap = attn_heatmap_grid(attn_heads_step, tokens,
                                     active_row=len(tokens)-1,
                                     max_per_head=1.0, compact=False)
        else:
            hmap = attn_heatmap(attn_w, tokens, active_row=len(tokens)-1, max_grid=2.6)
        hmap.move_to(ORIGIN).shift(DOWN * 0.2)
        if hmap.width > 13.0: hmap.scale_to_fit_width(13.0)

        self.play(Write(t2), FadeIn(strip2), run_time=0.6)
        self.play(FadeIn(hmap), run_time=0.8)
        self.play(FadeIn(mask_note), run_time=0.4)
        self.wait(2.5)
        self.play(FadeOut(VGroup(t2, strip2, hmap, mask_note)))

        # ── Residual + FFN sub-scene ──────────────────────────────────────────
        strip3 = progress_strip(1)
        t3 = Text("Layer 1  —  Residual & FFN",
                  font_size=28, color=col, weight=BOLD).to_edge(UP, buff=0.35)

        f_res = Text("h  ←  h  +  W_o(z)",      font_size=28, color=WHITE)
        d_res = Text("skip connection keeps earlier information alive",
                     font_size=14, color=GRAY_C)
        f_ffn = Text("h  ←  h  +  FFN( LN(h) )", font_size=28, color=WHITE)
        d_ffn = Text("512 → 2048 → 512  with GELU  (adds non-linearity)",
                     font_size=14, color=GRAY_C)

        block = VGroup(
            VGroup(f_res, d_res).arrange(DOWN, buff=0.14),
            VGroup(f_ffn, d_ffn).arrange(DOWN, buff=0.14),
        ).arrange(DOWN, buff=0.55).move_to(ORIGIN).shift(UP * 0.3)

        chart3 = bar_chart(probs)
        c3_lbl = Text("What the model would predict after Layer 1",
                      font_size=13, color=col, weight=BOLD)
        c3_lbl.next_to(chart3, UP, buff=0.16)
        take3 = Text(LAYER_TAKEAWAYS[0], font_size=14, color=GRAY_B).to_edge(DOWN, buff=0.45)
        if take3.width > 13: take3.scale_to_fit_width(13)

        self.play(Write(t3), FadeIn(strip3), run_time=0.6)
        self.play(FadeIn(block[0]), run_time=0.5)
        self.wait(0.8)
        self.play(FadeIn(block[1]), run_time=0.5)
        self.wait(0.8)
        self.play(FadeOut(block))
        self.play(FadeIn(c3_lbl),
                  LaggedStart(*[FadeIn(chart3[j]) for j in range(len(chart3))], lag_ratio=0.06),
                  run_time=0.7)
        self.play(FadeIn(take3), run_time=0.35)
        self.wait(2.2)
        self.play(FadeOut(VGroup(t3, strip3, c3_lbl, chart3, take3)))

    def _dd_layer_compact(self, li, step):
        """Compact view for Layers 2–4 in the deep dive."""
        col    = LAYER_COLS[li]
        probs  = step["layer_top5"][li]
        prev_p = step["layer_top5"][li-1]
        attn_w = (step.get("attn_weights") or [])[li] if step.get("attn_weights") else [[1.0]]
        tokens = step["input_tokens"]

        strip = progress_strip(li+1)
        title = Text(f"Layer {li+1}  —  What changed after this layer?",
                     font_size=24, color=col, weight=BOLD).to_edge(UP, buff=0.32)

        # 8-head attention grid (centre-left)
        attn_heads_li = (step.get("attn_weights_heads") or [None]*4)[li]
        if attn_heads_li:
            hmap = attn_heatmap_grid(attn_heads_li, tokens,
                                     active_row=len(tokens)-1,
                                     max_per_head=0.80, compact=True)
        else:
            hmap = attn_heatmap(attn_w, tokens, active_row=len(tokens)-1, max_grid=2.0)
        hmap.move_to([-2.0, 0.2, 0])
        if hmap.width > 5.5: hmap.scale_to_fit_width(5.5)
        h_lbl = Text("Self-attn  —  all 8 heads", font_size=11, color=GRAY_B)
        h_lbl.next_to(hmap, UP, buff=0.12)

        # bar chart (right)
        chart = bar_chart(probs, prev_probs=prev_p)
        chart_lbl = Text(f"Logit lens — Layer {li+1}", font_size=13, color=col, weight=BOLD)
        chart_lbl.next_to(chart, UP, buff=0.18)

        take = Text(LAYER_TAKEAWAYS[li], font_size=14, color=WHITE)
        take.to_edge(DOWN, buff=0.48)
        if take.width > 13: take.scale_to_fit_width(13)

        note = Text(LAYER_NOTES[li], font_size=12, color=GRAY_C)
        note.next_to(take, UP, buff=0.14)

        self.play(Write(title), FadeIn(strip), run_time=0.55)
        self.play(FadeIn(h_lbl), FadeIn(hmap), run_time=0.55)
        self.play(FadeIn(chart_lbl),
                  LaggedStart(*[FadeIn(chart[j]) for j in range(len(chart))], lag_ratio=0.05),
                  run_time=0.60)
        self.play(FadeIn(note), FadeIn(take), run_time=0.40)
        self.wait(2.0)
        self.play(FadeOut(VGroup(title, strip, h_lbl, hmap, chart_lbl, chart, note, take)))

    def _dd_final(self, step):
        strip = progress_strip(5)
        title = Text("Output Head  →  Sample",
                     font_size=26, color=HEAD_COL, weight=BOLD).to_edge(UP, buff=0.35)
        expl  = VGroup(
            Text("logits  =  W_lm · LN(h)", font_size=24, color=WHITE),
            Text("P(next)  =  softmax( logits / T )", font_size=22, color=GRAY_A),
        ).arrange(DOWN, buff=0.22).next_to(title, DOWN, buff=0.28)

        chart = bar_chart(step["layer_top5"][-1])
        chart_lbl = Text("Final distribution  (Layer 4 logit-lens)", font_size=13, color=HEAD_COL)
        chart_lbl.next_to(chart, UP, buff=0.18)

        sel_chip  = token_chip(step["selected"], color="#1A6B2A", font_size=22)
        win_row   = VGroup(Text("Sampled:", font_size=18, color=GRAY_B), sel_chip).arrange(RIGHT, buff=0.22)
        win_row.next_to(chart, DOWN, buff=0.45)

        self.play(Write(title), FadeIn(strip), run_time=0.7)
        self.play(FadeIn(expl), run_time=0.5)
        self.wait(1.0)
        self.play(FadeOut(VGroup(title, strip, expl)), run_time=0.4)
        # ── softmax numeric breakdown (clean screen) ──────────────────────────
        self._anim_softmax(step["layer_top5"][-1])
        # resume output scene
        strip2 = progress_strip(5)
        title2 = Text("Output Head  →  Sample",
                      font_size=26, color=HEAD_COL, weight=BOLD).to_edge(UP, buff=0.35)
        self.play(Write(title2), FadeIn(strip2), run_time=0.5)
        self.play(FadeIn(chart_lbl),
                  LaggedStart(*[FadeIn(chart[j]) for j in range(len(chart))], lag_ratio=0.05),
                  run_time=0.60)
        self.play(FadeIn(win_row), run_time=0.45)
        self.wait(2.2)
        self.play(FadeOut(VGroup(title2, strip2, chart_lbl, chart, win_row)))

    # ── normal step (steps 2–N): 3-panel with improved heatmap + bar chart ────
    def _one_step(self, step):
        n_layers = len(step["layer_top5"])
        layer_ys = [1.75,0.75,-0.25,-1.25][:n_layers]
        tokens   = step["input_tokens"]
        T        = len(tokens)

        header  = Text(f"Step {step['step']}  —  predicting token #{step['step']}",
                       font_size=20, color=ACCENT_COL, weight=BOLD).to_edge(UP, buff=0.26)
        divider = Line([-7.1,2.68,0],[7.1,2.68,0], stroke_color=GRAY_D, stroke_width=0.8)

        note = Text(
            "Left: transformer blocks  ·  Centre: attention (gold row = query position)  ·  "
            "Right: top-5 next-token distribution",
            font_size=11, color=GRAY_D,
        ).next_to(divider, DOWN, buff=0.13)
        if note.width > 13.5: note.scale_to_fit_width(13.5)

        chips = VGroup(*[token_chip(t, color="#1F4068", font_size=13) for t in tokens])
        chips.arrange(RIGHT, buff=0.11)
        q_mark = Text("→  ?", font_size=16, color=GRAY_A)
        q_mark.next_to(chips, RIGHT, buff=0.14)
        seq_row = VGroup(chips, q_mark)
        in_lbl  = Text("Input:", font_size=13, color=GRAY_B)
        seq_row.next_to(in_lbl, RIGHT, buff=0.18)
        full_seq = VGroup(in_lbl, seq_row)
        if full_seq.width > 12.0: full_seq.scale_to_fit_width(12.0)
        full_seq.move_to([0, INPUT_Y, 0])

        # layer boxes
        l_boxes, l_rects = [], []
        l_arrows = VGroup()
        for i,(y,col) in enumerate(zip(layer_ys,LAYER_COLS[:n_layers])):
            box,rect = layer_box(f"Layer {i+1}", col)
            box.move_to([LAYER_CENTER_X, y, 0])
            l_boxes.append(box); l_rects.append(rect)
        for a,b in zip(l_boxes[:-1],l_boxes[1:]):
            l_arrows.add(Arrow(a.get_bottom(),b.get_top(),buff=0.05,
                               stroke_width=1.3,color=GRAY_D,tip_length=0.09))

        # attention header
        attn_hdr = Text("Self-Attn  (all 8 heads)", font_size=11, color=GRAY_B)
        attn_hdr.move_to([ATTN_CENTER_X, ATTN_CENTER_Y+1.15, 0])

        # chart label / note — single persistent objects, updated in-place each layer
        lbl_y  = CHART_CENTER_Y + n_layers*BAR_STEP/2 + 0.46
        note_y = CHART_CENTER_Y - n_layers*BAR_STEP/2 - 0.40
        chart_lbl  = Text("Layer 1", font_size=13, color=LAYER_COLS[0], weight=BOLD)
        chart_lbl.move_to([CHART_BG_LEFT_X+CHART_WIDTH/2, lbl_y, 0])
        chart_note = Text(LAYER_NOTES[0], font_size=11, color=GRAY_C)
        chart_note.move_to([CHART_BG_LEFT_X+CHART_WIDTH/2, note_y, 0])
        if chart_note.width > 4.0: chart_note.scale_to_fit_width(4.0)

        # pre-build charts and heatmaps for all layers
        raw_attn       = step.get("attn_weights", [])
        raw_attn_heads = step.get("attn_weights_heads", [])
        charts, hmaps = [], []
        for li in range(n_layers):
            charts.append(bar_chart(
                step["layer_top5"][li],
                prev_probs=step["layer_top5"][li-1] if li > 0 else None,
            ))
            heads_li = raw_attn_heads[li] if li < len(raw_attn_heads) else None
            if heads_li:
                hm = attn_heatmap_grid(heads_li, tokens, active_row=T-1,
                                       max_per_head=0.65, compact=True)
            else:
                w = raw_attn[li] if li < len(raw_attn) else [[1.0/T]*T for _ in range(T)]
                hm = attn_heatmap(w, tokens, active_row=T-1, max_grid=1.8)
            hm.move_to([ATTN_CENTER_X, ATTN_CENTER_Y, 0])
            if hm.width > 4.5: hm.scale_to_fit_width(4.5)
            hmaps.append(hm)

        sel_chip  = token_chip(step["selected"], color="#1A6B2A", font_size=16)
        sel_group = VGroup(Text("Sampled:", font_size=14, color=GRAY_B), sel_chip).arrange(RIGHT, buff=0.20)
        sel_group.move_to([0, SELECTED_Y, 0])

        # static objects
        self.play(Write(header), Create(divider), FadeIn(full_seq), run_time=0.60)
        self.play(FadeIn(note), run_time=0.30)
        self.play(*[FadeIn(b) for b in l_boxes], Create(l_arrows),
                  FadeIn(attn_hdr), run_time=0.60)

        active_chart = charts[0].copy()
        active_hmap  = hmaps[0].copy()

        for i,(rect,col) in enumerate(zip(l_rects,LAYER_COLS[:n_layers])):
            self.play(rect.animate.set_stroke(color=GLOW_COL,width=3.5)
                                  .set_fill(opacity=0.40), run_time=0.20)

            # build target label/note mobjects at the same position
            new_lbl  = Text(f"Layer {i+1}", font_size=13, color=col, weight=BOLD)
            new_lbl.move_to(chart_lbl)
            new_note = Text(LAYER_NOTES[i], font_size=11, color=GRAY_C)
            new_note.move_to(chart_note)
            if new_note.width > 4.0: new_note.scale_to_fit_width(4.0)

            if i == 0:
                # first layer: fade in the persistent objects themselves
                self.play(
                    FadeIn(chart_lbl), FadeIn(chart_note),
                    LaggedStart(*[FadeIn(active_chart[j]) for j in range(len(active_chart))],
                                lag_ratio=0.04),
                    LaggedStart(*[FadeIn(active_hmap[j])  for j in range(len(active_hmap))],
                                lag_ratio=0.03),
                    run_time=0.65,
                )
            else:
                # subsequent layers: transform in-place (chart_lbl/note already on screen)
                self.play(
                    Transform(chart_lbl,  new_lbl),
                    Transform(chart_note, new_note),
                    Transform(active_chart, charts[i].copy()),
                    Transform(active_hmap,  hmaps[i].copy()),
                    run_time=0.50,
                )
            self.wait(0.42)
            self.play(rect.animate.set_stroke(color=col,width=2.0)
                                  .set_fill(opacity=0.18), run_time=0.16)

        self.play(FadeIn(sel_group), run_time=0.40)
        self.wait(1.0)
        self.play(FadeOut(VGroup(
            header, divider, note, full_seq,
            *l_boxes, l_arrows, attn_hdr,
            chart_lbl, chart_note, active_chart, active_hmap,
            sel_group,
        )), run_time=0.38)

    # ── molecule reveal ───────────────────────────────────────────────────────
    def _molecule_reveal(self, trace):
        title = Text("Generated Molecule", font_size=34, color=GLOW_COL, weight=BOLD)
        title.to_edge(UP, buff=0.48)
        note  = Text(
            "Each token was sampled from Layer 4's distribution.  "
            "SELFIES guarantees every sequence decodes to a valid molecule.",
            font_size=15, color=GRAY_B,
        ).next_to(title, DOWN, buff=0.24)

        all_toks = trace.get("all_tokens", [])
        if not all_toks:
            all_toks = trace["steps"][-1]["input_tokens"] + \
                       [trace["steps"][-1]["selected"], "<EOS>"]

        chips = VGroup(*[
            token_chip(t, color=(EMBED_COL if t=="<BOS>" else
                                 "#8B0000" if t=="<EOS>" else BLUE_D), font_size=13)
            for t in all_toks if t not in ("<PAD>",)
        ])
        chips.arrange(RIGHT, buff=0.11)
        if chips.width > 13.0: chips.scale_to_fit_width(13.0)
        chips.next_to(note, DOWN, buff=0.42)

        div = Line([-7, chips.get_bottom()[1]-0.18, 0],
                   [ 7, chips.get_bottom()[1]-0.18, 0],
                   stroke_color=GRAY_D, stroke_width=0.8)

        selfies_row = VGroup(
            Text("SELFIES:", font_size=15, color=GRAY_B),
            Text(trace.get("final_selfies","—"), font_size=13, color=ACCENT_COL),
        ).arrange(RIGHT, buff=0.28).next_to(div, DOWN, buff=0.35)
        if selfies_row.width > 13.5: selfies_row.scale_to_fit_width(13.5)

        smiles_row = VGroup(
            Text("SMILES:", font_size=15, color=GRAY_B),
            Text(trace.get("final_smiles","—"), font_size=17, color=WHITE, weight=BOLD),
        ).arrange(RIGHT, buff=0.28).next_to(selfies_row, DOWN, buff=0.26)

        valid = Text("✓  Chemically valid  ·  SELFIES makes invalid strings impossible",
                     font_size=14, color=GREEN).next_to(smiles_row, DOWN, buff=0.32)

        self.play(Write(title), run_time=0.7)
        self.play(FadeIn(note), run_time=0.45)
        self.play(LaggedStart(*[FadeIn(c) for c in chips], lag_ratio=0.07), run_time=0.9)
        self.play(Create(div), run_time=0.3)
        self.play(FadeIn(selfies_row), run_time=0.40)
        self.play(FadeIn(smiles_row),  run_time=0.40)
        self.play(FadeIn(valid),       run_time=0.35)
        self.wait(3.0)


# ── standalone ────────────────────────────────────────────────────────────────

class ArchitectureOnly(Scene):
    def construct(self):
        self.camera.background_color = BG_COL
        MoleculeGenerationFull._architecture_overview(self)


if __name__ == "__main__":
    print(__doc__)
