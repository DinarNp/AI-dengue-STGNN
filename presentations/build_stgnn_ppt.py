"""
Generates: Explain-Dengue_STGNN_Algorithm_Overview.pptx
A plain-language explainer deck (for healthcare, non-CS audience) of the
Spatio-Temporal Graph Neural Network (STGNN) used in the Explain Dengue system.
"""
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.oxml.ns import qn
import copy

# ---------------------------------------------------------------- palette --
NAVY        = RGBColor(0x0F, 0x17, 0x2A)
NAVY2       = RGBColor(0x1E, 0x3A, 0x5F)
SKY         = RGBColor(0x0E, 0xA5, 0xE9)
SKY_LIGHT   = RGBColor(0xE0, 0xF2, 0xFE)
PURPLE      = RGBColor(0x8B, 0x5C, 0xF6)
PURPLE_LT   = RGBColor(0xED, 0xE9, 0xFE)
GREEN       = RGBColor(0x10, 0xB9, 0x81)
GREEN_LT    = RGBColor(0xD1, 0xFA, 0xE5)
RED         = RGBColor(0xEF, 0x44, 0x44)
RED_LT      = RGBColor(0xFE, 0xE2, 0xE2)
AMBER       = RGBColor(0xF5, 0x9E, 0x0B)
AMBER_LT    = RGBColor(0xFE, 0xF3, 0xC7)
WHITE       = RGBColor(0xFF, 0xFF, 0xFF)
GRAY_TXT    = RGBColor(0x47, 0x55, 0x69)
GRAY_SOFT   = RGBColor(0x94, 0xA3, 0xB8)
GRAY_BG     = RGBColor(0xF8, 0xFA, 0xFC)
BORDER      = RGBColor(0xE2, 0xE8, 0xF0)

FONT = 'Calibri'

prs = Presentation()
prs.slide_width  = Inches(13.333)
prs.slide_height = Inches(7.5)
SW, SH = prs.slide_width, prs.slide_height
BLANK = prs.slide_layouts[6]

# ------------------------------------------------------------- utilities --
def add_slide():
    return prs.slides.add_slide(BLANK)

def add_bg(slide, rgb):
    shp = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, SW, SH)
    shp.fill.solid(); shp.fill.fore_color.rgb = rgb
    shp.line.fill.background()
    shp.shadow.inherit = False
    return shp

def no_line(shp):
    shp.line.fill.background()
    shp.shadow.inherit = False

def solid(shp, rgb):
    shp.fill.solid(); shp.fill.fore_color.rgb = rgb

def rect(slide, l, t, w, h, fill=None, line=None, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=None):
    shp = slide.shapes.add_shape(shape, l, t, w, h)
    shp.shadow.inherit = False
    if fill is None:
        shp.fill.background()
    else:
        solid(shp, fill)
    if line is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = line
        shp.line.width = Pt(1)
    try:
        if radius is not None:
            shp.adjustments[0] = radius
    except Exception:
        pass
    return shp

def textbox(slide, l, t, w, h, anchor=None):
    tb = slide.shapes.add_textbox(l, t, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    if anchor is not None:
        tf.vertical_anchor = anchor
    return tb, tf

def style_p(p, text, size=18, color=NAVY, bold=False, italic=False,
            align=PP_ALIGN.LEFT, font=FONT, space_after=6, space_before=0, line_spacing=None):
    p.text = text
    p.font.size = Pt(size)
    p.font.color.rgb = color
    p.font.bold = bold
    p.font.italic = italic
    p.font.name = font
    p.alignment = align
    p.space_after = Pt(space_after)
    p.space_before = Pt(space_before)
    if line_spacing:
        p.line_spacing = line_spacing
    return p

def label_pill(slide, l, t, text, fg=SKY, bg=SKY_LIGHT, size=13, w=None, h=Inches(0.42)):
    w = w or Inches(0.35 + 0.09 * len(text))
    pill = rect(slide, l, t, w, h, fill=bg, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.5)
    tf = pill.text_frame
    tf.margin_left = Inches(0.05); tf.margin_right = Inches(0.05)
    tf.margin_top = 0; tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    style_p(tf.paragraphs[0], text, size=size, color=fg, bold=True, align=PP_ALIGN.CENTER)
    return pill

def footer(slide, page_no, section=""):
    tb, tf = textbox(slide, Inches(0.55), Inches(7.08), Inches(8), Inches(0.35))
    style_p(tf.paragraphs[0], "Explain Dengue · AI-STGNN Early Warning System", size=10, color=GRAY_SOFT)
    tb2, tf2 = textbox(slide, Inches(12.3), Inches(7.08), Inches(0.6), Inches(0.35))
    style_p(tf2.paragraphs[0], str(page_no), size=10, color=GRAY_SOFT, align=PP_ALIGN.RIGHT)

def bullets(slide, l, t, w, h, items, size=17, color=NAVY, space_after=10, line_spacing=1.08):
    """items: list of (text, level) ; level 0 = main bullet, 1 = sub-bullet"""
    tb, tf = textbox(slide, l, t, w, h)
    first = True
    for text, level in items:
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        marker = "●   " if level == 0 else "–   "
        indent = 0 if level == 0 else 0.35
        sz = size if level == 0 else size - 2
        col = color if level == 0 else GRAY_TXT
        style_p(p, marker + text, size=sz, color=col, space_after=space_after, line_spacing=line_spacing)
        p.level = 0
        pPr = p._pPr
        if pPr is None:
            pPr = p._p.get_or_add_pPr()
        pPr.set('marL', str(int(Inches(indent))))
        pPr.set('indent', '0')
    return tb

def add_notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text

def connector(slide, x1, y1, x2, y2, color=GRAY_SOFT, width=1.5, dash=None):
    cn = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, x1, y1, x2, y2)
    cn.line.color.rgb = color
    cn.line.width = Pt(width)
    cn.shadow.inherit = False
    return cn

def arrow_right(slide, l, t, w, h, fill=SKY):
    shp = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, l, t, w, h)
    shp.shadow.inherit = False
    solid(shp, fill)
    shp.line.fill.background()
    return shp

def circle(slide, cx, cy, d, fill=SKY, line=None, label=None, label_size=14, label_color=WHITE):
    shp = slide.shapes.add_shape(MSO_SHAPE.OVAL, cx - d // 2, cy - d // 2, d, d)
    shp.shadow.inherit = False
    solid(shp, fill)
    if line is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = line
        shp.line.width = Pt(1.5)
    if label:
        tf = shp.text_frame
        tf.word_wrap = True
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        style_p(tf.paragraphs[0], label, size=label_size, color=label_color, bold=True, align=PP_ALIGN.CENTER)
    return shp

def kicker_title(slide, kicker, title, title_size=30, top=Inches(0.5), color=NAVY, kicker_color=SKY):
    tb, tf = textbox(slide, Inches(0.55), top, Inches(11.5), Inches(0.4))
    style_p(tf.paragraphs[0], kicker.upper(), size=13, color=kicker_color, bold=True)
    tb2, tf2 = textbox(slide, Inches(0.55), top + Inches(0.35), Inches(12), Inches(0.9))
    style_p(tf2.paragraphs[0], title, size=title_size, color=color, bold=True)
    bar = rect(slide, Inches(0.55), top + Inches(0.35) + Inches(0.78), Inches(0.55), Pt(4),
               fill=SKY, shape=MSO_SHAPE.RECTANGLE)
    return bar

# =============================================================================
# SLIDE 1 — TITLE
# =============================================================================
s = add_slide()
add_bg(s, NAVY)
# soft decorative circles (network motif)
big = rect(s, Inches(9.7), Inches(-1.6), Inches(5.2), Inches(5.2), fill=NAVY2, shape=MSO_SHAPE.OVAL)
big.fill.fore_color.rgb = NAVY2
no_line(big)
big2 = rect(s, Inches(-1.5), Inches(4.6), Inches(4.2), Inches(4.2), fill=NAVY2, shape=MSO_SHAPE.OVAL)
no_line(big2)

# mini network graphic (dots + connecting lines) top-right
node_pts = [(Inches(10.6), Inches(1.35)), (Inches(11.6), Inches(0.95)), (Inches(11.9), Inches(1.95)),
            (Inches(10.9), Inches(2.35)), (Inches(12.4), Inches(1.15))]
for (x1, y1), (x2, y2) in [(node_pts[0], node_pts[1]), (node_pts[0], node_pts[3]),
                            (node_pts[1], node_pts[2]), (node_pts[2], node_pts[3]),
                            (node_pts[1], node_pts[4])]:
    connector(s, x1, y1, x2, y2, color=RGBColor(0x33, 0x50, 0x70), width=1.5)
for (x, y) in node_pts:
    circle(s, x, y, Inches(0.16), fill=SKY)

label_pill(s, Inches(0.6), Inches(1.6), "EXPLAIN DENGUE  ·  AI EARLY-WARNING SYSTEM", fg=SKY, bg=NAVY2, size=13,
           w=Inches(4.3), h=Inches(0.45))

tb, tf = textbox(s, Inches(0.6), Inches(2.25), Inches(10.6), Inches(2.3))
p = style_p(tf.paragraphs[0], "How the AI Behind Explain Dengue", size=40, color=WHITE, bold=True, space_after=2)
p2 = tf.add_paragraph()
style_p(p2, "Actually Works", size=40, color=SKY, bold=True, space_after=2)

tb3, tf3 = textbox(s, Inches(0.6), Inches(4.35), Inches(9.8), Inches(1.15))
style_p(tf3.paragraphs[0],
        "A plain-language guide to the Spatio-Temporal Graph Neural Network (STGNN) — "
        "including how the model itself works and how it sets its risk threshold using "
        "the Endemic Channel method — for colleagues in healthcare, no computer-science background required.",
        size=16, color=RGBColor(0xCB, 0xD5, 0xE1), line_spacing=1.3)

tb4, tf4 = textbox(s, Inches(0.6), Inches(6.55), Inches(8), Inches(0.5))
style_p(tf4.paragraphs[0], "Yogyakarta Special Region · Dengue Surveillance & Prediction Program", size=12, color=GRAY_SOFT)
add_notes(s, "Welcome. Today I'll walk through, in plain language, how the AI model behind Explain Dengue "
             "turns weather, satellite, and case data into an early-warning signal — without assuming any "
             "computer science background. Think of this as opening the hood, not a coding class.")

# =============================================================================
# SLIDE 2 — AGENDA
# =============================================================================
s = add_slide()
add_bg(s, WHITE)
kicker_title(s, "Roadmap", "What We'll Cover")
items = [
    ("1", "The public-health problem — why forecasting dengue is genuinely hard"),
    ("2", "What the system actually produces (in plain terms)"),
    ("3", "The big-picture pipeline: data → model → forecast → alert"),
    ("4", "The four ingredients the model learns from"),
    ("5", "“Spatio” & “Temporal” — space and time, at a glance"),
    ("6", "How the model “thinks” — rules vs. learning"),
    ("7", "Deep dive: the 5 stages inside the STGNN"),
    ("8", "Deep dive: attention, graph convolution & LSTM"),
    ("9", "From a number to a red/green Alert"),
    ("10", "Deep dive: the Endemic Channel risk threshold"),
    ("11", "Why it's called “Explain” Dengue — opening the black box"),
    ("12", "How your team actually uses it, and its limits"),
]
y = Inches(1.7)
for i, (num, text) in enumerate(items):
    col = i % 2
    row = i // 2
    x = Inches(0.6) + col * Inches(6.35)
    yy = y + row * Inches(0.86)
    circ = circle(s, x + Inches(0.28), yy + Inches(0.28), Inches(0.5), fill=SKY_LIGHT, label=num,
                  label_size=15, label_color=SKY)
    tb, tf = textbox(s, x + Inches(0.68), yy + Inches(0.02), Inches(5.5), Inches(0.55))
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    style_p(tf.paragraphs[0], text, size=14, color=NAVY, line_spacing=1.1)
footer(s, 2)
add_notes(s, "Quick roadmap so the audience knows where we're headed — emphasize item 9: the explainability "
             "angle is the whole point of the project's name.")

# =============================================================================
# SLIDE 3 — THE PROBLEM
# =============================================================================
s = add_slide()
add_bg(s, WHITE)
kicker_title(s, "Why This Is Hard", "Dengue Doesn't Follow a Simple Rulebook")
cards = [
    ("🌧", "It's seasonal, but not fixed", "Cases rise and fall with the rainy season, "
     "but the timing shifts year to year with the weather."),
    ("🗺", "It doesn't respect district borders", "Mosquitoes and people move between "
     "neighboring kabupaten/kota — a surge next door often precedes one at home."),
    ("⏳", "Effects are delayed", "Rainfall and humidity don't cause cases the same week — "
     "mosquito breeding and the incubation period create a lag of several weeks."),
    ("0⃣", "Many months have few or zero cases", "Sparse, “zero-heavy” data makes it easy for "
     "a naive model to just predict “zero” and still look accurate on paper."),
]
xs = [Inches(0.6), Inches(6.95)]
ys = [Inches(1.85), Inches(4.35)]
for i, (icon, title, desc) in enumerate(cards):
    x = xs[i % 2]; y = ys[i // 2]
    card = rect(s, x, y, Inches(5.85), Inches(2.15), fill=GRAY_BG, line=BORDER, radius=0.06)
    ic = circle(s, x + Inches(0.55), y + Inches(0.5), Inches(0.65), fill=SKY_LIGHT, label=icon, label_size=20)
    tb, tf = textbox(s, x + Inches(1.05), y + Inches(0.22), Inches(4.6), Inches(0.5))
    style_p(tf.paragraphs[0], title, size=16.5, color=NAVY, bold=True)
    tb2, tf2 = textbox(s, x + Inches(0.35), y + Inches(0.95), Inches(5.2), Inches(1.1))
    style_p(tf2.paragraphs[0], desc, size=13.5, color=GRAY_TXT, line_spacing=1.2)
footer(s, 3)
add_notes(s, "Set up the stakes: this isn't a simple threshold problem. Four reasons a naive rule "
             "(e.g. 'alert if rain > X') will fail: seasonality shifts, cross-district spread, time lags, "
             "and mostly-zero data. This motivates why we need something more sophisticated than a spreadsheet formula.")

# =============================================================================
# SLIDE 4 — WHAT THE SYSTEM PRODUCES
# =============================================================================
s = add_slide()
add_bg(s, WHITE)
kicker_title(s, "The Goal", "What the System Actually Gives You")
sub, tf = textbox(s, Inches(0.55), Inches(1.65), Inches(11.5), Inches(0.5))
style_p(tf.paragraphs[0], "Every month, for each of the 5 regencies in DIY, the system produces two things:", size=15, color=GRAY_TXT)

card1 = rect(s, Inches(0.6), Inches(2.35), Inches(5.85), Inches(3.9), fill=SKY_LIGHT, line=None, radius=0.05)
tb, tf = textbox(s, Inches(0.95), Inches(2.6), Inches(5.2), Inches(0.5))
style_p(tf.paragraphs[0], "📈  A Forecast Number", size=19, color=NAVY, bold=True)
bullets(s, Inches(0.95), Inches(3.25), Inches(5.2), Inches(2.8), [
    ("An estimated dengue case count for the next 1–3 months, per regency", 0),
    ("Based on patterns learned from ~4 years of local case, climate, and satellite data", 0),
    ("Comparable to how a weather forecast estimates rainfall — an informed estimate, not a certainty", 0),
], size=14.5)

card2 = rect(s, Inches(6.85), Inches(2.35), Inches(5.85), Inches(3.9), fill=RED_LT, line=None, radius=0.05)
tb, tf = textbox(s, Inches(7.2), Inches(2.6), Inches(5.2), Inches(0.5))
style_p(tf.paragraphs[0], "🚨  A Risk Flag", size=19, color=NAVY, bold=True)
bullets(s, Inches(7.2), Inches(3.25), Inches(5.2), Inches(2.8), [
    ("Alert or No Alert — is the forecast unusually high for this time of year?", 0),
    ("Judged against that district's own historical normal range, month by month", 0),
    ("Designed to flag early, while there's still time to act — not after a spike has already happened", 0),
], size=14.5)
footer(s, 4)
add_notes(s, "Ground the audience: strip away the AI jargon and describe the two concrete outputs "
             "a health officer actually sees on the dashboard — a number, and a red/green flag. Everything "
             "in the rest of the talk is 'how do we responsibly get to these two things'.")

# =============================================================================
# SLIDE 5 — BIG PICTURE PIPELINE
# =============================================================================
s = add_slide()
add_bg(s, WHITE)
kicker_title(s, "The Big Picture", "From Raw Data to a Dashboard Alert")

steps = [
    ("📊", "Collect Data", "Case reports, weather,\nsatellite vegetation, location", SKY_LIGHT, SKY),
    ("🧠", "STGNN Model", "Learns space + time\npatterns from history", PURPLE_LT, PURPLE),
    ("🔮", "Forecast", "Predicted cases per\nregency, next 1–3 months", SKY_LIGHT, SKY),
    ("⚖️", "Compare to Normal", "Is this higher than usual\nfor this month?", AMBER_LT, AMBER),
    ("🚨", "Dashboard Alert", "Alert / No Alert shown\nto health staff & public", RED_LT, RED),
]
x0 = Inches(0.5)
box_w = Inches(2.05)
gap = Inches(0.42)
y0 = Inches(2.7)
box_h = Inches(2.55)
for i, (icon, title, desc, bg, fg) in enumerate(steps):
    x = x0 + i * (box_w + gap)
    card = rect(s, x, y0, box_w, box_h, fill=bg, line=None, radius=0.08)
    circle(s, x + box_w // 2, y0 + Inches(0.55), Inches(0.75), fill=WHITE, label=icon, label_size=22)
    tb, tf = textbox(s, x + Inches(0.08), y0 + Inches(1.05), box_w - Inches(0.16), Inches(0.5))
    style_p(tf.paragraphs[0], title, size=14.5, color=NAVY, bold=True, align=PP_ALIGN.CENTER)
    tb2, tf2 = textbox(s, x + Inches(0.08), y0 + Inches(1.55), box_w - Inches(0.16), Inches(0.9))
    style_p(tf2.paragraphs[0], desc, size=11.5, color=GRAY_TXT, align=PP_ALIGN.CENTER, line_spacing=1.15)
    if i < len(steps) - 1:
        arrow_right(s, x + box_w + Inches(0.03), y0 + box_h/2 - Inches(0.14), gap - Inches(0.06), Inches(0.28), fill=GRAY_SOFT)

note, tf = textbox(s, Inches(0.55), Inches(5.7), Inches(11.8), Inches(1.1))
style_p(tf.paragraphs[0],
        "The model itself (“STGNN”) is the engine in the middle. The rest of this deck focuses on "
        "that one box — what “Spatio-Temporal Graph Neural Network” actually means, one word at a time.",
        size=14, color=GRAY_TXT, italic=True, line_spacing=1.25)
footer(s, 5)
add_notes(s, "Walk left to right. Emphasize this is a pipeline, and the scary-sounding model name is just "
             "one stage. Everything before it is familiar (data collection); everything after it is familiar "
             "(comparing to a normal range, like a lab reference range, then flagging).")

# =============================================================================
# SLIDE 6 — FOUR INGREDIENTS (DATA)
# =============================================================================
s = add_slide()
add_bg(s, WHITE)
kicker_title(s, "Ingredients", "What Data Feeds the Model")
ingredients = [
    ("🦟", "Case History", "Past monthly dengue case counts per regency — the model's memory of what actually happened.", SKY),
    ("☁️", "Climate", "Temperature, humidity, rainfall, wind, pressure, cloud cover — conditions that drive mosquito breeding.", AMBER),
    ("🌱", "Vegetation (NDVI)", "A satellite “greenness” index — a proxy for vegetation and standing water where mosquitoes breed.", GREEN),
    ("📍", "Geography", "Each regency's location — used to work out which districts are neighbors (see next slide).", PURPLE),
]
x0 = Inches(0.6); w = Inches(2.85); gap = Inches(0.2); y0 = Inches(1.95); h = Inches(3.9)
for i, (icon, title, desc, col) in enumerate(ingredients):
    x = x0 + i * (w + gap)
    card = rect(s, x, y0, w, h, fill=GRAY_BG, line=BORDER, radius=0.07)
    topbar = rect(s, x, y0, w, Inches(0.12), fill=col, shape=MSO_SHAPE.RECTANGLE)
    circle(s, x + w/2, y0 + Inches(0.85), Inches(0.9), fill=WHITE, line=col, label=icon, label_size=26)
    tb, tf = textbox(s, x + Inches(0.15), y0 + Inches(1.55), w - Inches(0.3), Inches(0.6))
    style_p(tf.paragraphs[0], title, size=15.5, color=NAVY, bold=True, align=PP_ALIGN.CENTER)
    tb2, tf2 = textbox(s, x + Inches(0.2), y0 + Inches(2.15), w - Inches(0.4), Inches(1.6))
    style_p(tf2.paragraphs[0], desc, size=12.5, color=GRAY_TXT, align=PP_ALIGN.CENTER, line_spacing=1.2)
footer(s, 6)
add_notes(s, "This slide grounds the abstract in things clinicians already understand: humidity and rainfall "
             "driving mosquito breeding is entomology 101. NDVI is the one unfamiliar term — explain it "
             "simply as a satellite 'greenness/standing-water' proxy.")

# =============================================================================
# SLIDE 7 — SPATIO (GRAPH)
# =============================================================================
s = add_slide()
add_bg(s, WHITE)
kicker_title(s, "“Spatio” — Space", "Neighboring Districts Inform Each Other")

left, tf = textbox(s, Inches(0.6), Inches(1.9), Inches(5.7), Inches(4.6))
style_p(tf.paragraphs[0], "Dengue doesn't stop at an administrative border.", size=16, color=NAVY, bold=True, space_after=12)
p2 = tf.add_paragraph()
style_p(p2, "So the model builds a simple map connecting each regency to its nearby and "
            "environmentally-similar neighbors — much like a referral network between clinics.",
        size=14.5, color=GRAY_TXT, space_after=16, line_spacing=1.25)
b = bullets(s, Inches(0.6), Inches(3.55), Inches(5.6), Inches(2.6), [
    ("Each regency is a “node” on this map", 0),
    ("Nodes are connected to their 3 nearest neighboring regencies", 0),
    ("At every step, information flows along these connections — a rise in one district nudges its neighbors' forecasts too", 0),
], size=14)

# right: simple graph diagram of 5 regency nodes
gx, gy = Inches(9.4), Inches(4.1)
positions = {
    "Sleman":       (Inches(9.4), Inches(1.95)),
    "Kota Yogya":   (Inches(9.4), Inches(3.55)),
    "Bantul":       (Inches(8.0), Inches(4.85)),
    "Kulon Progo":  (Inches(10.8), Inches(4.85)),
    "Gunung Kidul": (Inches(9.9), Inches(6.15)),
}
edges = [("Sleman","Kota Yogya"), ("Kota Yogya","Bantul"), ("Kota Yogya","Kulon Progo"),
         ("Bantul","Gunung Kidul"), ("Kota Yogya","Gunung Kidul"), ("Bantul","Kulon Progo")]
for a, b_ in edges:
    x1, y1 = positions[a]; x2, y2 = positions[b_]
    connector(s, x1, y1, x2, y2, color=SKY, width=1.75)
node_colors = [SKY, PURPLE, GREEN, AMBER, RED]
for i, (name, (x, y)) in enumerate(positions.items()):
    circle(s, x, y, Inches(0.85), fill=node_colors[i % len(node_colors)])
    tb, tf = textbox(s, x - Inches(0.75), y + Inches(0.48), Inches(1.5), Inches(0.35))
    style_p(tf.paragraphs[0], name, size=10.5, color=NAVY, bold=True, align=PP_ALIGN.CENTER)
footer(s, 7)
add_notes(s, "This is the 'Graph' in Graph Neural Network. Keep the visual simple: five dots, some lines. "
             "The key clinical point — a surge in a neighboring district is itself a risk signal, the same "
             "way a rise in cases at a neighboring puskesmas's catchment area would raise your own suspicion.")

# =============================================================================
# SLIDE 8 — TEMPORAL
# =============================================================================
s = add_slide()
add_bg(s, WHITE)
kicker_title(s, "“Temporal” — Time", "Reading the Recent Trend, Not Just Today")

tb, tf = textbox(s, Inches(0.6), Inches(1.75), Inches(11.8), Inches(0.85))
style_p(tf.paragraphs[0],
        "Instead of looking at only the latest month, the model reviews a short window of recent months — "
        "the same way a clinician reads a trend chart, not a single data point.",
        size=15, color=GRAY_TXT, line_spacing=1.25)

# timeline
ty = Inches(3.0)
tl_x0, tl_x1 = Inches(0.9), Inches(11.4)
connector(s, tl_x0, ty, tl_x1, ty, color=BORDER, width=2)
months = ["Month\nT-3", "Month\nT-2", "Month\nT-1", "Month\nT\n(now)", "Forecast\nT+1"]
xs = [Inches(1.3), Inches(3.9), Inches(6.5), Inches(9.1), Inches(11.0)]
for i, (mx, label) in enumerate(zip(xs, months)):
    is_forecast = (i == len(months) - 1)
    fill = RED if is_forecast else SKY
    circle(s, mx, ty, Inches(0.5), fill=fill)
    tb, tf = textbox(s, mx - Inches(0.85), ty + Inches(0.35), Inches(1.7), Inches(0.7))
    style_p(tf.paragraphs[0], label, size=11.5, color=NAVY, bold=is_forecast, align=PP_ALIGN.CENTER, line_spacing=1.05)
    if is_forecast:
        tb2, tf2 = textbox(s, mx - Inches(1.0), ty - Inches(1.0), Inches(2.0), Inches(0.55))
        style_p(tf2.paragraphs[0], "← what we\nare predicting", size=10.5, color=RED, italic=True, align=PP_ALIGN.CENTER, line_spacing=1.0)

card = rect(s, Inches(0.6), Inches(4.6), Inches(11.6), Inches(1.9), fill=SKY_LIGHT, line=None, radius=0.06)
tb, tf = textbox(s, Inches(1.0), Inches(4.85), Inches(10.8), Inches(0.4))
style_p(tf.paragraphs[0], "“Attention” — the model's way of deciding what matters most", size=15.5, color=NAVY, bold=True)
tb2, tf2 = textbox(s, Inches(1.0), Inches(5.3), Inches(10.8), Inches(1.05))
style_p(tf2.paragraphs[0],
        "For each forecast, the model automatically weighs which of the recent months mattered most — "
        "e.g. giving more weight to “the rainy month 6 weeks ago” than to a quiet month further back, "
        "much like a clinician weighting a recent lab trend more heavily than an old baseline.",
        size=13, color=GRAY_TXT, line_spacing=1.25)
footer(s, 8)
add_notes(s, "This slide covers both the sliding time-window idea and the attention mechanism, in one breath. "
             "The lag concept (rain now, cases weeks later) ties straight back to slide 3's 'effects are delayed' point.")

# =============================================================================
# SLIDE 9 — NEURAL NETWORK IN PLAIN TERMS
# =============================================================================
s = add_slide()
add_bg(s, WHITE)
kicker_title(s, "Under the Hood", "How the Model “Learns” — No Maths Required")

left = rect(s, Inches(0.6), Inches(1.9), Inches(5.7), Inches(4.6), fill=GRAY_BG, line=BORDER, radius=0.05)
tb, tf = textbox(s, Inches(0.95), Inches(2.15), Inches(5.0), Inches(0.5))
style_p(tf.paragraphs[0], "The old way", size=16, color=NAVY, bold=True)
bullets(s, Inches(0.95), Inches(2.7), Inches(5.0), Inches(3.5), [
    ("A person writes fixed rules by hand", 0),
    ("e.g. “IF rainfall > X AND humidity > Y THEN alert”", 1),
    ("Brittle — breaks when conditions shift, and can't weigh many factors at once", 0),
], size=14.5)

right = rect(s, Inches(6.9), Inches(1.9), Inches(5.8), Inches(4.6), fill=SKY_LIGHT, line=None, radius=0.05)
tb, tf = textbox(s, Inches(7.25), Inches(2.15), Inches(5.1), Inches(0.5))
style_p(tf.paragraphs[0], "The STGNN way", size=16, color=NAVY, bold=True)
bullets(s, Inches(7.25), Inches(2.7), Inches(5.1), Inches(3.5), [
    ("Shown ~4 years of real examples: what conditions preceded real outbreaks and real quiet months", 0),
    ("It adjusts its own internal “weights” until its estimates best match what actually happened", 0),
    ("This is “training” — comparable to a resident building clinical pattern-recognition after seeing many cases, except done mathematically over thousands of examples", 0),
], size=14.5)
footer(s, 9)
add_notes(s, "The core analogy for the whole talk: hand-written rules vs. learned pattern recognition from "
             "examples. Avoid the words 'gradient descent' or 'backpropagation' entirely — 'the model "
             "adjusts itself until its guesses match reality' is enough.")

# =============================================================================
# SLIDE 10 — INSIDE THE MODEL: FIVE-STAGE PIPELINE
# =============================================================================
s = add_slide()
add_bg(s, WHITE)
kicker_title(s, "Deep Dive", "Inside the STGNN: Five Stages, Every Forecast")

stages = [
    ("①", "Input\nEmbedding", "The past 4 months of case, climate, NDVI & location\ndata are put on one common internal scale."),
    ("②", "Spatio-Temporal\nAttention", "4 parallel comparisons weigh which of those\n4 months matters most for this forecast."),
    ("③", "Graph\nConvolution ×3", "3 rounds of “consulting neighbors” let a district's\nsummary absorb what nearby regencies are seeing."),
    ("④", "Bidirectional\nLSTM", "Reads the sequence forward and backward, then\ncondenses it into one summary per district."),
    ("⑤", "Two Prediction\nHeads", "One estimates “will anything happen”, the other\n“how much” — combined into the forecast."),
]
x0 = Inches(0.45); box_w = Inches(2.32); gap = Inches(0.15); y0 = Inches(2.15); box_h = Inches(3.55)
for i, (num, title, desc) in enumerate(stages):
    x = x0 + i * (box_w + gap)
    card = rect(s, x, y0, box_w, box_h, fill=PURPLE_LT, line=None, radius=0.07)
    circle(s, x + box_w/2, y0 + Inches(0.55), Inches(0.75), fill=PURPLE, label=num, label_size=22)
    tb, tf = textbox(s, x + Inches(0.08), y0 + Inches(1.15), box_w - Inches(0.16), Inches(0.75))
    style_p(tf.paragraphs[0], title, size=14, color=NAVY, bold=True, align=PP_ALIGN.CENTER, line_spacing=1.05)
    tb2, tf2 = textbox(s, x + Inches(0.14), y0 + Inches(1.95), box_w - Inches(0.28), Inches(1.55))
    style_p(tf2.paragraphs[0], desc, size=10.8, color=GRAY_TXT, align=PP_ALIGN.CENTER, line_spacing=1.2)
    if i < len(stages) - 1:
        arrow_right(s, x + box_w + Inches(0.005), y0 + box_h/2 - Inches(0.13), gap - Inches(0.01), Inches(0.26), fill=GRAY_SOFT)

note, tf = textbox(s, Inches(0.55), Inches(6.0), Inches(11.9), Inches(0.9))
style_p(tf.paragraphs[0],
        "The next 3 slides zoom into stages ② ③ ④ — the parts that make this a "
        "“Spatio-Temporal Graph Neural Network” rather than an ordinary forecasting model.",
        size=13, color=GRAY_TXT, italic=True, line_spacing=1.2)
footer(s, 10)
add_notes(s, "This is the literal forward pass of the STGNNDenguePredictor model, translated into 5 plain "
             "stages: input projection, spatio-temporal attention, 3 graph-convolution layers with residual "
             "connections, a bidirectional LSTM, then the zero-probability and count heads. Set expectations "
             "that the next few slides zoom into the middle three.")

# =============================================================================
# SLIDE 11 — ZOOM IN: SPATIO-TEMPORAL ATTENTION
# =============================================================================
s = add_slide()
add_bg(s, WHITE)
kicker_title(s, "Deep Dive · Stage ②", "Zoom In: Spatio-Temporal Attention")

left, tf = textbox(s, Inches(0.6), Inches(1.85), Inches(6.5), Inches(4.7))
style_p(tf.paragraphs[0], "For every forecast, the model asks:", size=15.5, color=NAVY, bold=True, space_after=10)
p = tf.add_paragraph()
style_p(p, "“Of the last 4 months, which ones actually look relevant to right now?”",
        size=14.5, color=GRAY_TXT, italic=True, space_after=16, line_spacing=1.25)
bullets(s, Inches(0.6), Inches(3.35), Inches(6.3), Inches(3.0), [
    ("It compares this month's conditions against each of the other months, producing a similarity score for each one", 0),
    ("Those scores are turned into weights that add up to 100% — a higher weight means “pay more attention to this month”", 0),
    ("This runs 4 times in parallel (“4 attention heads”), each free to specialise — e.g. one head may track sudden rainfall spikes, another slow seasonal drift — then all 4 views are merged", 0),
], size=13.5, space_after=12)

# right: weighted timeline visual
diag = rect(s, Inches(7.5), Inches(1.9), Inches(5.25), Inches(4.5), fill=GRAY_BG, line=BORDER, radius=0.05)
ty = Inches(5.55)
months2 = ["T-3", "T-2", "T-1", "T"]
xs2 = [Inches(8.1), Inches(9.15), Inches(10.2), Inches(11.35)]
weights = [0.10, 0.15, 0.55, 0.20]  # illustrative attention weights, sum ~1
target = (Inches(12.3), Inches(3.0))
tb, tf = textbox(s, Inches(7.75), Inches(2.1), Inches(4.8), Inches(0.4))
style_p(tf.paragraphs[0], "Illustrative attention weights", size=12, color=GRAY_TXT, italic=True)
for mx, w, lab in zip(xs2, weights, months2):
    thickness = 1 + w * 10
    connector(s, mx, ty, target[0], target[1], color=SKY, width=thickness)
for mx, w, lab in zip(xs2, weights, months2):
    circle(s, mx, ty, Inches(0.55), fill=SKY_LIGHT, line=SKY, label=lab, label_size=13, label_color=NAVY)
    tb, tf = textbox(s, mx - Inches(0.5), ty + Inches(0.35), Inches(1.0), Inches(0.35))
    style_p(tf.paragraphs[0], f"{int(w*100)}%", size=11.5, color=SKY, bold=True, align=PP_ALIGN.CENTER)
circle(s, target[0], target[1], Inches(0.6), fill=RED, label="Now", label_size=12)
footer(s, 11)
add_notes(s, "This mirrors the SpatioTemporalAttention module: Query/Key/Value projections over the time "
             "window, softmax-normalised attention scores, 4 heads run in parallel then merged. Keep the "
             "maths word 'softmax' out of the room — 'turned into weights that add up to 100%' is enough. "
             "The example weights on the right are illustrative, not literal output.")

# =============================================================================
# SLIDE 12 — ZOOM IN: GRAPH CONVOLUTION
# =============================================================================
s = add_slide()
add_bg(s, WHITE)
kicker_title(s, "Deep Dive · Stage ③", "Zoom In: Graph Convolution — Neighbors Talking")

tb, tf = textbox(s, Inches(0.6), Inches(1.75), Inches(11.9), Inches(0.9))
style_p(tf.paragraphs[0],
        "Recall the neighbor map from earlier. The model doesn't just look at it once — it runs "
        "3 rounds of “consulting neighbors”, so influence can travel further across the network each round.",
        size=14, color=GRAY_TXT, line_spacing=1.25)

rounds = ["Round 1", "Round 2", "Round 3"]
round_desc = ["Each district blends in\nits direct neighbors' signal", "Neighbors' updated signal —\nwhich already includes their\nown neighbors — spreads further", "After 3 rounds, a district can be\nindirectly influenced by regencies\nit isn't even directly connected to"]
mini_positions = {
    "A": (0.0, -0.55), "B": (0.0, 0.15), "C": (-0.55, 0.75), "D": (0.55, 0.75), "E": (0.05, 1.35),
}
mini_edges = [("A","B"), ("B","C"), ("B","D"), ("C","E"), ("B","E"), ("C","D")]
panel_w = Inches(3.7)
gap2 = Inches(0.35)
x0r = Inches(0.65)
y0r = Inches(2.85)
for i, rname in enumerate(rounds):
    px = x0r + i * (panel_w + gap2)
    panel = rect(s, px, y0r, panel_w, Inches(3.55), fill=GRAY_BG, line=BORDER, radius=0.06)
    tb, tf = textbox(s, px + Inches(0.15), y0r + Inches(0.12), panel_w - Inches(0.3), Inches(0.4))
    style_p(tf.paragraphs[0], rname, size=14.5, color=PURPLE, bold=True, align=PP_ALIGN.CENTER)
    cx0 = px + panel_w/2
    cy0 = y0r + Inches(1.55)
    shade = SKY if i == 0 else (PURPLE if i == 1 else RED)
    for a, b_ in mini_edges:
        ax, ay = mini_positions[a]; bx, by = mini_positions[b_]
        connector(s, cx0 + Inches(ax*1.05), cy0 + Inches(ay*0.95), cx0 + Inches(bx*1.05), cy0 + Inches(by*0.95),
                  color=shade, width=1.6 + i*0.5)
    for name, (nx, ny) in mini_positions.items():
        circle(s, cx0 + Inches(nx*1.05), cy0 + Inches(ny*0.95), Inches(0.32), fill=shade)
    tb2, tf2 = textbox(s, px + Inches(0.2), y0r + Inches(2.55), panel_w - Inches(0.4), Inches(0.95))
    style_p(tf2.paragraphs[0], round_desc[i], size=10.8, color=GRAY_TXT, align=PP_ALIGN.CENTER, line_spacing=1.15)
    if i < len(rounds) - 1:
        arrow_right(s, px + panel_w + Inches(0.02), y0r + Inches(1.65), gap2 - Inches(0.04), Inches(0.24), fill=GRAY_SOFT)

note2, tf = textbox(s, Inches(0.65), Inches(6.55), Inches(11.9), Inches(0.55))
style_p(tf.paragraphs[0],
        "Each round adds to what a district already knew rather than replacing it (a “residual” connection) — "
        "so local signal is never simply overwritten by neighbors.", size=11.5, color=GRAY_TXT, italic=True, line_spacing=1.15)
footer(s, 12)
add_notes(s, "This covers the 3 GraphConvLayer rounds in the model, each followed by a residual add "
             "(h = h + h_new) so a district doesn't lose its own local signal as neighbor information mixes "
             "in. The graph itself is the same k=3 nearest-neighbor map from the earlier 'Spatio' slide — "
             "this slide is about what happens ON that map, repeated 3 times.")

# =============================================================================
# SLIDE 13 — ZOOM IN: BIDIRECTIONAL LSTM
# =============================================================================
s = add_slide()
add_bg(s, WHITE)
kicker_title(s, "Deep Dive · Stage ④", "Zoom In: Building a Memory of the Trend")

tb, tf = textbox(s, Inches(0.6), Inches(1.8), Inches(11.9), Inches(0.9))
style_p(tf.paragraphs[0],
        "After attention and graph convolution, each district's 4-month sequence is read once more — "
        "this time to build a single condensed “memory” to hand to the final prediction step.",
        size=14, color=GRAY_TXT, line_spacing=1.25)

fy1 = Inches(3.1)
fy2 = Inches(4.35)
fx0, fx1 = Inches(1.1), Inches(9.6)
connector(s, fx0, fy1, fx1, fy1, color=SKY, width=2.5)
arrow_right(s, fx1 - Inches(0.05), fy1 - Inches(0.13), Inches(0.5), Inches(0.26), fill=SKY)
tb, tf = textbox(s, fx0, fy1 - Inches(0.55), Inches(4.0), Inches(0.4))
style_p(tf.paragraphs[0], "Forward pass — reads T-3 → T (chronological)", size=12.5, color=SKY, bold=True)

connector(s, fx1, fy2, fx0, fy2, color=PURPLE, width=2.5)
arrow_right(s, fx0 - Inches(0.02), fy2 - Inches(0.13), Inches(0.5), Inches(0.26), fill=PURPLE)
tb, tf = textbox(s, fx0, fy2 + Inches(0.2), Inches(4.6), Inches(0.4))
style_p(tf.paragraphs[0], "Backward pass — reads T → T-3 (in reverse)", size=12.5, color=PURPLE, bold=True)

for mx, lab in zip([Inches(1.5), Inches(4.05), Inches(6.6), Inches(9.15)], ["T-3","T-2","T-1","T"]):
    connector(s, mx, fy1, mx, fy2, color=BORDER, width=1)
    tb, tf = textbox(s, mx - Inches(0.4), fy1 + Inches(0.55), Inches(0.8), Inches(0.35))
    style_p(tf.paragraphs[0], lab, size=11, color=NAVY, align=PP_ALIGN.CENTER)

box = rect(s, Inches(10.3), Inches(3.35), Inches(2.35), Inches(1.45), fill=PURPLE_LT, line=None, radius=0.1)
tb, tf = textbox(s, Inches(10.45), Inches(3.55), Inches(2.05), Inches(1.05))
style_p(tf.paragraphs[0], "Combined\nmemory per\ndistrict", size=13, color=NAVY, bold=True, align=PP_ALIGN.CENTER, line_spacing=1.1)

tb3, tf3 = textbox(s, Inches(0.6), Inches(5.35), Inches(11.9), Inches(1.2))
style_p(tf3.paragraphs[0],
        "Why both directions? Reading only forward can miss how the sequence resolves; reading only "
        "backward can miss how it built up. Combining both is like reviewing a patient's chart start-to-end "
        "and then end-to-start — catching trends a single pass could miss — before writing the final "
        "impression that stage ⑤ acts on.", size=13, color=GRAY_TXT, line_spacing=1.25)
footer(s, 13)
add_notes(s, "This is the bidirectional LSTM. Keep it simple: two passes over the same 4-month window, "
             "concatenated into one summary vector per district, which becomes the input to the final "
             "zero-probability and count heads covered on the next slide.")

# =============================================================================
# SLIDE 14 — TWO-STEP / ZERO-INFLATION
# =============================================================================
s = add_slide()
add_bg(s, WHITE)
kicker_title(s, "Deep Dive · Stage ⑤", "Will There Even Be Cases This Month?")

tb, tf = textbox(s, Inches(0.6), Inches(1.7), Inches(11.8), Inches(0.7))
style_p(tf.paragraphs[0],
        "Many months have zero or very few cases. So the model doesn't guess a single number directly — "
        "it reasons in two steps, like a triage process:", size=14.5, color=GRAY_TXT, line_spacing=1.2)

step1 = rect(s, Inches(0.7), Inches(2.65), Inches(5.5), Inches(3.6), fill=AMBER_LT, line=None, radius=0.06)
circle(s, Inches(0.7)+Inches(0.7), Inches(2.65)+Inches(0.7), Inches(0.9), fill=WHITE, line=AMBER, label="1", label_size=26, label_color=AMBER)
tb, tf = textbox(s, Inches(1.55), Inches(2.85), Inches(4.5), Inches(0.75))
style_p(tf.paragraphs[0], "Is a rise even likely?", size=16.5, color=NAVY, bold=True, line_spacing=1.05)
tb2, tf2 = textbox(s, Inches(1.0), Inches(3.75), Inches(5.0), Inches(2.3))
style_p(tf2.paragraphs[0],
        "A screening step estimates the probability that this district will see any meaningful case "
        "activity this month at all — similar to a screening test that first asks “is this patient in "
        "the at-risk group?” before ordering more detail.", size=13.5, color=GRAY_TXT, line_spacing=1.25)

step2 = rect(s, Inches(6.9), Inches(2.65), Inches(5.7), Inches(3.6), fill=SKY_LIGHT, line=None, radius=0.06)
circle(s, Inches(6.9)+Inches(0.7), Inches(2.65)+Inches(0.7), Inches(0.9), fill=WHITE, line=SKY, label="2", label_size=26, label_color=SKY)
tb, tf = textbox(s, Inches(7.75), Inches(2.85), Inches(4.6), Inches(0.75))
style_p(tf.paragraphs[0], "If so, roughly how many?", size=16.5, color=NAVY, bold=True, line_spacing=1.05)
tb2, tf2 = textbox(s, Inches(7.2), Inches(3.75), Inches(5.15), Inches(2.3))
style_p(tf2.paragraphs[0],
        "A second estimate then predicts the likely case count, assuming activity does occur. "
        "The two steps are combined into the single forecast number shown on the dashboard.",
        size=13.5, color=GRAY_TXT, line_spacing=1.25)

arrow_right(s, Inches(6.25), Inches(4.2), Inches(0.6), Inches(0.35), fill=GRAY_SOFT)

formula = rect(s, Inches(0.7), Inches(6.35), Inches(11.9), Inches(0.72), fill=NAVY, line=None, radius=0.15)
tb, tf = textbox(s, Inches(0.9), Inches(6.5), Inches(11.5), Inches(0.45))
tf.vertical_anchor = MSO_ANCHOR.MIDDLE
style_p(tf.paragraphs[0], "Final forecast  =  ( 1 − chance of no activity )  ×  expected count if active",
        size=15, color=WHITE, bold=True, align=PP_ALIGN.CENTER)
footer(s, 14)
add_notes(s, "This slide explains the 'zero-inflated' dual-head design without ever using that term — "
             "and is literally Stage 5 from the pipeline overview a few slides back. The triage analogy "
             "(screen first, then quantify) is intuitive to clinicians and matches exactly what the model "
             "architecture does: a probability head and a count head, multiplied together — shown as the "
             "formula strip at the bottom.")

# =============================================================================
# SLIDE 15 — WHAT IS AN ENDEMIC CHANNEL
# =============================================================================
s = add_slide()
add_bg(s, WHITE)
kicker_title(s, "Risk Threshold", "What Is an “Endemic Channel”?")

left, tf = textbox(s, Inches(0.6), Inches(1.85), Inches(6.0), Inches(4.7))
style_p(tf.paragraphs[0],
        "A raw forecast number isn't useful on its own — it needs context. That context comes from a "
        "method already familiar in public-health surveillance:", size=14.5, color=GRAY_TXT, space_after=14, line_spacing=1.25)
p = tf.add_paragraph()
style_p(p, "the Endemic Channel.", size=19, color=NAVY, bold=True, space_after=14)
bullets(s, Inches(0.6), Inches(3.55), Inches(6.0), Inches(3.0), [
    ("A well-established surveillance tool (used for dengue and other endemic diseases, e.g. in SKDR/EWARS-style reporting) that plots several years of history for the same calendar period to define what “normal” looks like", 0),
    ("It draws a corridor — not a single number — because normal activity naturally varies month to month and place to place", 0),
    ("Typically split into zones: a Safe zone (below normal), an Alert/Watch zone (near the upper edge), and an Outbreak zone (above it)", 0),
], size=13, space_after=12)

# right: generic endemic-channel chart mockup
chart_l, chart_t, chart_w, chart_h = Inches(7.1), Inches(1.95), Inches(5.6), Inches(4.5)
rect(s, chart_l, chart_t, chart_w, chart_h, fill=GRAY_BG, line=BORDER, radius=0.04)
zones = [("Outbreak zone", RED_LT, RED, 0.85), ("Alert / Watch zone", AMBER_LT, AMBER, 1.1), ("Safe zone", GREEN_LT, GREEN, 1.85)]
zy = chart_t + Inches(0.35)
for label, bg, fg, hgt in zones:
    zh = Inches(hgt)
    rect(s, chart_l + Inches(0.35), zy, chart_w - Inches(0.7), zh, fill=bg, line=None, shape=MSO_SHAPE.RECTANGLE)
    tb, tf = textbox(s, chart_l + Inches(0.5), zy + Inches(0.06), Inches(3.4), Inches(0.35))
    style_p(tf.paragraphs[0], label, size=12, color=fg, bold=True)
    zy += zh
tb, tf = textbox(s, chart_l + Inches(0.35), chart_t + chart_h - Inches(0.35), Inches(4.9), Inches(0.3))
style_p(tf.paragraphs[0], "Same calendar period, across several past years →", size=10.5, color=GRAY_SOFT, italic=True)
footer(s, 15)
add_notes(s, "Ground this in vocabulary the audience already knows from SKDR/EWARS-style dengue and "
             "diarrhea surveillance — 'Kanal Endemis' / endemic channel. The exact zone count/labels vary "
             "by programme; the concept is universal: several years of same-period history define what's "
             "normal, and a corridor (not one number) captures natural variation.")

# =============================================================================
# SLIDE 16 — HOW THE SYSTEM BUILDS ITS ENDEMIC CHANNEL
# =============================================================================
s = add_slide()
add_bg(s, WHITE)
kicker_title(s, "Risk Threshold", "How Explain Dengue Builds Each Channel")

tb, tf = textbox(s, Inches(0.6), Inches(1.75), Inches(11.9), Inches(0.85))
style_p(tf.paragraphs[0],
        "The system builds a separate endemic channel for every regency AND every calendar month — "
        "because each district's seasonality is different, and January isn't compared to July.",
        size=14, color=GRAY_TXT, line_spacing=1.25)

steps3 = [
    ("1", "Gather history", "Take that district's actual case counts for that same calendar month, across all prior years on record (2021 → last year)"),
    ("2", "Find the “normal”", "Compute the historical mean and standard deviation (spread) of those values"),
    ("3", "Set the threshold", "Alert threshold  =  mean  +  1.25 × standard deviation"),
]
x0s = Inches(0.6); ws = Inches(3.85); gaps = Inches(0.2); y0s = Inches(2.75); hs = Inches(2.15)
for i, (num, title, desc) in enumerate(steps3):
    x = x0s + i * (ws + gaps)
    card = rect(s, x, y0s, ws, hs, fill=SKY_LIGHT if i < 2 else RED_LT, line=None, radius=0.08)
    circle(s, x + Inches(0.55), y0s + Inches(0.5), Inches(0.6), fill=WHITE, line=SKY if i < 2 else RED,
           label=num, label_size=18, label_color=(SKY if i < 2 else RED))
    tb, tf = textbox(s, x + Inches(1.05), y0s + Inches(0.22), ws - Inches(1.2), Inches(0.55))
    style_p(tf.paragraphs[0], title, size=14.5, color=NAVY, bold=True)
    tb2, tf2 = textbox(s, x + Inches(0.3), y0s + Inches(0.95), ws - Inches(0.6), Inches(1.1))
    style_p(tf2.paragraphs[0], desc, size=11.8, color=GRAY_TXT, line_spacing=1.2,
            bold=(i == 2), align=(PP_ALIGN.CENTER if i == 2 else PP_ALIGN.LEFT))
    if i < len(steps3) - 1:
        arrow_right(s, x + ws + Inches(0.02), y0s + hs/2 - Inches(0.13), gaps - Inches(0.04), Inches(0.26), fill=GRAY_SOFT)

note3, tf = textbox(s, Inches(0.6), Inches(5.15), Inches(11.9), Inches(0.55))
style_p(tf.paragraphs[0],
        "If a forecast for that district/month is above this threshold → Alert. If it's within the channel → No Alert. "
        "(With fewer than 2 prior years on record yet, the system falls back to that single available year.)",
        size=13, color=GRAY_TXT, italic=True, line_spacing=1.2)

# mini reference-range visual
chart_l, chart_t, chart_w, chart_h = Inches(0.9), Inches(5.85), Inches(6.4), Inches(1.35)
rect(s, chart_l, chart_t, chart_w, chart_h, fill=GRAY_BG, line=BORDER, radius=0.06)
band2 = rect(s, chart_l + Inches(0.25), chart_t + Inches(0.55), Inches(3.6), Inches(0.55), fill=GREEN_LT, line=None, shape=MSO_SHAPE.RECTANGLE)
tb, tf = textbox(s, chart_l + Inches(0.25), chart_t + Inches(0.15), Inches(4.0), Inches(0.35))
style_p(tf.paragraphs[0], "Historical channel for “Sleman, July”", size=10.5, color=GREEN, bold=True)
mk = chart_l + Inches(5.0)
connector(s, mk, chart_t + Inches(0.15), mk, chart_t + Inches(1.15), color=RED, width=2.5)
circle(s, mk, chart_t + Inches(0.15), Inches(0.15), fill=RED)
tb, tf = textbox(s, mk - Inches(0.75), chart_t + Inches(1.02), Inches(1.5), Inches(0.3))
style_p(tf.paragraphs[0], "This forecast", size=10, color=RED, bold=True, align=PP_ALIGN.CENTER)

right2, tf = textbox(s, Inches(7.6), Inches(5.85), Inches(5.1), Inches(1.35))
style_p(tf.paragraphs[0], "Conceptually the same as comparing a lab value to its reference range for a "
           "given context — a value outside the expected band gets flagged for attention.",
        size=11.8, color=GRAY_TXT, line_spacing=1.2)
footer(s, 16)
add_notes(s, "This is the literal alert_threshold logic in public.py: numpy mean + 1.25 * sample std of "
             "same-month DengueCase.cases from 2021 through year-1, computed separately per regency. "
             "Emphasize 'per district, per month' — Sleman's July threshold is not Kulon Progo's July "
             "threshold, and January isn't compared to July.")

# =============================================================================
# SLIDE 17 — WHY 1.25 STANDARD DEVIATIONS
# =============================================================================
s = add_slide()
add_bg(s, WHITE)
kicker_title(s, "Risk Threshold", "Why 1.25 Standard Deviations?")

left, tf = textbox(s, Inches(0.6), Inches(1.95), Inches(6.6), Inches(4.5))
style_p(tf.paragraphs[0],
        "This isn't an arbitrary number — it's a deliberately-tuned sensitivity setting.",
        size=15.5, color=NAVY, bold=True, space_after=14, line_spacing=1.2)
bullets(s, Inches(0.6), Inches(2.75), Inches(6.5), Inches(3.4), [
    ("Assuming a fairly typical spread of month-to-month values, mean + 1.25 SD sits above roughly 9 out of every 10 similar past months for that district and month", 0),
    ("So an Alert isn't triggered by ordinary wobble — only when a forecast is genuinely unusual for that specific place and time of year", 0),
    ("It's a tunable dial: a stricter cut-off (e.g. 2 SD) would alert less often but catch only larger surges; a looser one (e.g. 1 SD) would alert more often, trading specificity for earlier warning", 0),
], size=13.5, space_after=14)

card = rect(s, Inches(7.6), Inches(2.1), Inches(5.1), Inches(4.1), fill=NAVY, line=None, radius=0.07)
tb, tf = textbox(s, Inches(7.95), Inches(2.4), Inches(4.4), Inches(0.5))
style_p(tf.paragraphs[0], "In numbers", size=16, color=SKY, bold=True)
rows2 = [("Cut-off used", "mean + 1.25 SD"), ("≈ top", "~10–11% most unusual months"),
         ("Looser (more sensitive)", "1.0 SD → more alerts"), ("Stricter (less sensitive)", "2.0 SD → fewer alerts")]
yy2 = Inches(3.1)
for k, v in rows2:
    tb, tf = textbox(s, Inches(7.95), yy2, Inches(2.1), Inches(0.55))
    style_p(tf.paragraphs[0], k, size=11.5, color=RGBColor(0xCB,0xD5,0xE1), line_spacing=1.1)
    tb2, tf2 = textbox(s, Inches(10.05), yy2, Inches(2.4), Inches(0.55))
    style_p(tf2.paragraphs[0], v, size=12.5, color=WHITE, bold=True, align=PP_ALIGN.RIGHT, line_spacing=1.1)
    yy2 += Inches(0.72)
footer(s, 17)
add_notes(s, "Statistically: for a roughly normal distribution, z=1.25 leaves about a 10.6% upper tail — "
             "'roughly the top 10%' is an honest simplification for a non-technical audience. Real monthly "
             "dengue counts are not perfectly normal (often right-skewed), so treat this as intuition, not "
             "an exact probability claim. The key message: 1.25 SD is a chosen sensitivity dial, not a law "
             "of nature, and could be revisited with the clinical team if the false-alert rate feels wrong "
             "in practice.")

# =============================================================================
# SLIDE 18 — EXPLAINABILITY
# =============================================================================
s = add_slide()
add_bg(s, NAVY)
kicker_title(s, "Not a Black Box", "Why It's Called “Explain” Dengue", color=WHITE, kicker_color=SKY)

tb, tf = textbox(s, Inches(0.6), Inches(1.8), Inches(11.8), Inches(0.9))
style_p(tf.paragraphs[0],
        "Most AI models just hand you a number. This system is built to also show its reasoning, "
        "so health staff can judge whether to trust a given alert.", size=15.5, color=RGBColor(0xCB,0xD5,0xE1), line_spacing=1.25)

cards = [
    ("🔍", "Attention weights", "Exposes which recent months the model leaned on most for a given forecast — not just the final number."),
    ("⚖️", "Feature importance", "Shows which input — rainfall, humidity, past cases, vegetation — moved the forecast the most."),
    ("📋", "Historical comparison", "Every alert is shown next to the actual historical trend, so staff can sanity-check it visually."),
]
x0 = Inches(0.6); w = Inches(3.85); gap = Inches(0.25); y0 = Inches(3.0); h = Inches(3.1)
for i, (icon, title, desc) in enumerate(cards):
    x = x0 + i * (w + gap)
    card = rect(s, x, y0, w, h, fill=NAVY2, line=None, radius=0.07)
    circle(s, x + w/2, y0 + Inches(0.65), Inches(0.8), fill=SKY, label=icon, label_size=22)
    tb, tf = textbox(s, x + Inches(0.2), y0 + Inches(1.25), w - Inches(0.4), Inches(0.55))
    style_p(tf.paragraphs[0], title, size=15, color=WHITE, bold=True, align=PP_ALIGN.CENTER)
    tb2, tf2 = textbox(s, x + Inches(0.25), y0 + Inches(1.8), w - Inches(0.5), Inches(1.2))
    style_p(tf2.paragraphs[0], desc, size=12, color=RGBColor(0xCB,0xD5,0xE1), align=PP_ALIGN.CENTER, line_spacing=1.2)
footer(s, 18)
add_notes(s, "This is the emotional/credibility core of the talk for a clinical audience: the system doesn't "
             "ask them to blindly trust a black box. Emphasize that the model exposes its own attention "
             "weights and that feature importance was measured directly on this project's data.")

# =============================================================================
# SLIDE 19 — HOW STAFF USE IT
# =============================================================================
s = add_slide()
add_bg(s, WHITE)
kicker_title(s, "In Practice", "How Your Team Actually Uses It")
bullets(s, Inches(0.6), Inches(1.9), Inches(6.1), Inches(4.6), [
    ("Public Dashboard — anyone can view current conditions and the 3-month outlook per regency", 0),
    ("Risk Monitor (Admin / Health District staff) — the detailed view behind each alert, including the reasoning above", 0),
    ("Forecasts refresh monthly as new case, climate, and satellite data arrive", 0),
    ("Meant to support planning — timing fogging/larvicide activity, community advisories, and resource allocation — ahead of a projected rise", 0),
], size=15.5, space_after=18)

right = rect(s, Inches(7.1), Inches(1.9), Inches(5.6), Inches(4.6), fill=SKY_LIGHT, line=None, radius=0.05)
tb, tf = textbox(s, Inches(7.45), Inches(2.15), Inches(5.0), Inches(0.5))
style_p(tf.paragraphs[0], "Who sees what", size=16, color=NAVY, bold=True)
rows = [("Public / Guest", "Dashboard & Statistics only"),
        ("Health District staff", "+ Risk Monitor for their own regency"),
        ("Admin", "+ Risk Monitor for all regencies, full detail")]
yy = Inches(2.85)
for role, access in rows:
    rect(s, Inches(7.45), yy, Inches(4.9), Inches(1.05), fill=WHITE, line=BORDER, radius=0.1)
    tb, tf = textbox(s, Inches(7.7), yy + Inches(0.12), Inches(4.4), Inches(0.4))
    style_p(tf.paragraphs[0], role, size=14, color=NAVY, bold=True)
    tb2, tf2 = textbox(s, Inches(7.7), yy + Inches(0.52), Inches(4.4), Inches(0.4))
    style_p(tf2.paragraphs[0], access, size=12.5, color=GRAY_TXT)
    yy += Inches(1.2)
footer(s, 19)
add_notes(s, "Bridge from theory to the actual product screens they'll use day to day — and clarify the "
             "role-based access so people know where to look for what they're allowed to see.")

# =============================================================================
# SLIDE 20 — LIMITATIONS
# =============================================================================
s = add_slide()
add_bg(s, WHITE)
kicker_title(s, "Use It Wisely", "What This Tool Is — and Isn't")

left = rect(s, Inches(0.6), Inches(1.9), Inches(5.7), Inches(4.6), fill=RED_LT, line=None, radius=0.05)
tb, tf = textbox(s, Inches(0.95), Inches(2.15), Inches(5.0), Inches(0.5))
style_p(tf.paragraphs[0], "It is NOT…", size=16, color=NAVY, bold=True)
bullets(s, Inches(0.95), Inches(2.7), Inches(5.0), Inches(3.5), [
    ("A diagnostic tool for individual patients", 0),
    ("A guarantee — forecasts carry uncertainty, like any weather forecast", 0),
    ("A replacement for field surveillance, lab-confirmed testing, or clinical judgment", 0),
], size=14.5)

right = rect(s, Inches(6.9), Inches(1.9), Inches(5.8), Inches(4.6), fill=GREEN_LT, line=None, radius=0.05)
tb, tf = textbox(s, Inches(7.25), Inches(2.15), Inches(5.1), Inches(0.5))
style_p(tf.paragraphs[0], "It IS…", size=16, color=NAVY, bold=True)
bullets(s, Inches(7.25), Inches(2.7), Inches(5.1), Inches(3.5), [
    ("An early-warning aid — one more input into planning decisions", 0),
    ("Only as good as the data feeding it — accuracy depends on complete, timely case & climate reporting", 0),
    ("Regularly re-validated and retrained as conditions and reporting patterns change", 0),
    ("Its endemic channel needs enough historical years per district to be reliable — early on, it falls back to a single prior year", 0),
], size=13.5)
footer(s, 20)
add_notes(s, "Important credibility slide — be upfront about limitations so the tool is trusted for what "
             "it's good at (screening/prioritization) and not mistaken for something it isn't (diagnosis, certainty).")

# =============================================================================
# SLIDE 21 — KEY TAKEAWAYS
# =============================================================================
s = add_slide()
add_bg(s, NAVY)
kicker_title(s, "Summary", "Key Takeaways", color=WHITE, kicker_color=SKY)
items = [
    "The model looks at Space (neighboring regencies) and Time (recent months) together — that's the “Spatio-Temporal” in STGNN.",
    "Inside it: attention picks which recent months matter, graph convolution lets neighboring districts inform each other over 3 rounds, and a bidirectional LSTM condenses it all into one memory per district.",
    "It reasons in two steps — is a rise likely at all, then how large — to handle mostly-zero real-world data.",
    "A forecast becomes an Alert only when it crosses that regency's own Endemic Channel — its historical normal for that specific month, built from mean + 1.25 SD of prior years.",
    "It shows its reasoning (attention weights, feature importance) so staff can judge, not just trust, each alert.",
]
tb, tf = textbox(s, Inches(0.7), Inches(1.75), Inches(11.9), Inches(4.9))
first = True
for it in items:
    p = tf.paragraphs[0] if first else tf.add_paragraph()
    first = False
    style_p(p, "✓   " + it, size=15.5, color=WHITE, space_after=16, line_spacing=1.25)
footer(s, 21)
add_notes(s, "Recap in five sentences — if the audience remembers nothing else, these five lines are the talk. "
             "The endemic-channel line is the one most likely to spark questions from a healthcare audience — "
             "be ready to restate the mean + 1.25 SD, per-district-per-month formula from memory.")

# =============================================================================
# SLIDE 16 — THANK YOU / Q&A
# =============================================================================
s = add_slide()
add_bg(s, NAVY)
big = rect(s, Inches(-1.6), Inches(-1.6), Inches(5.2), Inches(5.2), fill=NAVY2, shape=MSO_SHAPE.OVAL)
no_line(big)
big2 = rect(s, Inches(10.5), Inches(4.6), Inches(4.2), Inches(4.2), fill=NAVY2, shape=MSO_SHAPE.OVAL)
no_line(big2)
tb, tf = textbox(s, Inches(0.8), Inches(2.9), Inches(11.5), Inches(1.2))
style_p(tf.paragraphs[0], "Thank You", size=44, color=WHITE, bold=True, align=PP_ALIGN.CENTER)
tb2, tf2 = textbox(s, Inches(0.8), Inches(3.95), Inches(11.5), Inches(0.6))
style_p(tf2.paragraphs[0], "Questions & Discussion", size=18, color=SKY, align=PP_ALIGN.CENTER)
tb3, tf3 = textbox(s, Inches(0.8), Inches(6.6), Inches(11.5), Inches(0.5))
style_p(tf3.paragraphs[0], "Explain Dengue · AI-STGNN Early Warning System · Yogyakarta Special Region",
        size=11, color=GRAY_SOFT, align=PP_ALIGN.CENTER)
add_notes(s, "Open the floor. Likely questions to be ready for: how accurate is it in practice, how often "
             "does it retrain, what happens when case reporting is late/incomplete, and who to contact to "
             "report a suspected false alert.")

out_path = "Explain-Dengue_STGNN_Algorithm_Overview.pptx"
prs.save(out_path)
print("Saved:", out_path, "| slides:", len(prs.slides.__iter__.__self__._sldIdLst))
