"""Dark Stadium Pro UI theme, custom inline SVG crests/flags, and broadcast UI components.

Keeps all visual styling, CSS overrides, offline SVG brand/team emblems, and Match Center
scoreboard helpers isolated from the core analytics logic in `app.py`.
"""
from __future__ import annotations

import hashlib
import html
from typing import Any

try:
    import streamlit as st
except ImportError:  # pragma: no cover - allows SVG helpers & unit tests in API-only CI
    st = None  # type: ignore[assignment]

DARK_PITCH_BG = "#0B1220"
DARK_CARD_BG = "#0F172A"
NEON_GREEN = "#00E59B"
TACTICAL_BLUE = "#38BDF8"
GOAL_GOLD = "#F59E0B"
FAULT_CORAL = "#F43F5E"


def get_brand_logo_svg(size: int = 48) -> str:
    """Custom inline SVG crest logo for Football Tactical AI (zero external dependencies)."""
    return f"""<svg width="{size}" height="{size}" viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg" aria-label="Football Tactical AI Logo">
  <defs>
    <linearGradient id="ftaShieldGrad" x1="6" y1="4" x2="58" y2="60" gradientUnits="userSpaceOnUse">
      <stop offset="0%" stop-color="#0F2938"/>
      <stop offset="55%" stop-color="#0B1528"/>
      <stop offset="100%" stop-color="#06211D"/>
    </linearGradient>
    <linearGradient id="ftaNeonStroke" x1="8" y1="6" x2="56" y2="58" gradientUnits="userSpaceOnUse">
      <stop offset="0%" stop-color="#00E59B"/>
      <stop offset="50%" stop-color="#38BDF8"/>
      <stop offset="100%" stop-color="#00E59B"/>
    </linearGradient>
  </defs>
  <path d="M32 4L55 12.5V30.5C55 45.2 45.3 55.6 32 60C18.7 55.6 9 45.2 9 30.5V12.5L32 4Z"
        fill="url(#ftaShieldGrad)" stroke="url(#ftaNeonStroke)" stroke-width="2.4"/>
  <!-- Tactical radar rings -->
  <circle cx="32" cy="31" r="16" stroke="#38BDF8" stroke-opacity="0.28" stroke-width="1.2" stroke-dasharray="3 3"/>
  <circle cx="32" cy="31" r="10.5" stroke="#00E59B" stroke-opacity="0.45" stroke-width="1.2"/>
  <line x1="16" y1="31" x2="48" y2="31" stroke="#38BDF8" stroke-opacity="0.22" stroke-width="1"/>
  <line x1="32" y1="15" x2="32" y2="47" stroke="#38BDF8" stroke-opacity="0.22" stroke-width="1"/>
  <!-- Geometric football pentagon core -->
  <polygon points="32,23 39.2,28.2 36.4,36.6 27.6,36.6 24.8,28.2"
           fill="#00E59B" fill-opacity="0.92" stroke="#070B14" stroke-width="1.4"/>
  <circle cx="32" cy="31" r="2.2" fill="#070B14"/>
  <!-- Tactical pass vector dots -->
  <circle cx="43.5" cy="21.5" r="2.2" fill="#F59E0B"/>
  <circle cx="20.5" cy="39.5" r="2.0" fill="#38BDF8"/>
  <path d="M22.2 38.2L30 32.5L41.8 22.8" stroke="#F59E0B" stroke-width="1.4" stroke-linecap="round" stroke-opacity="0.85"/>
</svg>"""


# Stylized offline SVG flags for World Cup 2022 national teams (rendered inside crisp circular emblem)
_NATIONAL_FLAGS: dict[str, str] = {
    "morocco": (
        '<rect width="48" height="48" fill="#C1272D"/>'
        '<polygon points="24,13 26.7,21.2 35.3,21.2 28.3,26.2 31,34.4 24,29.3 17,34.4 19.7,26.2 12.7,21.2 21.3,21.2" '
        'fill="none" stroke="#006233" stroke-width="2.4" stroke-linejoin="round"/>'
    ),
    "canada": (
        '<rect width="13" height="48" fill="#D80621"/>'
        '<rect x="13" width="22" height="48" fill="#FFFFFF"/>'
        '<rect x="35" width="13" height="48" fill="#D80621"/>'
        '<path d="M24 14L26 20L30 18.5L28 24L31 25.5L26.5 28L27 31H25V35H23V31H21L21.5 28L17 25.5L20 24L18 18.5L22 20Z" fill="#D80621"/>'
    ),
    "france": (
        '<rect width="16" height="48" fill="#002395"/>'
        '<rect x="16" width="16" height="48" fill="#FFFFFF"/>'
        '<rect x="32" width="16" height="48" fill="#ED2939"/>'
    ),
    "argentina": (
        '<rect width="48" height="16" fill="#74ACDF"/>'
        '<rect y="16" width="48" height="16" fill="#FFFFFF"/>'
        '<rect y="32" width="48" height="16" fill="#74ACDF"/>'
        '<circle cx="24" cy="24" r="4.5" fill="#F6B40E"/>'
    ),
    "spain": (
        '<rect width="48" height="12" fill="#AA151B"/>'
        '<rect y="12" width="48" height="24" fill="#F1BF00"/>'
        '<rect y="36" width="48" height="12" fill="#AA151B"/>'
        '<rect x="12" y="18" width="7" height="11" rx="2" fill="#AA151B" stroke="#7C2D12" stroke-width="1"/>'
    ),
    "croatia": (
        '<rect width="48" height="16" fill="#FF0000"/>'
        '<rect y="16" width="48" height="16" fill="#FFFFFF"/>'
        '<rect y="32" width="48" height="16" fill="#171796"/>'
        '<rect x="18" y="17" width="12" height="14" rx="2" fill="#FFFFFF" stroke="#FF0000" stroke-width="1.5"/>'
        '<rect x="19" y="18" width="5" height="5" fill="#FF0000"/><rect x="24" y="23" width="5" height="5" fill="#FF0000"/>'
    ),
    "portugal": (
        '<rect width="19" height="48" fill="#006600"/>'
        '<rect x="19" width="29" height="48" fill="#FF0000"/>'
        '<circle cx="19" cy="24" r="7" fill="#FFCC00" stroke="#991B1B" stroke-width="1.2"/>'
        '<rect x="16" y="20" width="6" height="8" rx="2" fill="#FFFFFF" stroke="#FF0000" stroke-width="1.2"/>'
    ),
    "brazil": (
        '<rect width="48" height="48" fill="#009C3B"/>'
        '<polygon points="24,7 43,24 24,41 5,24" fill="#FFDF00"/>'
        '<circle cx="24" cy="24" r="8" fill="#002776"/>'
        '<path d="M16.5 23.2C21.5 21.8 27 22.8 31.5 25.5" stroke="#FFFFFF" stroke-width="1.8" fill="none"/>'
    ),
    "england": (
        '<rect width="48" height="48" fill="#FFFFFF"/>'
        '<rect x="20" width="8" height="48" fill="#CE1124"/>'
        '<rect y="20" width="48" height="8" fill="#CE1124"/>'
    ),
    "germany": (
        '<rect width="48" height="16" fill="#111111"/>'
        '<rect y="16" width="48" height="16" fill="#DD0000"/>'
        '<rect y="32" width="48" height="16" fill="#FFCE00"/>'
    ),
    "netherlands": (
        '<rect width="48" height="16" fill="#AE1C28"/>'
        '<rect y="16" width="48" height="16" fill="#FFFFFF"/>'
        '<rect y="32" width="48" height="16" fill="#21468B"/>'
    ),
    "belgium": (
        '<rect width="16" height="48" fill="#111111"/>'
        '<rect x="16" width="16" height="48" fill="#FAE042"/>'
        '<rect x="32" width="16" height="48" fill="#ED2939"/>'
    ),
    "japan": (
        '<rect width="48" height="48" fill="#FFFFFF"/>'
        '<circle cx="24" cy="24" r="10.5" fill="#BC002D"/>'
    ),
    "qatar": (
        '<rect width="48" height="48" fill="#8A1538"/>'
        '<polygon points="0,0 14,0 19,6 14,12 19,18 14,24 19,30 14,36 19,42 14,48 0,48" fill="#FFFFFF"/>'
    ),
    "ecuador": (
        '<rect width="48" height="24" fill="#FFD100"/>'
        '<rect y="24" width="48" height="12" fill="#0072CE"/>'
        '<rect y="36" width="48" height="12" fill="#EF3340"/>'
        '<circle cx="24" cy="24" r="5" fill="#78350F" stroke="#FDE047" stroke-width="1.2"/>'
    ),
    "united states": (
        '<rect width="48" height="48" fill="#FFFFFF"/>'
        '<rect y="0" width="48" height="6" fill="#B22234"/><rect y="12" width="48" height="6" fill="#B22234"/>'
        '<rect y="24" width="48" height="6" fill="#B22234"/><rect y="36" width="48" height="6" fill="#B22234"/>'
        '<rect width="23" height="24" fill="#3C3B6E"/>'
        '<circle cx="7" cy="7" r="1.5" fill="#FFF"/><circle cx="15" cy="7" r="1.5" fill="#FFF"/>'
        '<circle cx="11" cy="13" r="1.5" fill="#FFF"/><circle cx="7" cy="18" r="1.5" fill="#FFF"/><circle cx="15" cy="18" r="1.5" fill="#FFF"/>'
    ),
    "senegal": (
        '<rect width="16" height="48" fill="#00853F"/>'
        '<rect x="16" width="16" height="48" fill="#FDEF42"/>'
        '<rect x="32" width="16" height="48" fill="#E31B23"/>'
        '<polygon points="24,18 25.8,23.2 31,23.2 26.8,26.2 28.4,31 24,28 19.6,31 21.2,26.2 17,23.2 22.2,23.2" fill="#00853F"/>'
    ),
    "poland": '<rect width="48" height="24" fill="#FFFFFF"/><rect y="24" width="48" height="24" fill="#DC143C"/>',
    "switzerland": (
        '<rect width="48" height="48" fill="#D52B1E"/>'
        '<rect x="20" y="11" width="8" height="26" fill="#FFFFFF"/>'
        '<rect x="11" y="20" width="26" height="8" fill="#FFFFFF"/>'
    ),
    "south korea": (
        '<rect width="48" height="48" fill="#FFFFFF"/>'
        '<path d="M24 14A10 10 0 0 1 24 34A5 5 0 0 1 24 24A5 5 0 0 0 24 14Z" fill="#CD2E3A"/>'
        '<path d="M24 34A10 10 0 0 1 24 14A5 5 0 0 0 24 24A5 5 0 0 1 24 34Z" fill="#0047A0"/>'
    ),
    "uruguay": (
        '<rect width="48" height="48" fill="#FFFFFF"/>'
        '<rect y="8" width="48" height="6" fill="#0038A8"/><rect y="20" width="48" height="6" fill="#0038A8"/>'
        '<rect y="32" width="48" height="6" fill="#0038A8"/><rect width="20" height="20" fill="#FFFFFF"/>'
        '<circle cx="10" cy="10" r="5" fill="#FCD116"/>'
    ),
    "mexico": (
        '<rect width="16" height="48" fill="#006847"/>'
        '<rect x="16" width="16" height="48" fill="#FFFFFF"/>'
        '<rect x="32" width="16" height="48" fill="#CE1126"/>'
        '<circle cx="24" cy="24" r="4.5" fill="#78350F"/>'
    ),
    "denmark": (
        '<rect width="48" height="48" fill="#C60C30"/>'
        '<rect x="14" width="7" height="48" fill="#FFFFFF"/>'
        '<rect y="20.5" width="48" height="7" fill="#FFFFFF"/>'
    ),
    "tunisia": (
        '<rect width="48" height="48" fill="#E70013"/>'
        '<circle cx="24" cy="24" r="10.5" fill="#FFFFFF"/>'
        '<circle cx="25.5" cy="24" r="7" fill="#E70013"/><circle cx="27.8" cy="24" r="5.6" fill="#FFFFFF"/>'
        '<circle cx="27.5" cy="24" r="2.2" fill="#E70013"/>'
    ),
    "saudi arabia": (
        '<rect width="48" height="48" fill="#006C35"/>'
        '<rect x="11" y="18" width="26" height="4" rx="2" fill="#FFFFFF"/>'
        '<rect x="13" y="28" width="22" height="2.4" rx="1" fill="#FFFFFF"/>'
    ),
    "australia": (
        '<rect width="48" height="48" fill="#012169"/>'
        '<rect width="22" height="20" fill="#012169"/><rect x="9" width="4" height="20" fill="#FFF"/><rect y="8" width="22" height="4" fill="#FFF"/>'
        '<rect x="10" width="2" height="20" fill="#C8102E"/><rect y="9" width="22" height="2" fill="#C8102E"/>'
        '<circle cx="35" cy="18" r="2.5" fill="#FFF"/><circle cx="34" cy="34" r="3" fill="#FFF"/><circle cx="14" cy="34" r="3.2" fill="#FFF"/>'
    ),
    "cameroon": (
        '<rect width="16" height="48" fill="#007A5E"/>'
        '<rect x="16" width="16" height="48" fill="#CE1126"/>'
        '<rect x="32" width="16" height="48" fill="#FCD116"/>'
        '<polygon points="24,18 25.8,23.2 31,23.2 26.8,26.2 28.4,31 24,28 19.6,31 21.2,26.2 17,23.2 22.2,23.2" fill="#FCD116"/>'
    ),
    "ghana": (
        '<rect width="48" height="16" fill="#CF0921"/>'
        '<rect y="16" width="48" height="16" fill="#FCD20F"/>'
        '<rect y="32" width="48" height="16" fill="#006B3D"/>'
        '<polygon points="24,18 25.8,23.2 31,23.2 26.8,26.2 28.4,31 24,28 19.6,31 21.2,26.2 17,23.2 22.2,23.2" fill="#111111"/>'
    ),
    "serbia": '<rect width="48" height="16" fill="#C6363C"/><rect y="16" width="48" height="16" fill="#0C4076"/><rect y="32" width="48" height="16" fill="#FFFFFF"/>',
    "iran": '<rect width="48" height="16" fill="#239F40"/><rect y="16" width="48" height="16" fill="#FFFFFF"/><rect y="32" width="48" height="16" fill="#DA0000"/>',
    "wales": '<rect width="48" height="24" fill="#FFFFFF"/><rect y="24" width="48" height="24" fill="#00AB39"/><circle cx="24" cy="24" r="9" fill="#D30731"/>',
    "costa rica": '<rect width="48" height="8" fill="#002B7F"/><rect y="8" width="48" height="8" fill="#FFF"/><rect y="16" width="48" height="16" fill="#CE1126"/><rect y="32" width="48" height="8" fill="#FFF"/><rect y="40" width="48" height="8" fill="#002B7F"/>',
}

# Authentic club crest palette + monogram (Premier League 2015/16 + Botola Pro)
_CLUB_CRESTS: dict[str, tuple[str, str, str, str]] = {
    # key: (primary_bg, secondary_accent, text_color, monogram)
    "arsenal": ("#EF0107", "#063672", "#FFFFFF", "ARS"),
    "chelsea": ("#034694", "#DBA111", "#FFFFFF", "CHE"),
    "leicester city": ("#003090", "#FDBE11", "#FFFFFF", "LEI"),
    "liverpool": ("#C8102E", "#00B2A9", "#FFFFFF", "LIV"),
    "manchester city": ("#6CABDD", "#1C2C5B", "#0B1220", "MCI"),
    "manchester united": ("#DA291C", "#FBE122", "#FFFFFF", "MUN"),
    "tottenham hotspur": ("#132257", "#FFFFFF", "#FFFFFF", "TOT"),
    "west ham united": ("#7A263A", "#1BB1E7", "#FFFFFF", "WHU"),
    "everton": ("#003399", "#FFFFFF", "#FFFFFF", "EVE"),
    "southampton": ("#D71920", "#130C0E", "#FFFFFF", "SOU"),
    "stoke city": ("#E03A3E", "#FFFFFF", "#FFFFFF", "STK"),
    "swansea city": ("#121212", "#FFFFFF", "#FFFFFF", "SWA"),
    "watford": ("#FBEE23", "#ED2127", "#111111", "WAT"),
    "crystal palace": ("#1B458F", "#C4122E", "#FFFFFF", "CRY"),
    "west bromwich albion": ("#122F67", "#FFFFFF", "#FFFFFF", "WBA"),
    "afc bournemouth": ("#DA291C", "#000000", "#FFFFFF", "BOU"),
    "sunderland": ("#EB172B", "#FFFFFF", "#FFFFFF", "SUN"),
    "newcastle united": ("#18181B", "#FFFFFF", "#FFFFFF", "NEW"),
    "norwich city": ("#FFF200", "#00A650", "#006837", "NOR"),
    "aston villa": ("#670E36", "#95BFE5", "#FFFFFF", "AVL"),
    "wydad ac": ("#DC2626", "#FFFFFF", "#FFFFFF", "WAC"),
    "wydad": ("#DC2626", "#FFFFFF", "#FFFFFF", "WAC"),
    "wac": ("#DC2626", "#FFFFFF", "#FFFFFF", "WAC"),
    "as far": ("#111827", "#EF4444", "#22C55E", "FAR"),
    "far": ("#111827", "#EF4444", "#22C55E", "FAR"),
    "raja ca": ("#047857", "#FFFFFF", "#FFFFFF", "RCA"),
    "raja": ("#047857", "#FFFFFF", "#FFFFFF", "RCA"),
    "rca": ("#047857", "#FFFFFF", "#FFFFFF", "RCA"),
    "rs berkane": ("#EA580C", "#111827", "#FFFFFF", "RSB"),
    "rsb": ("#EA580C", "#111827", "#FFFFFF", "RSB"),
}


def get_team_badge_svg(team_name: str, size: int = 42) -> str:
    """Return an inline offline SVG flag (national team) or club crest shield."""
    raw = str(team_name or "Team").strip()
    key = raw.casefold()
    uid = hashlib.md5(key.encode("utf-8")).hexdigest()[:8]

    if key in _NATIONAL_FLAGS:
        flag_inner = _NATIONAL_FLAGS[key]
        return f"""<svg width="{size}" height="{size}" viewBox="0 0 48 48" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="{html.escape(raw)}">
  <defs><clipPath id="clip_{uid}"><circle cx="24" cy="24" r="21"/></clipPath></defs>
  <g clip-path="url(#clip_{uid})">{flag_inner}</g>
  <circle cx="24" cy="24" r="21" fill="none" stroke="rgba(255,255,255,0.28)" stroke-width="2"/>
</svg>"""

    if key in _CLUB_CRESTS:
        bg, accent, fg, mono = _CLUB_CRESTS[key]
    else:
        palette = [
            ("#0F766E", "#00E59B", "#FFFFFF"),
            ("#1D4ED8", "#38BDF8", "#FFFFFF"),
            ("#B91C1C", "#F59E0B", "#FFFFFF"),
            ("#6D28D9", "#C084FC", "#FFFFFF"),
            ("#B45309", "#FDE047", "#FFFFFF"),
        ]
        bg, accent, fg = palette[int(uid, 16) % len(palette)]
        words = [w for w in raw.replace("-", " ").split() if w]
        if len(words) >= 2:
            mono = "".join(w[0] for w in words[:3]).upper()
        else:
            mono = raw[:3].upper()

    return f"""<svg width="{size}" height="{size}" viewBox="0 0 48 48" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="{html.escape(raw)}">
  <path d="M24 3L42 9.5V23.5C42 34.4 34.4 42.1 24 45.5C13.6 42.1 6 34.4 6 23.5V9.5L24 3Z"
        fill="{bg}" stroke="{accent}" stroke-width="2.4"/>
  <path d="M10 13.5H38" stroke="{accent}" stroke-width="1.4" stroke-opacity="0.65"/>
  <text x="24" y="29" text-anchor="middle" fill="{fg}" font-family="'Space Grotesk','Segoe UI',sans-serif"
        font-weight="800" font-size="12.5" letter-spacing="0.5">{html.escape(mono)}</text>
</svg>"""


def inject_dark_stadium_css() -> None:
    """Inject the complete Dark Stadium Pro CSS, Google Fonts, and Streamlit chrome removal."""
    st.markdown(
        """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@500;700;800&family=Space+Grotesk:wght@600;700&display=swap');

/* 1. SUPPRESSION TOTALE DU CHROME STREAMLIT PAR DÉFAUT */
#MainMenu, footer, [data-testid="stDecoration"], [data-testid="stDeployButton"],
.stAppDeployButton, [data-testid="stToolbarActions"] {
    display: none !important;
    visibility: hidden !important;
}
header[data-testid="stHeader"] {
    background: transparent !important;
    height: 2.2rem !important;
}
.block-container {
    padding-top: 1.4rem !important;
    padding-bottom: 2.6rem !important;
    max-width: 1380px !important;
}

/* 2. FOND DARK STADIUM & TYPOGRAPHIE PRO */
.stApp {
    background:
        radial-gradient(circle at 12% 6%, rgba(0, 229, 155, 0.09) 0%, transparent 36%),
        radial-gradient(circle at 88% 10%, rgba(56, 189, 248, 0.08) 0%, transparent 38%),
        radial-gradient(circle at 50% 100%, rgba(0, 229, 155, 0.04) 0%, transparent 45%),
        #070B14 !important;
    color: #F1F5F9 !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
}

h1, h2, h3, h4, .stMarkdown h1, .stMarkdown h2, .stMarkdown h3, .stMarkdown h4 {
    font-family: 'Space Grotesk', 'Inter', sans-serif !important;
    color: #F8FAFC !important;
    letter-spacing: -0.02em;
}
p, li, span, label, .stCaption {
    color: #CBD5E1;
}
code {
    font-family: 'JetBrains Mono', monospace !important;
    background: rgba(56, 189, 248, 0.12) !important;
    color: #7DD3FC !important;
    border: 1px solid rgba(56, 189, 248, 0.22);
    border-radius: 6px;
    padding: 0.1rem 0.35rem;
}

/* 3. APP RAIL SIDEBAR MODERNE */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #080E1C 0%, #0A1324 55%, #071219 100%) !important;
    border-right: 1px solid rgba(255, 255, 255, 0.08) !important;
}
section[data-testid="stSidebar"] div[role="radiogroup"] {
    gap: 0.45rem !important;
}
section[data-testid="stSidebar"] div[role="radiogroup"] label {
    background: rgba(15, 23, 42, 0.78) !important;
    border: 1px solid rgba(255, 255, 255, 0.08) !important;
    border-radius: 12px !important;
    padding: 0.55rem 0.75rem !important;
    transition: all 0.18s ease !important;
}
section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
    border-color: rgba(0, 229, 155, 0.45) !important;
    background: rgba(15, 23, 42, 0.96) !important;
}
section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
    border-color: #00E59B !important;
    background: linear-gradient(135deg, rgba(0, 229, 155, 0.16), rgba(15, 23, 42, 0.94)) !important;
    box-shadow: 0 0 16px rgba(0, 229, 155, 0.14) !important;
}

/* 4. NAVIGATION SEGMENTED PILLS (ONGLETS PRINCIPAUX) */
[role="tablist"],
div[data-baseweb="tab-list"] {
    background: rgba(15, 23, 42, 0.90) !important;
    border: 1px solid rgba(255, 255, 255, 0.10) !important;
    border-radius: 16px !important;
    padding: 6px !important;
    gap: 8px !important;
    box-shadow: 0 10px 28px rgba(0, 0, 0, 0.35) !important;
}
[role="tablist"] [role="tab"],
[data-testid="stTab"],
button[data-baseweb="tab"] {
    background: transparent !important;
    border: 1px solid transparent !important;
    border-radius: 12px !important;
    padding: 0.52rem 1.15rem !important;
    color: #94A3B8 !important;
    font-family: 'Space Grotesk', 'Inter', sans-serif !important;
    font-weight: 600 !important;
    font-size: 0.92rem !important;
    transition: all 0.2s ease !important;
}
[role="tablist"] [role="tab"] *,
[data-testid="stTab"] *,
button[data-baseweb="tab"] * {
    color: inherit !important;
    font-weight: 600 !important;
}
[role="tablist"] [role="tab"]:hover,
[data-testid="stTab"]:hover,
button[data-baseweb="tab"]:hover {
    color: #F8FAFC !important;
    background: rgba(255, 255, 255, 0.06) !important;
}
[role="tablist"] [role="tab"][aria-selected="true"],
[data-testid="stTab"][aria-selected="true"],
button[data-baseweb="tab"][aria-selected="true"] {
    background: linear-gradient(135deg, rgba(0, 229, 155, 0.22), rgba(56, 189, 248, 0.14)) !important;
    border: 1px solid rgba(0, 229, 155, 0.70) !important;
    color: #00E59B !important;
    box-shadow: 0 0 18px rgba(0, 229, 155, 0.20) !important;
}
[data-baseweb="tab-highlight"],
[data-baseweb="tab-border"],
.react-aria-SelectionIndicator {
    display: none !important;
}

/* 5. CARTES KPI GLASSMORPHISM & JETBRAINS MONO (SANS TRONCATURE) */
[data-testid="stMetric"] {
    background: linear-gradient(145deg, rgba(15, 23, 42, 0.90), rgba(11, 18, 32, 0.92)) !important;
    border: 1px solid rgba(255, 255, 255, 0.08) !important;
    border-top: 2.5px solid #00E59B !important;
    border-radius: 16px !important;
    padding: 13px 15px !important;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.28) !important;
    min-height: 96px !important;
}
[data-testid="stMetricLabel"],
[data-testid="stMetricLabel"] > div,
[data-testid="stMetricLabel"] p {
    color: #94A3B8 !important;
    font-size: 0.74rem !important;
    font-weight: 600 !important;
    text-transform: uppercase;
    letter-spacing: 0.03em;
    white-space: normal !important;
    overflow: visible !important;
    text-overflow: clip !important;
    line-height: 1.28 !important;
    word-break: break-word !important;
}
[data-testid="stMetricValue"],
[data-testid="stMetricValue"] > div {
    font-family: 'JetBrains Mono', monospace !important;
    color: #F8FAFC !important;
    font-weight: 800 !important;
    font-size: clamp(0.98rem, 1.22vw, 1.32rem) !important;
    white-space: normal !important;
    overflow: visible !important;
    text-overflow: clip !important;
    line-height: 1.22 !important;
}
[data-testid="stMetricDelta"],
[data-testid="stMetricDelta"] > div {
    font-family: 'JetBrains Mono', monospace !important;
    font-weight: 600 !important;
    font-size: 0.76rem !important;
    white-space: normal !important;
    overflow: visible !important;
    text-overflow: clip !important;
}

/* 6. CONTENEURS GLASS, EXPANDERS, BOUTONS & CHAMPS */
[data-testid="stVerticalBlockBorderWrapper"] {
    background: rgba(15, 23, 42, 0.80) !important;
    border: 1px solid rgba(255, 255, 255, 0.08) !important;
    border-radius: 16px !important;
    box-shadow: 0 10px 28px rgba(0, 0, 0, 0.25) !important;
}
[data-testid="stExpander"] {
    background: rgba(15, 23, 42, 0.78) !important;
    border: 1px solid rgba(255, 255, 255, 0.09) !important;
    border-radius: 15px !important;
}
[data-testid="stExpander"] summary {
    color: #F8FAFC !important;
    font-family: 'Space Grotesk', sans-serif !important;
    font-weight: 600 !important;
}
.stButton > button, .stDownloadButton > button, [data-testid="stFormSubmitButton"] > button {
    background: linear-gradient(135deg, #00E59B 0%, #0EA5E9 100%) !important;
    color: #041218 !important;
    border: none !important;
    border-radius: 12px !important;
    font-family: 'Space Grotesk', 'Inter', sans-serif !important;
    font-weight: 700 !important;
    padding: 0.52rem 1.05rem !important;
    box-shadow: 0 6px 18px rgba(0, 229, 155, 0.22) !important;
    transition: transform 0.15s ease, box-shadow 0.15s ease !important;
}
.stButton > button p, .stDownloadButton > button p, [data-testid="stFormSubmitButton"] > button p {
    color: #041218 !important;
    font-weight: 700 !important;
}
.stButton > button:hover:not(:disabled), .stDownloadButton > button:hover:not(:disabled), [data-testid="stFormSubmitButton"] > button:hover:not(:disabled) {
    transform: translateY(-1px) !important;
    box-shadow: 0 8px 24px rgba(0, 229, 155, 0.34) !important;
}
.stButton > button:disabled, .stDownloadButton > button:disabled, [data-testid="stFormSubmitButton"] > button:disabled {
    opacity: 0.38 !important;
    filter: grayscale(0.65) !important;
    box-shadow: none !important;
    cursor: not-allowed !important;
}
[data-testid="stCheckbox"] label p, [data-testid="stToggle"] label p {
    color: #E2E8F0 !important;
}

/* Champs input / selectbox */
[data-baseweb="select"] > div, [data-baseweb="input"] > div, [data-baseweb="base-input"] {
    background-color: #0B1220 !important;
    border-color: rgba(255, 255, 255, 0.12) !important;
    border-radius: 12px !important;
    color: #F8FAFC !important;
}
[data-baseweb="select"] span, [data-baseweb="input"] input {
    color: #F8FAFC !important;
}

/* Alertes modernisées */
[data-testid="stAlert"] {
    border-radius: 14px !important;
    border: 1px solid rgba(255, 255, 255, 0.10) !important;
    background: rgba(15, 23, 42, 0.88) !important;
}

/* DataFrames & Tables harmonisées Dark Stadium */
[data-testid="stDataFrame"], [data-testid="stTable"] {
    border: 1px solid rgba(255, 255, 255, 0.08) !important;
    border-radius: 14px !important;
    overflow: hidden !important;
}

/* 7. HERO BANNER & MATCH CENTER SCOREBOARD */
.fta-hero {
    position: relative;
    overflow: hidden;
    background: linear-gradient(135deg, rgba(13, 24, 43, 0.94) 0%, rgba(10, 27, 36, 0.94) 52%, rgba(9, 34, 34, 0.94) 100%);
    border: 1px solid rgba(0, 229, 155, 0.24);
    border-radius: 18px;
    padding: 20px 24px;
    margin-bottom: 16px;
    box-shadow: 0 14px 36px rgba(0, 0, 0, 0.42);
}
.fta-hero-bg {
    position: absolute;
    inset: 0;
    opacity: 0.16;
    pointer-events: none;
}
.fta-hero-inner {
    position: relative;
    z-index: 2;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 14px;
}
.fta-hero-left {
    display: flex;
    align-items: center;
    gap: 16px;
}
.fta-hero-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.85rem;
    font-weight: 700;
    color: #F8FAFC;
    margin: 0;
    line-height: 1.1;
}
.fta-hero-sub {
    font-size: 0.94rem;
    color: #94A3B8;
    margin: 4px 0 0 0;
}
.fta-pill-row {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-top: 12px;
    align-items: center;
}
.fta-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.74rem;
    font-weight: 700;
    padding: 4px 10px;
    border-radius: 999px;
    background: rgba(15, 23, 42, 0.85);
    border: 1px solid rgba(255, 255, 255, 0.12);
    color: #E2E8F0;
}
.fta-pill.neon {
    background: rgba(0, 229, 155, 0.14);
    border-color: rgba(0, 229, 155, 0.55);
    color: #00E59B;
}
.fta-pill.blue {
    background: rgba(56, 189, 248, 0.14);
    border-color: rgba(56, 189, 248, 0.50);
    color: #38BDF8;
}
.fta-pill.gold {
    background: rgba(245, 158, 11, 0.14);
    border-color: rgba(245, 158, 11, 0.50);
    color: #FBBF24;
}
.fta-team-credit {
    font-size: 0.76rem;
    color: #94A3B8;
    background: rgba(7, 11, 20, 0.65);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 999px;
    padding: 5px 12px;
}

/* Match Center Broadcast Scoreboard */
.fta-scoreboard {
    background: linear-gradient(135deg, rgba(15, 23, 42, 0.95) 0%, rgba(11, 20, 38, 0.95) 50%, rgba(12, 28, 36, 0.95) 100%);
    border: 1px solid rgba(56, 189, 248, 0.25);
    border-radius: 18px;
    padding: 16px 22px;
    margin: 10px 0 16px 0;
    box-shadow: 0 12px 30px rgba(0, 0, 0, 0.36);
}
.fta-sb-meta {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 8px;
    padding-bottom: 10px;
    margin-bottom: 12px;
    border-bottom: 1px solid rgba(255, 255, 255, 0.07);
    font-size: 0.78rem;
    color: #94A3B8;
}
.fta-sb-main {
    display: grid;
    grid-template-columns: 1fr auto 1fr;
    align-items: center;
    gap: 16px;
}
.fta-sb-team {
    display: flex;
    align-items: center;
    gap: 12px;
}
.fta-sb-team.home { justify-content: flex-end; text-align: right; }
.fta-sb-team.away { justify-content: flex-start; text-align: left; }
.fta-sb-name {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.25rem;
    font-weight: 700;
    color: #F8FAFC;
}
.fta-sb-score {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.95rem;
    font-weight: 800;
    color: #00E59B;
    background: rgba(7, 11, 20, 0.85);
    border: 1px solid rgba(0, 229, 155, 0.38);
    border-radius: 14px;
    padding: 6px 18px;
    letter-spacing: 2px;
    box-shadow: 0 0 20px rgba(0, 229, 155, 0.14);
}
.fta-sidebar-brand {
    display: flex;
    align-items: center;
    gap: 11px;
    padding: 8px 10px 14px 6px;
    margin-bottom: 8px;
    border-bottom: 1px solid rgba(255, 255, 255, 0.08);
}
.fta-sidebar-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.05rem;
    font-weight: 700;
    color: #F8FAFC;
    line-height: 1.1;
}
.fta-sidebar-sub {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    color: #00E59B;
    letter-spacing: 0.08em;
    text-transform: uppercase;
}
</style>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar_brand() -> None:
    """Render the custom SVG brand crest at the top of the dark App Rail sidebar."""
    logo = get_brand_logo_svg(size=38)
    st.sidebar.markdown(
        f"""
<div class="fta-sidebar-brand">
  {logo}
  <div>
    <div class="fta-sidebar-title">Football Tactical AI</div>
    <div class="fta-sidebar-sub">Tactical Hub · v2.6</div>
  </div>
</div>
        """,
        unsafe_allow_html=True,
    )


def render_hero_banner(
    active_corpus_label: str,
    match_count: int,
    is_wc360: bool = False,
    video_studio_open: bool = False,
) -> None:
    """Render the Dark Stadium Hero banner with subtle SVG tactical pitch backdrop & custom crest."""
    logo = get_brand_logo_svg(size=54)
    mode_pill = (
        '<span class="fta-pill gold">STUDIO VIDÉO BROADCAST</span>'
        if video_studio_open
        else (
            '<span class="fta-pill neon">STATSBOMB 360 ACTIF</span>'
            if is_wc360
            else '<span class="fta-pill blue">ANALYSE MULTI-CORPUS</span>'
        )
    )
    corpus_pill = (
        '<span class="fta-pill blue">CLIP PERSO · YOLO → 120×80</span>'
        if video_studio_open
        else f'<span class="fta-pill">{html.escape(active_corpus_label)} · {match_count} MATCHS</span>'
    )

    st.markdown(
        f"""
<div class="fta-hero">
  <svg class="fta-hero-bg" viewBox="0 0 1200 220" preserveAspectRatio="none" xmlns="http://www.w3.org/2000/svg">
    <rect x="20" y="14" width="1160" height="192" rx="12" fill="none" stroke="#00E59B" stroke-width="1.2"/>
    <line x1="600" y1="14" x2="600" y2="206" stroke="#38BDF8" stroke-width="1"/>
    <circle cx="600" cy="110" r="54" fill="none" stroke="#38BDF8" stroke-width="1"/>
    <circle cx="600" cy="110" r="24" fill="none" stroke="#00E59B" stroke-width="1" stroke-dasharray="4 4"/>
    <rect x="20" y="54" width="130" height="112" fill="none" stroke="#00E59B" stroke-width="1"/>
    <rect x="1050" y="54" width="130" height="112" fill="none" stroke="#00E59B" stroke-width="1"/>
  </svg>
  <div class="fta-hero-inner">
    <div class="fta-hero-left">
      {logo}
      <div>
        <div class="fta-hero-title">Football Tactical AI</div>
        <div class="fta-hero-sub">Du match aux indicateurs tactiques — xG, StatsBomb 360, SHAP, xT, Scouting &amp; Tracking Vidéo.</div>
      </div>
    </div>
    <div class="fta-team-credit">IADATA · Saad-Eddine ID HAISSOUN · Mahdi ELMESKINI</div>
  </div>
  <div class="fta-pill-row">
    <span class="fta-pill neon">IADATA · 5ÈME ANNÉE</span>
    {mode_pill}
    {corpus_pill}
  </div>
</div>
        """,
        unsafe_allow_html=True,
    )


def render_match_center_scoreboard(
    fixture: Any,
    extra_pills: list[tuple[str, str]] | None = None,
) -> None:
    """Render a broadcast-style Match Center scoreboard with offline SVG flags/crests."""
    home = str(fixture["home_team"])
    away = str(fixture["away_team"])
    h_score = int(fixture["home_score"])
    a_score = int(fixture["away_score"])
    comp = str(fixture.get("competition", ""))
    season = str(fixture.get("season", ""))
    m_date = str(fixture.get("match_date", ""))

    home_badge = get_team_badge_svg(home, size=44)
    away_badge = get_team_badge_svg(away, size=44)

    pills_html = "".join(
        f'<span class="fta-pill {html.escape(style)}">{html.escape(text)}</span>'
        for text, style in (extra_pills or [])
    )

    st.markdown(
        f"""
<div class="fta-scoreboard">
  <div class="fta-sb-meta">
    <div><strong>MATCH CENTER</strong> · {html.escape(comp)} {html.escape(season)} · {html.escape(m_date)}</div>
    <div style="display:flex; gap:6px; flex-wrap:wrap;">{pills_html}</div>
  </div>
  <div class="fta-sb-main">
    <div class="fta-sb-team home">
      <div class="fta-sb-name">{html.escape(home)}</div>
      {home_badge}
    </div>
    <div class="fta-sb-score">{h_score} - {a_score}</div>
    <div class="fta-sb-team away">
      {away_badge}
      <div class="fta-sb-name">{html.escape(away)}</div>
    </div>
  </div>
</div>
        """,
        unsafe_allow_html=True,
    )


def render_video_studio_header(
    clip_title: str,
    att_team: str,
    def_team: str,
    shooter_name: str = "",
    fps: float = 30.0,
    frame_count: int = 0,
) -> None:
    """Render a broadcast Match Center header for any custom uploaded video clip."""
    att_badge = get_team_badge_svg(att_team, size=44)
    def_badge = get_team_badge_svg(def_team, size=44)
    shooter_pill = (
        f'<span class="fta-pill gold">★ {html.escape(shooter_name.strip())}</span>'
        if shooter_name and shooter_name.strip()
        else '<span class="fta-pill gold">★ TIREUR SÉLECTIONNÉ</span>'
    )
    st.markdown(
        f"""
<div class="fta-scoreboard">
  <div class="fta-sb-meta">
    <div><strong>STUDIO VIDÉO BROADCAST</strong> · {html.escape(clip_title)}</div>
    <div style="display:flex; gap:6px; flex-wrap:wrap;">
      {shooter_pill}
      <span class="fta-pill neon">{frame_count} FRAMES · {fps:.0f} FPS</span>
    </div>
  </div>
  <div class="fta-sb-main">
    <div class="fta-sb-team home">
      <div class="fta-sb-name">{html.escape(att_team)}</div>
      {att_badge}
    </div>
    <div class="fta-sb-score">VS</div>
    <div class="fta-sb-team away">
      {def_badge}
      <div class="fta-sb-name">{html.escape(def_team)}</div>
    </div>
  </div>
</div>
        """,
        unsafe_allow_html=True,
    )
