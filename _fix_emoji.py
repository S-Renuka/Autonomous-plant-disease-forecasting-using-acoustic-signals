"""
Fix all emoji mojibake in dashboard.py.
Corruption pattern: UTF-8 bytes were read as cp1252, stored back as UTF-8.
Fix: find corrupted sequences, encode as cp1252, decode as UTF-8.
"""
import re

PATH = r"c:\Users\MAHIL RAM\OneDrive\Desktop\FloraSense\dashboard.py"

# All emojis used in the dashboard, mapped to their cp1252-corrupted form.
# Corrupted form = ''.join(chr(b) for b in emoji.encode('utf-8')) via cp1252 table.
def corrupted(emoji: str) -> str:
    """Produce the mojibake string by encoding utf-8 bytes as cp1252 codepoints."""
    raw = emoji.encode("utf-8")
    # cp1252 byte→char mapping for 0x80-0x9F (the special Windows block)
    cp1252_extra = {
        0x80: "\u20ac", 0x82: "\u201a", 0x83: "\u0192", 0x84: "\u201e",
        0x85: "\u2026", 0x86: "\u2020", 0x87: "\u2021", 0x88: "\u02c6",
        0x89: "\u2030", 0x8a: "\u0160", 0x8b: "\u2039", 0x8c: "\u0152",
        0x8e: "\u017d", 0x91: "\u2018", 0x92: "\u2019", 0x93: "\u201c",
        0x94: "\u201d", 0x95: "\u2022", 0x96: "\u2013", 0x97: "\u2014",
        0x98: "\u02dc", 0x99: "\u2122", 0x9a: "\u0161", 0x9b: "\u203a",
        0x9c: "\u0153", 0x9e: "\u017e", 0x9f: "\u0178",
    }
    result = []
    for b in raw:
        if b in cp1252_extra:
            result.append(cp1252_extra[b])
        else:
            result.append(chr(b))
    return "".join(result)


# Build replacement table: corrupted → real emoji
# Cover every emoji that appears in dashboard.py
EMOJIS = [
    "🌿", "🌤️", "🔥", "💧", "☠️",
    "📡", "🔌", "⛔", "🎵", "🔄",
    "📊", "🧠", "💡", "🕸️", "🎯",
    "📈", "📜", "🕓", "🔵", "❤️",
    "🌡️", "🌫️", "📳", "⚙️", "🗑️",
    "🔬", "🚨", "🤖", "✓", "●",
    "✕", "📖", "💬", "🌱", "⚡",
    "🎚️", "📉", "🏥", "🌈", "🔆",
    "⚠️", "ℹ️", "✅", "❌", "🔗",
    "🏷️", "📋", "🔍", "💻", "🖥️",
    "🛜", "📶", "🔋", "🌐", "🧪",
    "📌", "🎶", "🎸", "🎼", "🎹",
    "🌞", "🌙", "⭐", "🌺", "🌸",
    "🍃", "🌲", "🌴", "🌵", "🍀",
]

# Also handle combining characters (️ is U+FE0F variation selector)
# and zwj sequences

replacements = {}
for e in EMOJIS:
    c = corrupted(e)
    if c != e:
        replacements[c] = e

# Sort by length descending so longer sequences match first
sorted_pairs = sorted(replacements.items(), key=lambda x: -len(x[0]))

print(f"Built {len(sorted_pairs)} replacement pairs")
# Show a sample
for old, new in sorted_pairs[:8]:
    print(f"  {repr(old[:12])} → {new}")

# Read file
with open(PATH, "r", encoding="utf-8") as f:
    content = f.read()

original_len = len(content)

# Apply replacements
for old, new in sorted_pairs:
    content = content.replace(old, new)

# Also run a general mojibake-fixer for any we missed:
# Match 2-4 consecutive chars that look like misread UTF-8 (cp1252 high range)
CP1252_HIGH = (
    r"[\u00c0-\u00ff"          # Latin-1 supplement (covers 0xC0-0xFF bytes as-is)
    r"\u0152\u0153"            # Œ oe  (0x8C 0x9C)
    r"\u0160\u0161"            # Š š  (0x8A 0x9A)
    r"\u017d\u017e"            # Ž ž  (0x8E 0x9E)
    r"\u0178"                  # Ÿ    (0x9F)
    r"\u0192"                  # ƒ    (0x83)
    r"\u02c6\u02dc"            # ˆ ˜  (0x88 0x98)
    r"\u2013\u2014"            # – —  (0x96 0x97)
    r"\u2018-\u201e"           # ' ' " „  (0x91-0x94)
    r"\u2020-\u2022"           # † ‡ •  (0x86 0x87 0x95)
    r"\u2026\u2030"            # … ‰  (0x85 0x89)
    r"\u2039\u203a"            # ‹ ›  (0x8B 0x9B)
    r"\u20ac"                  # €    (0x80)
    r"\u2122"                  # ™    (0x99)
    r"]"
)

cp1252_back = {
    "\u20ac": 0x80, "\u201a": 0x82, "\u0192": 0x83, "\u201e": 0x84,
    "\u2026": 0x85, "\u2020": 0x86, "\u2021": 0x87, "\u02c6": 0x88,
    "\u2030": 0x89, "\u0160": 0x8a, "\u2039": 0x8b, "\u0152": 0x8c,
    "\u017d": 0x8e, "\u2018": 0x91, "\u2019": 0x92, "\u201c": 0x93,
    "\u201d": 0x94, "\u2022": 0x95, "\u2013": 0x96, "\u2014": 0x97,
    "\u02dc": 0x98, "\u2122": 0x99, "\u0161": 0x9a, "\u203a": 0x9b,
    "\u0153": 0x9c, "\u017e": 0x9e, "\u0178": 0x9f,
}

def reverse_mojibake(m):
    chunk = m.group(0)
    try:
        raw = bytes(
            cp1252_back.get(ch, ord(ch)) for ch in chunk
        )
        decoded = raw.decode("utf-8")
        return decoded
    except Exception:
        return chunk

content = re.sub(CP1252_HIGH + r"{2,6}", reverse_mojibake, content)

with open(PATH, "w", encoding="utf-8") as f:
    f.write(content)

print(f"\nSaved. Len {original_len} → {len(content)}")

# Verify key emojis are present
for e in ["🌿", "📡", "🔌", "⛔", "🎵", "🧠", "⚙️", "☠️"]:
    print(f"  {e}: {'✓' if e in content else '✗ MISSING'}")
