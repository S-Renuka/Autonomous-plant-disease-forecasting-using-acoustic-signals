"""Fix dashboard.py icon encoding corruption caused by PowerShell Set-Content."""
import re

path = r'c:\Users\MAHIL RAM\OneDrive\Desktop\FloraSense\dashboard.py'

with open(path, 'r', encoding='utf-8-sig') as f:
    content = f.read()

lines = content.splitlines(keepends=True)

def line(n):          # 1-based helper
    return repr(lines[n - 1][:80])

def fix_line(n, old, new):
    idx = n - 1
    if old in lines[idx]:
        lines[idx] = lines[idx].replace(old, new)
        print(f'  Fixed L{n}')
        return True
    print(f'  NOMATCH L{n}: {line(n)}')
    return False

# ── page_icon ─────────────────────────────────────────────────────────────
# Corrupted: ðŸŒ¿  (U+00F0 U+0178 U+0152 U+00BF)
fix_line(70, 'page_icon="\u00f0\u0178\u0152\u00bf"', 'page_icon="\U0001f33f"')

# ── st.error / st.warning / st.info icon= lines ───────────────────────────
# We just remove the icon= kwarg entirely (optional param, avoiding emoji issues)
def remove_standalone_icon_lines(n_list):
    """Remove lines that are ONLY an icon= kwarg (e.g.  '        icon="…",\n')"""
    for n in n_list:
        idx = n - 1
        stripped = lines[idx].strip()
        if stripped.startswith('icon=') and stripped.endswith(','):
            lines[idx] = ''
            print(f'  Removed standalone icon line L{n}')
        else:
            print(f'  (not standalone icon) L{n}: {repr(lines[idx][:60])}')

def remove_inline_icon(n_list):
    """Remove ', icon="..."' inline in lines like  st.warning("…", icon="…")"""
    for n in n_list:
        idx = n - 1
        new = re.sub(r',\s*icon\s*=\s*"[^"]+"', '', lines[idx])
        if new != lines[idx]:
            lines[idx] = new
            print(f'  Removed inline icon L{n}')
        else:
            print(f'  (no inline icon) L{n}: {repr(lines[idx][:80])}')

# Lines with standalone icon= kwarg
remove_standalone_icon_lines([666, 695, 711, 904])

# Lines with inline icon= kwarg
remove_inline_icon([891])

# Also do a general sweep for any remaining icon= with corrupted emoji
count_before = len(re.findall(r'icon\s*=\s*"', ''.join(lines)))
print(f'\nRemaining icon= after targeted fixes: {count_before}')
if count_before > 0:
    # page_icon is fine now; only alert-style icons remain → remove all
    result = re.sub(r',\s*icon\s*=\s*"[^"]+"', '', ''.join(lines))
    lines = result.splitlines(keepends=True)
    print(f'  Swept remaining icon= args')

final = ''.join(lines)

with open(path, 'w', encoding='utf-8') as f:
    f.write(final)

print('\ndashboard.py saved OK, length:', len(final))
