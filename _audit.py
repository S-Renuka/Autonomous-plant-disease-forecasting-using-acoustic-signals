import re, shutil, os

BASE = r"c:\Users\MAHIL RAM\OneDrive\Desktop\FloraSense"

# 1. Clear __pycache__
cache = os.path.join(BASE, "__pycache__")
if os.path.isdir(cache):
    shutil.rmtree(cache)
    print("Cleared __pycache__")

# 2. Audit all icon= usages
with open(os.path.join(BASE, "dashboard.py"), encoding="utf-8") as f:
    content = f.read()

matches = list(re.finditer(r'icon\s*=\s*["\'][^"\']+["\']', content))
print(f"\nicon= occurrences ({len(matches)} total):")
for m in matches:
    ln = content[: m.start()].count("\n") + 1
    print(f"  L{ln}: {repr(m.group())}")

# 3. Check for any remaining corrupted multi-byte sequences in icon values
bad = re.findall(r'icon\s*=\s*"[^"]*[\x80-\xff][^"]*"', content)
print(f"\nCorrupted icon= values: {len(bad)}")
for b in bad:
    print(" ", repr(b))
