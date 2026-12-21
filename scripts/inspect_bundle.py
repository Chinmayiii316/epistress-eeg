import urllib.request
import re

url = "https://data.mendeley.com/datasets/bundle.js?8533f74fd5ffa7f3d44f"
req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
with urllib.request.urlopen(req) as resp:
    js_text = resp.read().decode("utf-8")
print("Bundle length:", len(js_text))

# Search for api paths
api_matches = set(re.findall(r'[\'"`](/api/[^\'"`]+)[\'"`]', js_text))
for m in sorted(api_matches):
    print("API route:", m)

# Search for public-api paths
pub_matches = set(re.findall(r'[\'"`](/public-api/[^\'"`]+)[\'"`]', js_text))
for m in sorted(pub_matches):
    print("Public API route:", m)

# Search for download paths or zip
dl_matches = set(re.findall(r'[\'"`]([^\'"`]*(?:download|archive|zip)[^\'"`]*)[\'"`]', js_text))
for m in sorted(dl_matches)[:20]:
    if "/" in m and len(m) < 80:
        print("DL route:", m)
