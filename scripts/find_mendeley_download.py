import urllib.request
import re

url = "https://data.mendeley.com/datasets/rh3fy75zdv/2"
req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
with urllib.request.urlopen(req) as resp:
    html = resp.read().decode("utf-8")

# Find all script src
scripts = re.findall(r'<script[^>]*src=[\'"]([^\'"]+)[\'"]', html)
for s in scripts:
    print("Script src:", s)

# Search for any string with 'rh3fy75zdv' or download URL
for line in html.splitlines():
    if "rh3fy75zdv" in line:
        print("Line with ID:", line[:200])
