import urllib.request
import json
import ssl

ctx = ssl.create_default_context()
# TLS certificate verification and hostname checking strictly enforced (default secure context).

# Mendeley Data API endpoints
endpoints = [
    "https://data.mendeley.com/api/datasets/rh3fy75zdv/2",
    "https://data.mendeley.com/public-api/datasets/rh3fy75zdv/2",
    "https://data.mendeley.com/public-api/datasets/rh3fy75zdv/files",
    "https://api.mendeley.com/datasets/rh3fy75zdv/2",
    "https://data.mendeley.com/datasets/rh3fy75zdv/2/files"
]

headers = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*"
}

for ep in endpoints:
    print("Testing endpoint:", ep)
    req = urllib.request.Request(ep, headers=headers)
    try:
        with urllib.request.urlopen(req, context=ctx, timeout=10) as resp:
            data = resp.read()
            print("Status:", resp.status, "Length:", len(data))
            try:
                js = json.loads(data.decode("utf-8"))
                if isinstance(js, dict):
                    print("Keys:", list(js.keys())[:10])
                    if "files" in js:
                        print("Files count:", len(js["files"]))
                        for f in js["files"][:5]:
                            print("  File:", f.get("name") or f.get("filename"), f.get("size"), f.get("content_type"))
                    if "download_url" in js:
                        print("Download URL:", js["download_url"])
                elif isinstance(js, list):
                    print("List items:", len(js))
                    if js and isinstance(js[0], dict):
                        print("Item keys:", list(js[0].keys()))
            except Exception as e:
                print("JSON decode error:", e)
    except Exception as e:
        print("Failed:", e)
