import urllib.request
import re
import json

url = "https://data.mendeley.com/datasets/rh3fy75zdv/2"
headers = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
}
req = urllib.request.Request(url, headers=headers)
try:
    with urllib.request.urlopen(req) as resp:
        html = resp.read().decode("utf-8")
        print("Page fetched! Length:", len(html))
        
        # Look for script tags containing JSON data (like __NEXT_DATA__ or state)
        scripts = re.findall(r'<script[^>]*>(.*?)</script>', html, re.DOTALL)
        print("Script tags count:", len(scripts))
        for i, s in enumerate(scripts):
            if "rh3fy75zdv" in s or "files" in s or "download" in s.lower():
                print(f"Script {i} matches keyword. Length: {len(s)}")
                if "{" in s and "}" in s:
                    # Look for direct file URLs
                    urls = re.findall(r'https?://[^\s"\'<>]+', s)
                    for u in urls:
                        if any(ext in u.lower() for ext in ['.zip', '.mat', '.rar', 'download', 'file']):
                            print("  Found file/download URL:", u)
        
        # Look for direct links in HTML
        all_links = re.findall(r'href=[\'"]([^\'"]+)[\'"]', html)
        for link in all_links:
            if any(k in link.lower() for k in ['download', 'zip', 'files', 'rh3fy75zdv']):
                print("HTML Link:", link)
except Exception as e:
    print("Error:", e)
