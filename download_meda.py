"""
Download MEDA files from a PDS web folder (and its subfolders).
Uses only the Python standard library - nothing to install.

Usage (in Command Prompt or PowerShell):
    python download_meda.py "PASTE_FOLDER_URL_HERE"
    python download_meda.py "PASTE_FOLDER_URL_HERE" rhs      <- only files with 'rhs' in the name (default)
    python download_meda.py "PASTE_FOLDER_URL_HERE" all      <- everything
    python download_meda.py "PASTE_FOLDER_URL_HERE" _rhs_,_ps_,_tirs_   <- several sensors
"""
import os
import sys
import time
import urllib.request
from urllib.parse import urljoin, urlparse, unquote
from html.parser import HTMLParser

# Use Windows' own certificate store (same trust as your browser).
# Fixes "self-signed certificate in certificate chain" on networks/antivirus
# that inspect HTTPS. Install once with:  py -m pip install truststore
try:
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    print("Tip: if you get SSL certificate errors, run:  py -m pip install truststore")


class LinkParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            for name, value in attrs:
                if name == "href" and value:
                    self.links.append(value)


def get_links(url):
    with urllib.request.urlopen(url, timeout=60) as r:
        html = r.read().decode("utf-8", errors="ignore")
    p = LinkParser()
    p.feed(html)
    return p.links


visited = set()


def crawl(url, root_url, pattern, out_dir):
    if url in visited:
        return
    visited.add(url)
    print(f"Scanning {url}")
    for href in get_links(url):
        full = urljoin(url, href).split("#")[0]
        # skip sorting links (?C=N...) and anything outside the starting folder
        if "?" in href or not full.startswith(root_url):
            continue
        rel = unquote(full[len(root_url):])
        if full.endswith("/"):
            # only go DOWN into subfolders, never back up to a parent
            if full.startswith(url) and full != url:
                crawl(full, root_url, pattern, out_dir)
        elif pattern == "all" or any(k in os.path.basename(rel).lower() for k in pattern.split(",")):
            dest = os.path.join(out_dir, *rel.split("/"))
            if os.path.exists(dest):
                print(f"  skip (already have) {rel}")
                continue
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            for attempt in range(3):
                try:
                    urllib.request.urlretrieve(full, dest)
                    print(f"  got {rel}")
                    break
                except Exception as e:
                    print(f"  retry {attempt + 1} for {rel}: {e}")
                    time.sleep(2)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    root = sys.argv[1]
    if not root.endswith("/"):
        root += "/"
    pattern = sys.argv[2].lower() if len(sys.argv) > 2 else "rhs"
    folder_name = os.path.basename(urlparse(root).path.rstrip("/")) or "meda_data"
    out = os.path.join(os.getcwd(), folder_name)
    crawl(root, root, pattern, out)
    print(f"\nDone. Files saved in: {out}")