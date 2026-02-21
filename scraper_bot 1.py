"""
SAP Web Scraper Bot (Manual URL + Folder Mode)

- Asks user for URL
- Asks user for folder/component name (SD, MRS, etc.)
- If folder exists -> store data there
- If folder does not exist -> create and store
"""

import os
import json
import time
from datetime import datetime
from urllib.parse import urljoin, urlparse
from typing import Set, List, Optional
from bs4 import BeautifulSoup
import requests

# Optional Selenium
try:
    from selenium import webdriver
    from selenium.webdriver.chrome.service import Service
    from selenium.webdriver.chrome.options import Options
    from selenium.webdriver.common.by import By
    SELENIUM_AVAILABLE = True
except ImportError:
    SELENIUM_AVAILABLE = False


class WebScraperBot:

    def __init__(self, module_name: str, base_dir: str = "scraped_data",
                 delay: int = 5, use_selenium: bool = True):

        self.module_name = module_name
        self.data_dir = os.path.join(base_dir, module_name)

        self.visited_file = os.path.join(self.data_dir, "visited_links.json")
        self.queue_file = os.path.join(self.data_dir, "to_visit_queue.json")
        self.consolidated_output = os.path.join(self.data_dir, "all_scraped_data.txt")

        self.delay = delay
        self.visited: Set[str] = set()
        self.to_visit: List[str] = []
        self.driver = None
        self.use_selenium = use_selenium and SELENIUM_AVAILABLE
        self.session = None

        # Create folder if not exists
        os.makedirs(self.data_dir, exist_ok=True)

        self._load_visited_links()
        self._load_to_visit_queue()

        if self.use_selenium:
            try:
                self._initialize_driver()
            except Exception:
                self.use_selenium = False
                self._initialize_requests()
        else:
            self._initialize_requests()

    # ---------------- INIT ---------------- #

    def _initialize_requests(self):
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": "Mozilla/5.0"
        })

    def _initialize_driver(self):
        options = Options()
        options.add_argument("--disable-gpu")
        options.add_argument("--no-sandbox")
        options.add_argument("--window-size=1920,1080")
        options.add_argument("--headless")

        chromepath = r"C:\Users\I570796\.wdm\drivers\chromedriver\win64\143.0.7499.192\chromedriver-win32\chromedriver.exe"
        service = Service(chromepath)
        self.driver = webdriver.Chrome(service=service, options=options)

    # ---------------- STATE ---------------- #

    def _load_visited_links(self):
        if os.path.exists(self.visited_file):
            with open(self.visited_file, "r", encoding="utf-8") as f:
                self.visited = set(json.load(f))

    def _save_visited_links(self):
        with open(self.visited_file, "w", encoding="utf-8") as f:
            json.dump(list(self.visited), f, indent=2)

    def _load_to_visit_queue(self):
        if os.path.exists(self.queue_file):
            with open(self.queue_file, "r", encoding="utf-8") as f:
                self.to_visit = json.load(f)

    def _save_to_visit_queue(self):
        with open(self.queue_file, "w", encoding="utf-8") as f:
            json.dump(self.to_visit, f, indent=2)

    # ---------------- SCRAPING ---------------- #

    def _fetch_page(self, url: str) -> Optional[str]:
        try:
            if self.use_selenium and self.driver:
                self.driver.get(url)
                time.sleep(self.delay)
                return self.driver.page_source
            else:
                r = self.session.get(url, timeout=20)
                r.raise_for_status()
                time.sleep(self.delay)
                return r.text
        except Exception:
            return None

    def _extract_visible_text(self, html: str) -> str:
        soup = BeautifulSoup(html, "html.parser")
        for tag in soup(["script", "style", "noscript", "header", "footer", "nav"]):
            tag.decompose()
        return " ".join(soup.get_text(separator=" ").split())

    def _discover_links(self, base_url: str, domain: str) -> List[str]:
        soup = BeautifulSoup(self._last_html, "html.parser")
        links = []

        for a in soup.find_all("a", href=True):
            href = a["href"].strip()
            if href.startswith("#") or href.startswith("javascript"):
                continue

            abs_url = urljoin(base_url, href)
            parsed = urlparse(abs_url)

            if parsed.netloc == domain:
                clean = parsed.scheme + "://" + parsed.netloc + parsed.path
                if clean not in self.visited:
                    links.append(clean)

        return links

    # ---------------- SAVE ---------------- #

    def _save_individual_page(self, url: str, text: str):
        parsed = urlparse(url)
        fname = (parsed.netloc + parsed.path).replace("/", "_").strip("_") + ".json"
        path = os.path.join(self.data_dir, fname)

        data = {
            "url": url,
            "scraped_at": datetime.now().isoformat(),
            "text_length": len(text),
            "visible_text": text
        }

        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    # ---------------- MAIN LOGIC ---------------- #

    def scrape_website(self, start_url: str, max_pages: int = 200):
        domain = urlparse(start_url).netloc
        self.to_visit = [start_url]

        with open(self.consolidated_output, "a", encoding="utf-8") as f_all:
            while self.to_visit and len(self.visited) < max_pages:
                url = self.to_visit.pop(0)
                if url in self.visited:
                    continue

                print(f"[{self.module_name}] Reading: {url}")
                html = self._fetch_page(url)
                if not html:
                    continue

                self._last_html = html
                self.visited.add(url)

                text = self._extract_visible_text(html)
                f_all.write("\n\n" + text)

                self._save_individual_page(url, text)

                new_links = self._discover_links(url, domain)
                self.to_visit.extend(new_links)

        self._save_visited_links()
        self._save_to_visit_queue()

    def shutdown(self):
        if self.driver:
            self.driver.quit()
        if self.session:
            self.session.close()


# ================= MAIN ================= #

def main():
    print("\n" + "=" * 70)
    print("        SAP WEB SCRAPER (MANUAL URL MODE)")
    print("=" * 70)

    start_url = input("\nEnter URL to scrape: ").strip()
    if not start_url:
        print("❌ URL is required")
        return

    module = input("Enter folder / component name (SD, MRS, etc.): ").strip()
    if not module:
        print("❌ Folder name is required")
        return

    try:
        max_pages = input("Enter max pages to scrape (default 200): ").strip()
        max_pages = int(max_pages) if max_pages else 200
    except ValueError:
        max_pages = 200

    print(f"\n📂 Data will be stored in: scraped_data/{module}")

    bot = WebScraperBot(module_name=module)

    try:
        bot.scrape_website(start_url=start_url, max_pages=max_pages)
    except KeyboardInterrupt:
        print("\n⚠ Interrupted by user")
    except Exception as e:
        print(f"\n❌ Error: {e}")
    finally:
        bot.shutdown()

    print("\n✅ Scraping completed successfully")


if __name__ == "__main__":
    main()
