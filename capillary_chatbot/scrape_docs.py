import requests
from bs4 import BeautifulSoup
import os

def scrape_capillary_docs():
    os.makedirs("data", exist_ok=True)
    urls = [
        "https://docs.capillarytech.com/",
        "https://docs.capillarytech.com/docs/api-reference/",
    ]
    all_text = ""

    for url in urls:
        print(f"Scraping: {url}")
        try:
            res = requests.get(url, timeout=10)
            soup = BeautifulSoup(res.text, "html.parser")
            text = soup.get_text(separator="\n", strip=True)
            all_text += f"\n--- CONTENT FROM: {url} ---\n{text}\n"
        except Exception as e:
            print(f"Error scraping {url}: {e}")

    with open("data/capillary_docs.txt", "w", encoding="utf-8") as f:
        f.write(all_text)

    print("✅ Scraping completed! Data saved to data/capillary_docs.txt")

if __name__ == "__main__":
    scrape_capillary_docs()