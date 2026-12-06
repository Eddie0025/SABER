"""
SABER Network Utilities — Online detection and web search for Sentinel fallback.
"""

import logging
import re

logger = logging.getLogger("SABER_Net")


def is_online(timeout: float = 2.0) -> bool:
    """Check if we have internet connectivity."""
    try:
        import requests
        resp = requests.head("https://duckduckgo.com", timeout=timeout)
        return resp.status_code < 500
    except Exception:
        return False

from typing import Optional

def web_search_fact(claim: str, max_chars: int = 1500) -> Optional[str]:
    """
    Search the web for a factual claim or formula using the Wikipedia Action API.
    This fetches the wikitext of the most relevant section (Physics, Formula, Equation)
    so the model receives untruncated LaTeX equations without downloading the whole page.
    """
    try:
        import requests
        headers = {'User-Agent': 'SABER-Sentinel/1.0 (saber.ai@example.com)'}
        
        # 1. Search for the best Wikipedia page
        res = requests.get('https://en.wikipedia.org/w/api.php', params={
            'action': 'query', 'list': 'search', 'srsearch': claim, 'utf8': '', 'format': 'json'
        }, headers=headers, timeout=5)
        
        if res.status_code != 200:
            return None
            
        data = res.json()
        search_results = data.get('query', {}).get('search', [])
        if not search_results:
            logger.info(f"Wiki search: no results for '{claim[:50]}...'")
            return None
            
        title = search_results[0]['title']
        logger.info(f"Wiki search hit: '{title}'")
        
        # 2. Get the sections of the page
        res = requests.get('https://en.wikipedia.org/w/api.php', params={
            'action': 'parse', 'page': title, 'prop': 'sections', 'format': 'json'
        }, headers=headers, timeout=5).json()
        
        sections = res.get('parse', {}).get('sections', [])
        
        # 3. Find the most relevant section for formulas
        target_section = None
        # First priority: Math/Physics specific sections
        for s in sections:
            line = s['line'].lower()
            if any(keyword in line for keyword in ['formula', 'equation', 'derivation', 'physics', 'calculation', 'mathematics']):
                target_section = s['index']
                break
                
        # If no specific section, we just grab the summary (section 0)
        if target_section is None:
            target_section = "0"
            
        # 4. Fetch the wikitext for that section
        res = requests.get('https://en.wikipedia.org/w/api.php', params={
            'action': 'parse', 'page': title, 'section': target_section, 'prop': 'wikitext', 'format': 'json'
        }, headers=headers, timeout=5).json()
        
        wikitext = res.get('parse', {}).get('wikitext', {}).get('*', '')
        
        # Hyper-Precise Extraction: We do NOT want to return 1500 chars (causes context bloat).
        # We will parse the wikitext to find the EXACT formula or numerical value.
        import re
        
        # 1. Check if the user is asking for a numerical value (often stored in {{val|...}})
        val_matches = re.findall(r'{{val\|([^}]+)}}', wikitext, re.IGNORECASE)
        if val_matches:
            # e.g., {{val|6.674|15|e=-11|u=m3/kg/s2}} -> 6.674e-11
            return f"Exact value: {val_matches[0]}"
            
        # 2. Look for explicit numerical values in scientific notation
        sci_matches = re.findall(r'\b\d+(?:\.\d+)?\s*(?:×|x|\*)\s*10\s*[-^]\s*\d+\b', wikitext)
        if sci_matches:
            return f"Exact value: {sci_matches[0]}"
            
        # 3. Look for exact LaTeX math formulas
        math_matches = re.findall(r'<math(?:[^>]*)>(.*?)</math>', wikitext, re.IGNORECASE)
        if math_matches:
            # Find the longest math match (most likely to be the full equation)
            longest_math = max(math_matches, key=len)
            return f"Exact formula: {longest_math.strip()}"
            
        # 4. Wikipedia Fallback: If no math/numbers found, fetch the clean plaintext extract
        ext_res = requests.get('https://en.wikipedia.org/w/api.php', params={
            'action': 'query', 'prop': 'extracts', 'titles': title, 'explaintext': '1', 'exintro': '1', 'format': 'json'
        }, headers=headers, timeout=5).json()
        
        pages = ext_res.get('query', {}).get('pages', {})
        for page_id, page_data in pages.items():
            extract = page_data.get('extract', '')
            if extract:
                sentences = re.split(r'(?<=[.!?])\s+', extract)
                for s in sentences:
                    if len(s) > 15 and ('is ' in s or '=' in s or 'approx' in s or 'value' in s or 'discovered' in s):
                        if not any(bad in s.lower() for bad in ['community', 'half full']):
                            return s[:200].strip()
                return extract[:200].strip()
                    
        # 5. DuckDuckGo HTML Fallback
        try:
            ddg_res = requests.get(f'https://html.duckduckgo.com/html/?q={claim}', headers=headers, timeout=5)
            if ddg_res.status_code == 200:
                from bs4 import BeautifulSoup
                soup = BeautifulSoup(ddg_res.text, 'html.parser')
                snippet = soup.find('a', class_='result__snippet')
                if snippet and snippet.text:
                    return snippet.text.strip()[:200]
        except Exception as e:
            logger.warning(f"DDG fallback failed: {e}")
            
        return None
        
    except Exception as e:
        logger.warning(f"Wiki search failed: {e}")
        return None
