"""Local server for GRAMA SAHAYA with Indian Language Model (Sarvam AI + Local Indic NLP) and Kannada Neural TTS."""

import asyncio
import base64
from collections import OrderedDict
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import re
import sys
import threading

import edge_tts
from sarvamai import SarvamAI
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

HAS_EDGE_TTS = True
HAS_SARVAMAI = True

EDGE_VOICE_MAP = {
    ('kn', 'female'): 'kn-IN-SapnaNeural',
    ('kn', 'male'): 'kn-IN-GaganNeural',
    ('en', 'female'): 'en-IN-NeerjaNeural',
    ('en', 'male'): 'en-IN-PrabhatNeural',
    ('hi', 'female'): 'hi-IN-SwaraNeural',
    ('hi', 'male'): 'hi-IN-MadhurNeural',
}

SARVAM_SPEAKER_MAP = {
    ('kn', 'female'): ('kn-IN', 'chaitra_kn_conversation'),
    ('kn', 'male'): ('kn-IN', 'chetan_kn_conversation'),
    ('en', 'female'): ('en-IN', 'ishita_en_customer'),
    ('en', 'male'): ('en-IN', 'shubh_en_narration'),
    ('hi', 'female'): ('hi-IN', 'ritu_hi_conversation'),
    ('hi', 'male'): ('hi-IN', 'amit_hi_conversational'),
}

CATEGORY_SYNONYMS = {
    'agriculture': 'farmer krishi raitha agriculture crop irrigation borewell solar pump seed loan kisan ರೈತ ಕೃಷಿ ಬೆಳೆ ಜಮೀನು ಭೂಮಿ ಕೊಳವೆಬಾವಿ ಸೋಲಾರ್',
    'women': 'women mahile lady mother girl bus travel gas cylinder ujjwala gruha lakshmi widow maternity ಮಹಿಳೆ ಮಹಿಳೆಯರು ಯಜಮಾನಿ ಲಕ್ಷ್ಮಿ ಬಸ್ ಗ್ಯಾಸ್ ವಿಧವೆ ಹೆಣ್ಣು',
    'education': 'student scholarship college school puc degree diploma marks vidyarthi vidyasiri ssp nsp ವಿದ್ಯಾರ್ಥಿ ಶಿಕ್ಷಣ ಶಾಲೆ ಕಾಲೇಜು ಸ್ಕಾಲರ್ ವಿದ್ಯಾರ್ಥಿವೇತನ',
    'healthcare': 'health hospital doctor medicine surgery insurance ayushman yashasvini bima ಆರೋಗ್ಯ ಆಸ್ಪತ್ರೆ ಚಿಕಿತ್ಸೆ ಔಷಧಿ ವಿಮೆ ಶಸ್ತ್ರಚಿಕಿತ್ಸೆ',
    'housing': 'house home electricity power current solar ration rice food kit toilet gruha jyothi anna bhagya pmay ಮನೆ ವಸತಿ ವಿದ್ಯುತ್ ಕರೆಂಟ್ ಪಡಿತರ ಅಕ್ಕಿ ರೇಷನ್ ಶೌಚಾಲಯ',
    'employment': 'job work employment skill training youth graduate diploma labour construction nrega yuva nidhi ಉದ್ಯೋಗ ಕೆಲಸ ತರಬೇತಿ ಯುವ ನಿರುದ್ಯೋಗ ಕಾರ್ಮಿಕ ನರೇಗಾ',
    'senior': 'senior citizen old age pension 60 65 sandhya suraksha atal maandhan ಹಿರಿಯ ವಯಸ್ಸಾದ ಪಿಂಚಣಿ ವೃದ್ಧಾಪ್ಯ ಸಂಧ್ಯಾ',
    'business': 'business loan bank account mudra vishwakarma artisan street vendor svanidhi pmjdy kutumba ವ್ಯಾಪಾರ ಸಾಲ ಬ್ಯಾಂಕ್ ಖಾತೆ ಕುಶಲಕರ್ಮಿ ಅಂಗಡಿ',
}

KANGLISH_HINTS = {
    'raitha': 'ರೈತ farmer agriculture',
    'rythu': 'ರೈತ farmer agriculture',
    'krishi': 'ಕೃಷಿ agriculture',
    'mane': 'ಮನೆ house housing pmay',
    'vidyut': 'ವಿದ್ಯುತ್ electricity gruha jyothi',
    'current': 'ವಿದ್ಯುತ್ electricity gruha jyothi',
    'akki': 'ಅಕ್ಕಿ rice anna bhagya ration',
    'ration': 'ಪಡಿತರ ration anna bhagya',
    'mahile': 'ಮಹಿಳೆ women gruha lakshmi',
    'bus': 'ಬಸ್ shakti free bus travel',
    'gas': 'ಗ್ಯಾಸ್ ujjwala lpg',
    'vidyarthi': 'ವಿದ್ಯಾರ್ಥಿ student scholarship',
    'college': 'ಕಾಲೇಜು student scholarship',
    'arogya': 'ಆರೋಗ್ಯ healthcare ayushman yashasvini',
    'aspatre': 'ಆಸ್ಪತ್ರೆ hospital healthcare',
    'kelasa': 'ಕೆಲಸ employment job mgnrega yuva nidhi',
    'udyoga': 'ಉದ್ಯೋಗ employment job',
    'saala': 'ಸಾಲ loan mudra business',
    'loan': 'ಸಾಲ loan mudra vishwakarma',
    'pinchani': 'ಪಿಂಚಣಿ pension senior sandhya suraksha',
    'pension': 'ಪಿಂಚಣಿ pension senior sandhya suraksha',
    'karmika': 'ಕಾರ್ಮಿಕ labour construction kbocwwb',
    'hiriya': 'ಹಿರಿಯ senior pension',
    # Kannada inflected root stems (match prefixes like ರೈತರಿಗೆ, ಮಹಿಳೆಯರಿಗೆ, ವಿದ್ಯಾರ್ಥಿಗಳಿಗೆ)
    'ರೈತ': 'ರೈತ ಕೃಷಿ farmer agriculture pm-kisan',
    'ಕೃಷಿ': 'ಕೃಷಿ ರೈತ agriculture krishi',
    'ಬೆಳೆ': 'ಬೆಳೆ crop insurance pmfby',
    'ಮಹಿಳೆ': 'ಮಹಿಳೆ ಮಹಿಳೆಯರು women gruha lakshmi',
    'ಲಕ್ಷ್ಮಿ': 'ಗೃಹ ಲಕ್ಷ್ಮಿ gruha lakshmi',
    'ಬಸ್': 'ಬಸ್ ಶಕ್ತಿ shakti free bus travel',
    'ಗ್ಯಾಸ್': 'ಗ್ಯಾಸ್ ಉಜ್ವಲ pmuy ujjwala lpg',
    'ವಿದ್ಯುತ್': 'ವಿದ್ಯುತ್ ಗೃಹ ಜ್ಯೋತಿ gruha jyothi electricity',
    'ಮನೆ': 'ಮನೆ ಆವಾಸ್ ಬಸವ ವಸತಿ house housing pmay basava',
    'ಅಕ್ಕಿ': 'ಅಕ್ಕಿ ಅನ್ನ ಭಾಗ್ಯ anna bhagya ration',
    'ಪಡಿತರ': 'ಪಡಿತರ ಅನ್ನ ಭಾಗ್ಯ anna bhagya ration',
    'ರೇಷನ್': 'ರೇಷನ್ ಅನ್ನ ಭಾಗ್ಯ anna bhagya ration',
    'ವಿದ್ಯಾರ್ಥಿ': 'ವಿದ್ಯಾರ್ಥಿ ವಿದ್ಯಾರ್ಥಿವೇತನ student scholarship nsp vidyasiri',
    'ಸ್ಕಾಲರ್': 'ಸ್ಕಾಲರ್ ವಿದ್ಯಾರ್ಥಿವೇತನ scholarship nsp vidyasiri',
    'ಆರೋಗ್ಯ': 'ಆರೋಗ್ಯ ಆಯುಷ್ಮಾನ್ ಯಶಸ್ವಿನಿ healthcare ayushman yashasvini',
    'ಆಸ್ಪತ್ರೆ': 'ಆಸ್ಪತ್ರೆ ಆಯುಷ್ಮಾನ್ healthcare ayushman',
    'ಚಿಕಿತ್ಸೆ': 'ಚಿಕಿತ್ಸೆ ಆಯುಷ್ಮಾನ್ healthcare ayushman',
    'ಪಿಂಚಣಿ': 'ಪಿಂಚಣಿ ಸಂಧ್ಯಾ ಸುರಕ್ಷಾ pension senior sandhya suraksha',
    'ಹಿರಿಯ': 'ಹಿರಿಯ ಪಿಂಚಣಿ senior citizen pension sandhya',
    'ಸಾಲ': 'ಸಾಲ ಮುದ್ರಾ ವಿಶ್ವಕರ್ಮ loan mudra vishwakarma',
    'ಬ್ಯಾಂಕ್': 'ಬ್ಯಾಂಕ್ ಜನ್ ಧನ್ ಮುದ್ರಾ bank pmjdy mudra',
    'ಉದ್ಯೋಗ': 'ಉದ್ಯೋಗ ನರೇಗಾ ಯುವ ನಿಧಿ employment mgnrega yuva nidhi',
    'ಕೆಲಸ': 'ಕೆಲಸ ನರೇಗಾ employment mgnrega',
    'ಕಾರ್ಮಿಕ': 'ಕಾರ್ಮಿಕ ಕಟ್ಟಡ labour kbocwwb maandhan',
    'ಹಣ': 'ಹಣ ಆರ್ಥಿಕ ನೆರವು ನಗದು cash transfer',
}

AUDIO_CACHE = OrderedDict()
CACHE_LOCK = threading.Lock()
MAX_CACHE_ITEMS = 120


def load_schemes_catalog() -> list[dict]:
    """Parse the 43 scheme entries directly from index.html so there is a single source of truth."""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    html_path = os.path.join(base_dir, 'index.html')
    with open(html_path, 'r', encoding='utf-8') as f:
        html = f.read()

    m = re.search(r'const SCHEMES = \[(.*?)\n    \];', html, re.S)
    if not m:
        return []
    block = m.group(1)
    entries = re.findall(
        r"id:\s*'([^']+)',\s*category:\s*'([^']+)',\s*level:\s*'([^']+)',\s*url:\s*'([^']+)',\s*helpline:\s*'([^']*)',\s*tags:\s*\[([^\]]*)\],"
        r".*?title:\s*\{\s*kn:\s*'([^']*)',\s*en:\s*'([^']*)',\s*hi:\s*'([^']*)'\s*\},"
        r".*?benefit:\s*\{\s*kn:\s*'([^']*)',\s*en:\s*'([^']*)',\s*hi:\s*'([^']*)'\s*\},"
        r".*?desc:\s*\{\s*kn:\s*'([^']*)',\s*en:\s*'([^']*)',\s*hi:\s*'([^']*)'\s*\},"
        r".*?elig:\s*\{\s*kn:\s*'([^']*)',\s*en:\s*'([^']*)',\s*hi:\s*'([^']*)'\s*\},",
        block,
        re.S,
    )
    schemes = []
    for e in entries:
        schemes.append({
            'id': e[0],
            'category': e[1],
            'level': e[2],
            'url': e[3],
            'helpline': e[4],
            'tags': [t.strip().strip("'") for t in e[5].split(',') if t.strip()],
            'title': {'kn': e[6], 'en': e[7], 'hi': e[8]},
            'benefit': {'kn': e[9], 'en': e[10], 'hi': e[11]},
            'desc': {'kn': e[12], 'en': e[13], 'hi': e[14]},
            'elig': {'kn': e[15], 'en': e[16], 'hi': e[17]},
        })
    return schemes


class LocalIndicSchemeModel:
    """Built-in Indic character+word TF-IDF semantic model for Kannada/English/Hindi scheme understanding."""

    def __init__(self, schemes: list[dict]):
        self.schemes = schemes
        self.docs = []
        for s in schemes:
            cat_syn = CATEGORY_SYNONYMS.get(s['category'], '')
            lvl_syn = 'karnataka state ರಾಜ್ಯಾ ಸರ್ಕಾರ' if s['level'] == 'karnataka' else 'central india bharat ಕೇಂದ್ರ ಸರ್ಕಾರ ಭಾರತ'
            doc = ' '.join([
                s['id'].replace('-', ' '),
                s['category'],
                lvl_syn,
                cat_syn,
                ' '.join(s['tags']),
                s['title']['kn'], s['title']['en'], s['title']['hi'],
                s['benefit']['kn'], s['benefit']['en'], s['benefit']['hi'],
                s['desc']['kn'], s['desc']['en'], s['desc']['hi'],
                s['elig']['kn'], s['elig']['en'],
            ])
            self.docs.append(doc)

        if self.docs:
            self.char_vec = TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 5), lowercase=True)
            self.word_vec = TfidfVectorizer(ngram_range=(1, 2), lowercase=True)
            self.char_mat = self.char_vec.fit_transform(self.docs)
            self.word_mat = self.word_vec.fit_transform(self.docs)
        else:
            self.char_vec = None

    def expand_query(self, text: str) -> str:
        low = text.lower()
        extras = [v for k, v in KANGLISH_HINTS.items() if k in low]
        return f'{text} {" ".join(extras)}'.strip()

    def search(self, query: str, top_k: int = 3) -> list[tuple[dict, float]]:
        if not self.schemes or not self.char_vec:
            return []
        expanded = self.expand_query(query)
        c_sim = cosine_similarity(self.char_vec.transform([expanded]), self.char_mat)[0]
        w_sim = cosine_similarity(self.word_vec.transform([expanded]), self.word_mat)[0]
        scores = 0.6 * c_sim + 0.4 * w_sim
        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
        return [(self.schemes[idx], float(sc)) for idx, sc in ranked[:top_k]]

    def respond(self, message: str, lang: str, ctx: dict) -> dict:
        q = message.strip().lower()
        mode = ctx.get('mode', 'home')
        reply_lang = lang if lang in ('kn', 'en', 'hi') else 'kn'

        # 1. Context continuation intents
        if re.search(r'(ಮುಂದಿನ ಹಂತ|next step|ಮುಂದೆ|aage|continue|ಹೇಗೆ ಮುಂದುವ|what next)', q):
            if mode == 'modal' and ctx.get('schemeId'):
                return {
                    'reply': (
                        'ಖಂಡಿತ, ಮುಂದಿನ ಹಂತಕ್ಕೆ ಹೋಗೋಣ. ಪರದೆಯ ಮೇಲಿನ ಹಂತವನ್ನು ನಾನು ನವೀಕರಿಸಿದ್ದೇನೆ.'
                        if reply_lang == 'kn'
                        else 'Sure, moving to the next step on your screen.'
                    ),
                    'action': 'next_step',
                    'schemeId': ctx.get('schemeId'),
                }
            if mode == 'eligibility_step':
                return {
                    'reply': (
                        'ಅರ್ಹತೆ ಪರಿಶೀಲನೆಯ ಮುಂದಿನ ಪ್ರಶ್ನೆಗೆ ಹೋಗೋಣ.'
                        if reply_lang == 'kn'
                        else 'Moving to the next question in the Eligibility Checker.'
                    ),
                    'action': 'next_step',
                }

        if mode == 'modal' and ctx.get('schemeId'):
            if re.search(r'(ದಾಖಲೆ|document|doc|कागज़|दस्तावेज़)', q):
                return {
                    'reply': (
                        'ಈ ಯೋಜನೆಗೆ ಬೇಕಾದ ದಾಖಲೆಗಳ ಪಟ್ಟಿಯನ್ನು ತೋರಿಸುತ್ತಿದ್ದೇನೆ.'
                        if reply_lang == 'kn'
                        else 'Showing the required documents for this scheme.'
                    ),
                    'action': 'show_docs',
                    'schemeId': ctx.get('schemeId'),
                }
            if re.search(r'(ಪೋರ್ಟಲ್|portal|link|ಲಿಂಕ್|website|ವೆಬ್)', q):
                return {
                    'reply': (
                        'ಸುರಕ್ಷಿತ ಅಧಿಕೃತ ಸರ್ಕಾರಿ ಪೋರ್ಟಲ್ ತೆರೆಯುವ ಬಟನ್ ಇಲ್ಲಿದೆ.'
                        if reply_lang == 'kn'
                        else 'Here is the verified official government portal link.'
                    ),
                    'action': 'show_portal',
                    'schemeId': ctx.get('schemeId'),
                }

        if re.search(r'(ಅರ್ಹತೆ|eligib|ಚೆಕ್|ಪರಿಶೀಲ|paatrata)', q):
            return {
                'reply': (
                    '6-ಹಂತದ ಅರ್ಹತೆ ಪರಿಶೀಲಕವನ್ನು ತೆರೆಯುತ್ತಿದ್ದೇನೆ. ನಿಮ್ಮ ವಿವರಗಳನ್ನು ಆರಿಸಿ, ನಿಮಗೆ ಸೂಕ್ತವಾದ ಯೋಜನೆಗಳನ್ನು ತೋರಿಸುತ್ತೇನೆ.'
                    if reply_lang == 'kn'
                    else 'Opening the 6-step Eligibility Checker to match schemes for you.'
                ),
                'action': 'open_eligibility',
            }

        if re.search(r'(ಸಹಾಯವಾಣಿ|helpline|csc|ಗ್ರಾಮ ಒನ್|phone|call|ನಂಬರ್)', q):
            return {
                'reply': (
                    'ಸಹಾಯವಾಣಿ ಮತ್ತು ಗ್ರಾಮ ಒನ್ ಕೇಂದ್ರಗಳ ಮಾಹಿತಿಯನ್ನು ತೆರೆಯುತ್ತಿದ್ದೇನೆ. ಪ್ರಮುಖ ಸಂಖ್ಯೆಗಳು: ಪಿಎಂ ಕಿಸಾನ್ 155261, ಆಯುಷ್ಮಾನ್ 14555, ಕರ್ನಾಟಕ ಗ್ಯಾರಂಟಿ 1902.'
                    if reply_lang == 'kn'
                    else 'Opening Help & Helplines. Key numbers: PM-KISAN 155261, Ayushman 14555, Karnataka Guarantee 1902.'
                ),
                'action': 'open_help',
            }

        if re.search(r'^(ಕರ್ನಾಟಕ|karnataka|ರಾಜ್ಯ)(\s+ಯೋಜನೆ.*)?$', q):
            return {
                'reply': (
                    'ಕರ್ನಾಟಕ ರಾಜ್ಯ ಸರ್ಕಾರದ ಎಲ್ಲಾ 19 ಯೋಜನೆಗಳನ್ನು ತೋರಿಸುತ್ತಿದ್ದೇನೆ. ನಿಮಗೆ ಯಾವ ಯೋಜನೆಯ ವಿವರ ಬೇಕು?'
                    if reply_lang == 'kn'
                    else 'Showing all 19 Karnataka State Government schemes. Which one would you like to open?'
                ),
                'action': 'filter_karnataka',
            }

        if re.search(r'^(ಕೇಂದ್ರ|central|india|ಭಾರತ)(\s+ಯೋಜನೆ.*)?$', q):
            return {
                'reply': (
                    'ಭಾರತ ಕೇಂದ್ರ ಸರ್ಕಾರದ ಎಲ್ಲಾ 24 ಯೋಜನೆಗಳನ್ನು ತೋರಿಸುತ್ತಿದ್ದೇನೆ. ನಿಮಗೆ ಯಾವ ಯೋಜನೆಯ ವಿವರ ಬೇಕು?'
                    if reply_lang == 'kn'
                    else 'Showing all 24 Central Government of India schemes. Which one would you like to explore?'
                ),
                'action': 'filter_central',
            }

        # 2. Semantic Indic TF-IDF matching across all 43 schemes
        matches = self.search(message, top_k=3)
        if matches and matches[0][1] >= 0.12:
            top, score = matches[0]
            alts = [m[0]['title'][reply_lang] for m in matches[1:] if m[1] >= 0.10]
            if reply_lang == 'kn':
                alt_text = f"\nಇತರೆ ಸಂಬಂಧಿತ ಯೋಜನೆಗಳು: {', '.join(alts)}." if alts else ''
                reply = (
                    f"ನಿಮ್ಮ ಪ್ರಶ್ನೆಗೆ ಸೂಕ್ತವಾದ ಯೋಜನೆ: \"{top['title']['kn']}\".\n"
                    f"ಪ್ರಯೋಜನ: {top['benefit']['kn']}.\n"
                    f"ಅರ್ಹತೆ: {top['elig']['kn']}{alt_text}\n\n"
                    f"ನಾನು ಪರದೆಯ ಮೇಲೆ ಈ ಯೋಜನೆಯ ವಿವರ ಮತ್ತು ಅರ್ಜಿ ಹಂತಗಳನ್ನು ತೆರೆಯುತ್ತಿದ್ದೇನೆ. ಮುಂದಿನ ಹಂತಕ್ಕೆ ಹೋಗೋಣವೇ?"
                )
            elif reply_lang == 'hi':
                alt_text = f"\nअन्य संबंधित योजनाएं: {', '.join(alts)}." if alts else ''
                reply = (
                    f"आपके लिए उपयुक्त योजना: \"{top['title']['hi']}\".\n"
                    f"लाभ: {top['benefit']['hi']}.\n"
                    f"पात्रता: {top['elig']['hi']}{alt_text}\n\n"
                    f"मैं स्क्रीन पर इसके चरण खोल रहा हूँ।"
                )
            else:
                alt_text = f"\nRelated schemes: {', '.join(alts)}." if alts else ''
                reply = (
                    f"Best matching scheme: \"{top['title']['en']}\".\n"
                    f"Benefit: {top['benefit']['en']}.\n"
                    f"Eligibility: {top['elig']['en']}{alt_text}\n\n"
                    f"I am opening its details and steps on your screen. Shall we walk through Step 1?"
                )
            return {'reply': reply, 'action': 'open_scheme', 'schemeId': top['id']}

        # 3. Screen-aware helpful prompt
        if reply_lang == 'kn':
            return {
                'reply': (
                    'ನಮಸ್ಕಾರ! ನಾನು ಕನ್ನಡ AI ಸಹಾಯಕ. ನೀವು ರೈತ, ಮಹಿಳೆ, ವಿದ್ಯಾರ್ಥಿ, ಪಿಂಚಣಿ, ಮನೆ, ಆರೋಗ್ಯ, ಅಥವಾ ಸಾಲದ ಯೋಜನೆಗಳ ಬಗ್ಗೆ ಕನ್ನಡದಲ್ಲಿ ಕೇಳಬಹುದು — ಉದಾಹರಣೆಗೆ "ರೈತರಿಗೆ ಹಣದ ಯೋಜನೆ", "ಗೃಹ ಲಕ್ಷ್ಮಿ ದಾಖಲೆ", ಅಥವಾ "ವಿದ್ಯಾರ್ಥಿ ಸ್ಕಾಲರ್‌ಶಿಪ್".'
                ),
                'action': 'none',
            }
        return {
            'reply': 'Ask me about any Central or Karnataka scheme in Kannada, English, or Hindi — for example "farmer support", "Gruha Lakshmi documents", "student scholarship", or "senior pension".',
            'action': 'none',
        }


SCHEMES_CATALOG = load_schemes_catalog()
LOCAL_INDIC_MODEL = LocalIndicSchemeModel(SCHEMES_CATALOG)


def call_sarvam_llm(api_key: str, message: str, lang: str, ctx: dict, history: list) -> dict:
    """Use Sarvam AI's Indian Language Model (sarvam-105b) with live screen context."""
    client = SarvamAI(api_subscription_key=api_key)
    compact_catalog = '\n'.join(
        f"- {s['id']} ({s['level']}/{s['category']}): {s['title']['kn']} | {s['title']['en']} | Benefit: {s['benefit']['en']}"
        for s in SCHEMES_CATALOG
    )

    lang_instruction = (
        'Always reply primarily in natural, warm spoken Kannada (ಕನ್ನಡ).'
        if lang == 'kn'
        else 'Always reply in clear natural Hindi (हिन्दी).'
        if lang == 'hi'
        else 'Reply clearly in simple Indian English.'
    )

    system_prompt = (
        "You are Grama Mitra (ಗ್ರಾಮ ಮಿತ್ರ), an empathetic Indian Government Welfare AI Voice Assistant for rural citizens in Karnataka & India.\n"
        f"{lang_instruction}\n"
        "You can see the user's current website screen context below:\n"
        f"{json.dumps(ctx, ensure_ascii=False)}\n\n"
        "Available 43 verified schemes:\n"
        f"{compact_catalog}\n\n"
        "Return ONLY valid JSON with keys:\n"
        '{"reply": "<concise helpful reply asking how to continue their current step>", '
        '"action": "<one of: none, open_scheme, next_step, show_docs, show_portal, open_eligibility, open_help, filter_karnataka, filter_central>", '
        '"schemeId": "<scheme id if action is open_scheme/show_docs/show_portal/next_step else null>"}\n'
        "Keep 'reply' under 75 words so it sounds natural when read aloud."
    )

    messages = [{'role': 'system', 'content': system_prompt}]
    for item in (history or [])[-6:]:
        role = 'assistant' if item.get('sender') == 'bot' else 'user'
        txt = str(item.get('text') or '').strip()
        if txt:
            messages.append({'role': role, 'content': txt[:400]})
    messages.append({'role': 'user', 'content': message})

    resp = client.chat.completions(
        model='sarvam-105b',
        messages=messages,
        temperature=0.3,
        max_tokens=300,
    )
    raw = (resp.choices[0].message.content or '').strip()
    # Parse JSON block cleanly if wrapped in markdown fences
    cleaned = re.sub(r'^```(?:json)?\s*|\s*```$', '', raw, flags=re.S).strip()
    try:
        parsed = json.loads(cleaned)
        return {
            'reply': str(parsed.get('reply') or raw),
            'action': str(parsed.get('action') or 'none'),
            'schemeId': parsed.get('schemeId'),
            'engine': 'sarvam-ai',
            'model': 'sarvam-105b',
        }
    except json.JSONDecodeError:
        return {
            'reply': raw,
            'action': 'none',
            'schemeId': None,
            'engine': 'sarvam-ai',
            'model': 'sarvam-105b',
        }


def format_rate(rate_val: float) -> str:
    """Convert multiplier (e.g., 0.92, 1.0, 1.15) into edge-tts percentage string."""
    try:
        pct = round((float(rate_val) - 1.0) * 100)
    except (TypeError, ValueError):
        pct = -4
    pct = max(-40, min(40, pct))
    return f'+{pct}%' if pct >= 0 else f'{pct}%'


async def _synthesize_edge_async(text: str, voice: str, rate_str: str) -> bytes:
    communicate = edge_tts.Communicate(text=text, voice=voice, rate=rate_str, pitch='+1Hz')
    audio_chunks = bytearray()
    async for chunk in communicate.stream():
        if chunk.get('type') == 'audio':
            audio_chunks.extend(chunk['data'])
    return bytes(audio_chunks)


def synthesize_sarvam_tts(text: str, lang: str, gender: str, rate_val: float, api_key: str) -> tuple[bytes, str]:
    lang_code, speaker = SARVAM_SPEAKER_MAP.get((lang, gender), ('kn-IN', 'chaitra_kn_conversation'))
    client = SarvamAI(api_subscription_key=api_key)
    resp = client.text_to_speech.convert(
        text=text[:1400],
        language_code=lang_code,
        speaker=speaker,
        model='bulbul:v4-flash',
        pace=max(0.6, min(1.5, float(rate_val))),
        output_audio_codec='mp3',
        enable_preprocessing=True,
    )
    if not resp.audios:
        raise RuntimeError('Sarvam TTS returned empty audio')
    return base64.b64decode(resp.audios[0]), f'Sarvam {speaker}'


def synthesize_speech(text: str, lang: str, gender: str, rate_val: float, sarvam_key: str = '') -> tuple[bytes, str]:
    """Generate or fetch cached neural MP3 audio (Sarvam Bulbul when key present, else Microsoft Neural)."""
    rate_str = format_rate(rate_val)
    provider = 'sarvam' if sarvam_key else 'edge'
    cache_key = (provider, text, lang, gender, rate_str)

    with CACHE_LOCK:
        if cache_key in AUDIO_CACHE:
            AUDIO_CACHE.move_to_end(cache_key)
            return AUDIO_CACHE[cache_key]

    if sarvam_key:
        try:
            audio_bytes, voice_label = synthesize_sarvam_tts(text, lang, gender, rate_val, sarvam_key)
        except Exception:
            voice_label = EDGE_VOICE_MAP.get((lang, gender), 'kn-IN-SapnaNeural')
            audio_bytes = asyncio.run(_synthesize_edge_async(text, voice_label, rate_str))
    else:
        voice_label = EDGE_VOICE_MAP.get((lang, gender), 'kn-IN-SapnaNeural')
        audio_bytes = asyncio.run(_synthesize_edge_async(text, voice_label, rate_str))

    with CACHE_LOCK:
        AUDIO_CACHE[cache_key] = (audio_bytes, voice_label)
        if len(AUDIO_CACHE) > MAX_CACHE_ITEMS:
            AUDIO_CACHE.popitem(last=False)

    return audio_bytes, voice_label


class GramaSahayaHandler(SimpleHTTPRequestHandler):
    """Serves static files, Indian Language Model (/api/chat), and Kannada Neural TTS (/api/tts)."""

    def end_headers(self):
        self.send_header('Cache-Control', 'no-store')
        super().end_headers()

    def _send_json(self, code: int, data: dict):
        payload = json.dumps(data, ensure_ascii=False).encode('utf-8')
        self.send_response(code)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def _read_json(self) -> dict:
        length = int(self.headers.get('Content-Length', '0'))
        raw_body = self.rfile.read(min(length, 65536))
        return json.loads(raw_body.decode('utf-8'))

    def _get_sarvam_key(self) -> str:
        hdr = (self.headers.get('X-Sarvam-Key') or '').strip()
        return hdr or os.environ.get('SARVAM_API_KEY', '').strip()

    def do_GET(self):
        if self.path in ('/api/tts/health', '/api/ai/health'):
            has_key = bool(self._get_sarvam_key())
            self._send_json(200, {
                'ok': HAS_EDGE_TTS,
                'sarvamai_installed': HAS_SARVAMAI,
                'sarvam_configured': has_key,
                'llm_model': 'sarvam-105b' if has_key else 'indic-tfidf-kn',
                'tts_engine': 'sarvam-bulbul-v4' if has_key else 'edge-neural-kn',
                'schemes_loaded': len(SCHEMES_CATALOG),
                'voices': {f'{k[0]}_{k[1]}': v for k, v in EDGE_VOICE_MAP.items()},
            })
            return
        super().do_GET()

    def do_POST(self):
        if self.path == '/api/chat':
            try:
                data = self._read_json()
                message = (data.get('message') or '').strip()
                lang = data.get('lang', 'kn')
                ctx = data.get('screenContext') or {}
                history = data.get('history') or []
                if not message:
                    self._send_json(400, {'error': 'Empty message'})
                    return

                sarvam_key = self._get_sarvam_key()
                if sarvam_key:
                    try:
                        res = call_sarvam_llm(sarvam_key, message, lang, ctx, history)
                        self._send_json(200, res)
                        return
                    except Exception as exc:
                        # Seamless fallback to Local Indic NLP Model if key/quota fails
                        fallback = LOCAL_INDIC_MODEL.respond(message, lang, ctx)
                        fallback['engine'] = 'local-indic-nlp'
                        fallback['model'] = 'indic-tfidf-kn'
                        fallback['sarvam_warning'] = str(exc)
                        self._send_json(200, fallback)
                        return

                res = LOCAL_INDIC_MODEL.respond(message, lang, ctx)
                res['engine'] = 'local-indic-nlp'
                res['model'] = 'indic-tfidf-kn'
                self._send_json(200, res)
                return
            except Exception as exc:
                self._send_json(500, {'error': str(exc)})
                return

        if self.path != '/api/tts':
            self.send_error(404, 'Not found')
            return

        try:
            data = self._read_json()
            text = (data.get('text') or '').strip()
            lang = data.get('lang', 'kn')
            gender = data.get('gender', 'female')
            rate = float(data.get('rate', 0.96))

            if not text:
                self.send_error(400, 'Empty text')
                return

            text = text[:2500]
            sarvam_key = self._get_sarvam_key()
            audio_bytes, voice_label = synthesize_speech(text, lang, gender, rate, sarvam_key)
            self.send_response(200)
            self.send_header('Content-Type', 'audio/mpeg')
            self.send_header('X-Neural-Voice', voice_label)
            self.send_header('Content-Length', str(len(audio_bytes)))
            self.end_headers()
            self.wfile.write(audio_bytes)
        except Exception as exc:
            self._send_json(500, {'error': str(exc)})

    def log_message(self, format, *args):
        sys.stderr.write(f'[server] {format % args}\n')


if __name__ == '__main__':
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    server = ThreadingHTTPServer(('127.0.0.1', 8080), GramaSahayaHandler)
    print(
        f'GRAMA SAHAYA server running at http://127.0.0.1:8080 '
        f'(Schemes: {len(SCHEMES_CATALOG)}, Indic LLM: sarvamai+local-tfidf, Kannada TTS: True)',
        flush=True,
    )
    server.serve_forever()
