import json
import math
import os
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timezone
from functools import lru_cache
from pathlib import Path
from urllib.parse import quote, urljoin, urlsplit, urlunsplit

import requests
from bs4 import BeautifulSoup

from stages.search_clients import (
    SERPER_URL,
    check_api_key,
    google_image_matches,
    select_keyframes,
)
from stages.geocode import classify_location_mismatch, geocode
from stages.location import load_recognizer
from stages.location_extraction import extract_candidates
from stages.web import save_thumbnail, wayback_earliest
from utils.cache import cached
from utils.errors import StopRun
from utils.files import trim
from utils.http import request
from utils.json_ld import _date_value, json_ld_nodes, public_http_url
from utils.media_metadata import CORE_METADATA_FIELDS, extract_media
from utils.ytdlp import cookie_file_from_env

from .assessment import _video_context
from .output_schemas import _object

MAX_GEOCODED_PLACES = 6
MAX_LINKS = 10
MAX_EVIDENCES = 3
MAX_CYCLES = 3
MAX_ATTEMPTS = 3
CONFIDENCE_THRESHOLD = 93
RELEVANCE_WINDOW = 250
SCORE_WEIGHTS = {"website_quality": 0.25, "newness": 0.25, "relevance": 0.5}
NEWNESS_DAYS = (7, 15, 30, 90, 180, 365, 730)
DATE_TEXT = re.compile(r"\b([A-Za-z]+) (\d{1,2}), (\d{4})\b")
SENTENCE_END = re.compile(r"[.!?][\"')\]]*$")
FACTCHECK_URL = re.compile(r"fact[\W_]*check", re.I)
PAGE_SHELL = re.compile(
    r"\b(?:this\s+post\s+is\s+only\s+available\s+in\s+the\s+x\s+app|"
    r"scan\s+to\s+get\s+app|sensitive\s+content|log\s+in|sign\s+in|sign\s+up|"
    r"post|youtube|msn|tiktok(?:\s*[-\u2013\u2014]\s*make\s+your\s+day)?)\b",
    re.I,
)


def is_factcheck_url(url):
    return bool(FACTCHECK_URL.search(str(url or "")))


def _allowed_url(url):
    return public_http_url(url) and not is_factcheck_url(url)


def _page_content(soup, title, description):
    ignored = {
        "this", "that", "with", "from", "have", "will", "when", "what",
        "news", "video", "watch", "breaking", "latest", "live", "updates",
    }

    def words(value):
        return set(re.findall(r"[^\W\d_]{4,}", value.casefold())) - ignored

    targets = words(title) or words(description or "")
    candidates = soup.find_all(["article", "main"])
    candidates += soup.find_all(attrs={"itemprop": "articleBody"})
    if not candidates:
        candidates = [soup.body or soup]

    def score(node):
        text = node.get_text(" ", strip=True)
        headings = node.find_all(["h1", "h2"])
        heading_match = max(
            (len(targets & words(tag.get_text(" ", strip=True))) for tag in headings),
            default=0,
        )
        return heading_match, len(targets & words(text[:1500])), -len(text)

    context = max(candidates, key=score)
    body = context.get_text(" ", strip=True)
    if (
        targets and len(body) < 300 and context.find(["h1", "h2"])
        and not targets & words(body)
    ):
        return None
    return body


def _meaningful_body(body, title):
    if not body or _clean(body).casefold() == title.casefold():
        return False
    text = PAGE_SHELL.sub(" ", body)
    text = re.sub(
        r"\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|"
        r"Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\b",
        " ", text, flags=re.I,
    )
    return (
        len(set(re.findall(r"[^\W\d_]{2,}", text.casefold()))) >= 4
        or len(re.findall(r"[\u3400-\u4dbf\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]", text)) >= 12
    )


def _url_key(url):
    parsed = urlsplit(url)
    return urlunsplit(
        (
            parsed.scheme.lower(),
            parsed.netloc.lower(),
            parsed.path or "/",
            parsed.query,
            "",
        )
    )


def _clean(value, maximum=12000):
    return re.sub(r"\s+", " ", str(value or "")).strip()[:maximum]


def _error(errors, stage, error):
    message = _clean(error, 500)
    for name in (
        "SERPER_API_KEY",
        "GOOGLE_CLOUD_VISION_API_KEY",
        "YTDLP_COOKIE_FILE",
    ):
        secret = os.environ.get(name)
        if secret:
            message = message.replace(secret, "[redacted]")
    message = re.sub(
        r"([?&](?:key|api_key|token)=)[^&\s]+", r"\1[redacted]", message, flags=re.I
    )
    errors.append({"stage": stage, "message": message})


def _download_html(session, url):
    response = session.get(url, timeout=20, allow_redirects=True, stream=True)
    try:
        response.raise_for_status()
        final_url = getattr(response, "url", None) or url
        redirects = [getattr(item, "url", "") for item in getattr(response, "history", [])]
        if not all(_allowed_url(item) for item in redirects + [final_url]):
            return None
        content_type = (response.headers.get("Content-Type") or "").lower()
        if content_type and "html" not in content_type and "text/plain" not in content_type:
            return None
        content = bytearray()
        for chunk in response.iter_content(chunk_size=65536):
            content.extend(chunk)
            if len(content) >= 5000000:
                return None
        html = bytes(content).decode(getattr(response, "encoding", None) or "utf-8", errors="replace")
    finally:
        response.close()
    return html, final_url


def _json_ld(soup):
    nodes = []
    for script in soup.find_all("script", attrs={"type": re.compile(r"ld\+json", re.I)}):
        try:
            structured = json.loads(script.string or script.get_text())
        except (TypeError, ValueError):
            continue
        for node in json_ld_nodes(structured):
            nodes.append(node)
    return nodes


def inspect_page(session, url, *, require_body=True):
    if not _allowed_url(url):
        return None
    downloaded = _download_html(session, url)
    if downloaded is None:
        return None
    html, final_url = downloaded
    soup = BeautifulSoup(html, "html.parser")
    canonical_tag = soup.find("link", rel=lambda value: value and "canonical" in value)
    canonical_url = (
        urljoin(final_url, canonical_tag.get("href")) if canonical_tag and canonical_tag.get("href") else final_url
    )
    og_url = soup.find("meta", attrs={"property": "og:url"})
    source_urls = [canonical_url] + ([urljoin(final_url, og_url["content"])] if og_url and og_url.get("content") else [])
    nodes = _json_ld(soup)
    if not all(_allowed_url(item) for item in source_urls):
        return None

    def meta(*names):
        for name in names:
            for attribute in ("property", "name", "itemprop"):
                node = soup.find("meta", attrs={attribute: name})
                if node and node.get("content"):
                    return _clean(node["content"])
        return None

    title_node = soup.find("title")
    title = meta("og:title", "twitter:title") or _clean(title_node.get_text(" ", strip=True) if title_node else "", 1000)
    description = meta("og:description", "description", "twitter:description")
    site_name = meta("og:site_name")
    author = meta("author", "article:author")
    published_at = _date_value(meta("article:published_time", "datePublished", "uploadDate", "date", "pubdate"))
    for node in nodes:
        published_at = published_at or _date_value(node.get("datePublished") or node.get("uploadDate"))
        node_author = node.get("author")
        if not author and isinstance(node_author, str):
            author = _clean(node_author)
        elif not author and isinstance(node_author, dict):
            author = _clean(node_author.get("name")) or None
    access_challenge = re.search(
        r"access denied|captcha|just a moment|attention required|sign in to continue", title, re.I
    )
    if access_challenge and require_body:
        return None
    for tag in soup.find_all(["script", "style", "noscript", "nav", "footer", "header", "form"]):
        tag.decompose()
    body_text = _page_content(soup, title, description)
    body = _clean(body_text) if not access_challenge and _meaningful_body(body_text, title) else ""
    if require_body and not body:
        return None
    return {
        "source": _url_key(canonical_url),
        "original_url": url,
        "final_url": final_url,
        "canonical_url": canonical_url,
        "title": title,
        "description": description,
        "body": body,
        "published_at": published_at,
        "author": author,
        "site_name": site_name,
    }


def _platform_metadata(post_url, session, errors):
    try:
        extraction = extract_media(post_url, session, cookie_file=cookie_file_from_env())
    except ImportError:
        raise
    except Exception as error:
        _error(errors, "retrieval.metadata", error)
        return None
    for error in extraction.get("errors") or []:
        _error(errors, "retrieval.metadata", error.get("message", "Metadata retrieval failed"))
    sources = extraction.get("field_sources") or {}
    raw = extraction.get("metadata") or {}
    metadata = {
        field: raw[field] for field in CORE_METADATA_FIELDS
        if raw.get(field) and sources.get(field) != "url_pattern"
    }
    if (
        not metadata
        or not all(_allowed_url(raw[field]) for field in ("canonical_url", "webpage_url") if raw.get(field))
        or is_factcheck_url(metadata.get("uploader_profile"))
    ):
        return None
    return metadata, {field: sources[field] for field in metadata if field in sources}, raw.get("thumbnail_url")


CLAIM_VERIFIER_PROMPT = """Evaluate whether the existing information is sufficient to determine the accuracy of the Claim
within the context provided by the Video_information. Please follow these steps:
1. Analyze whether the information in QA_CONTEXTS sufficiently supports the accuracy assessment of the Claim.
2. Verify if the verbs, nouns, and other lexical elements used in the Claim align with the provided contextual
information.
3. Determine if the existing data is adequate to make a reliable judgment on the accuracy of the Claim.

Note: The task is not to judge the truthfulness of the Claim but to assess whether the existing information is
sufficient to make such a determination.
Judgment is Yes or No. Confidence is 0 to 100 percent. Reason is a detailed explanation for the judgment, including
specific evidence from the provided information that explains why the information is sufficient or insufficient to
determine the accuracy of the Claim.
"""

INITIAL_QUESTION_PROMPT = """Based on the provided Video_information and Claim, generate a series of professional, detailed
questions to comprehensively assess the authenticity of the video content and verify the accuracy of the Claim.

Requirements:
1. Primary_Question: generate 1 crucial question addressing the most significant or potentially dubious aspect of the
Claim. This question should target the core issue, most effectively validating the Claim and video content
authenticity.
2. Secondary_Questions: generate 2 to 4 secondary questions, each targeting a different potential point of contention
in the Claim.
- Each secondary question should focus on Claim content not addressed by the primary question.
- Ensure secondary questions cover all potentially problematic aspects of the Claim.
- Secondary questions should be distinct, each addressing a different point of contention.
- The number of secondary questions should flexibly range from 2 to 4, based on the Claim's complexity and number of
contentious points.
General rules:
- Each question should be a complete sentence, not exceeding 20 words.
- Questions should be clear, specific, and directly aimed at verifying authenticity.
- Questions should consider the relevant context provided in the Video_information.

Analysis steps:
1. Carefully analyze the Claim, identifying all potential points of contention.
2. Focus the primary question on the most critical or likely contentious point.
3. Allocate remaining contentious points to secondary questions, ensuring comprehensive coverage.
4. Determine the appropriate number of secondary questions (2-4) based on the quantity and significance of
contentious points.
5. Reference the Video_information to ensure questions are relevant to the video content.
6. Review and refine each question according to the general rules.
"""

FOLLOW_UP_PROMPT = """Generate a professional and detailed follow-up question to verify the Claim, utilizing the provided
information sources:
1. Claim: the statement being investigated.
2. Video_information: details about the video related to the claim.
3. QA_CONTEXTS: previous question-answer pairs serving as reference.

Question generation methods:
Method 1, select from Secondary_Questions:
- Review the provided Secondary_Questions list.
- Choose the most relevant question that addresses current information gaps.
- Ensure the selected question is not a duplicate of any in QA_CONTEXTS.
- The chosen question should provide a fresh perspective on the investigation.
Method 2, generate a new question:
- Analyze Claim, Video_information, and QA_CONTEXTS thoroughly.
- Identify aspects of the Claim that haven't been addressed or need further clarification.
- Formulate a new, targeted question that explores these unexplored angles.
- Ensure the new question is unique and not present in QA_CONTEXTS.

Guidelines for both methods:
- The question must help assess the authenticity of the Claim and Video_information.
- Avoid any duplication with questions in QA_CONTEXTS.
- Provide a fresh perspective that advances the investigation.
- Keep the question specific, relevant, and concise (max 20 words).
- Focus on aspects that are crucial for identifying potential misinformation.

Output a single, well-formulated question that meets all the above criteria.
"""

REJECTED_NOTE = "\nRejected_Questions were already tried and rejected: do not repeat them.\n"

QUESTION_CHECK_PROMPT = """Evaluate if the Generated_Question is useful for determining the authenticity of the Claim and
Video_information to assess if they constitute misinformation. If the question addresses any aspect that helps in
judging the truthfulness of the Claim and Video_information, it is considered useful. Provide your answer as 'yes' if
the question is useful, and 'no' if it is not. Additionally, provide a reason explaining your assessment.
"""

ONLINE_SEARCH_PROMPT = """Determine if the Question requires online search or can be answered by video analysis alone.

Decision criteria:
1. Online search is generally recommended for most questions to provide comprehensive and up-to-date information.
2. If the question specifically asks about details or content exclusively present in the video, online search may
not be needed.
3. For any question that could benefit from additional context, background, or current information, recommend
online search.
4. If in doubt, default to recommending online search to ensure a more thorough investigation.

Examples:
- Question: "In the video, what specific statements does the speaker make about climate change?"
need_online_search: No. reasoning: The question explicitly asks about content in the video, which can be answered
through video analysis alone.
- Question: "How does the claim compare to current scientific consensus?"
need_online_search: Yes. reasoning: This question requires up-to-date scientific information not likely present in
the video, necessitating online search.

reasoning briefly explains the rationale behind the decision to search or not search online.
"""

QUERY_PROMPT = """In order to better answer the question in New_Question, determine what information is required and
design two new queries to search for this information on Google. These two queries should be specifically aimed at
retrieving relevant information from the web to better answer the question. The queries should focus on different
aspects and not be repetitive. The Claim, Video_information and QA_CONTEXTS are just background information, and the
queries should focus on answering the new question. Ensure that the queries are in a format suitable for entering
into a Google search.

Step 1: generate the searching_goal to answer this question: a detailed and specific explanation that clearly
defines the objective the query aims to achieve.
Step 2: generate 1 professional search query for each goal: a concise search query (max 10 words) for one aspect,
suitable for Google Search.
"""

RETRY_QUERIES_NOTE = "\nPrevious_Queries found no useful evidence: design different queries.\n"

WEBSITE_PROMPT = """Based on the provided Claim, Video_information, and QA_CONTEXTS, evaluate the websites listed in
Relate_Website to determine which ones have high credibility in terms of truthfulness and accuracy, and can aid in
detecting fake news. Provide a quality score (website_qualityScore) out of 10 for each website and explain the
reasoning for the score. The evaluation criteria include the website's overall reliability, historical accuracy, and
capability to detect and expose fake news. Combine the evaluations for these aspects to give an overall quality score
for each website, and provide a detailed justification for each score. Rate and justify every website.
"""

RELEVANCE_PROMPT = """Based on the information of each evidence in Evidences, especially the content of website_content,
evaluate the relevance of this evidence to the current question in New_Question (RelevanceScore, 0 to 10 points).
Consider how closely the evidence addresses the specifics of the question, with a strong emphasis on how the evidence
helps in determining whether the Claim and Video_information constitute false news. Evidence that significantly aids
in judging the veracity of the Claim and Video_information should receive higher scores, while less relevant evidence
should receive lower scores. The more the evidence helps in determining the truthfulness of the Claim and
Video_information, the higher the RelevanceScore should be. Give every evidence a RelevanceScore and a Relevance
Justification.
"""

EVIDENCE_CHECK_PROMPT = """Evaluate the provided Evidences to determine their relevance and usefulness in addressing the
New_Question and ultimately assessing the truthfulness of the Claim within the context of the Video_information.
Consider the following:
1. Relevance: Does the evidence directly relate to the New_Question or the Claim?
2. Support or Refutation: Does the evidence support or refute the New_Question or Claim? Both supporting and refuting
evidence can be useful.
3. Context: Does the evidence provide important context or background information?
4. Factual Content: Does the evidence contain factual information that can be used to evaluate the New_Question or
Claim?
5. Source Credibility: If the source of the evidence is mentioned, is it from a reputable or relevant source?

Based on these criteria, determine if the evidence is useful. Even if the evidence contradicts the New_Question or
Claim, it can still be considered useful if it's relevant to the overall assessment.
Output 'yes' if the evidence is useful (relevant and informative) or 'no' if it's not. Provide a detailed reason
explaining your assessment, referencing specific aspects of the evidence that led to your conclusion.
"""

ANSWER_PROMPT = """Based on the evidence extracted, generate an explanatory answer to the question in New_Question that
references the evidence in Good_evidence_information. Add the referenced evidence key after the argument for each
reason, e.g. [Query1_evidence_1]. Evaluate the confidence (0 to 100 percent) of your answer based on the analysis of
the above evaluation of the evidence and the logic of the reasoning process.
"""

VIDEO_QUESTION_PROMPT = """Rewrite the Original_Question as a direct video-specific inquiry.

Rewriting guidelines:
1. Focus exclusively on video content.
2. Begin with 'In the video,' or similar phrases.
3. Use simple, clear language.
4. Limit to 30 words maximum.
5. Ensure the question is answerable from the video alone.
6. Remove references to 'Claim' or external information.

Example transformations:
- Before: "Is the quote attributed to Cher in the Claim accurately represented in the video transcript?"
After: "In the video, what exact statements or quotes, if any, are made by Cher?"
- Before: "Does the video provide any evidence to support or refute the Claim's assertion about climate change?"
After: "What specific information or data does the video present about climate change?"
"""

QA_CHECK_PROMPT = """Based on the QA_CONTEXTS, determine if there is enough information to establish whether the Claim is
true or false. Answer 'yes' if the question-answer pair is valuable for verifying the Claim's accuracy, or 'no' if it
is not valuable. Additionally, provide a detailed and specific reason for your answer.
"""


def _string(maximum):
    return {"type": "string", "minLength": 1, "maxLength": maximum}


def _integer(maximum):
    return {"type": "integer", "minimum": 0, "maximum": maximum}


SUFFICIENCY_SCHEMA = _object({"Judgment": {"enum": ["Yes", "No"]}, "Confidence": _integer(100), "Reason": _string(1000)})
QUESTIONS_SCHEMA = _object({
    "Primary_Question": _string(300),
    "Secondary_Questions": {"type": "array", "items": _string(300), "minItems": 2, "maxItems": 4},
})
QUESTION_SCHEMA = _object({"Question": _string(300)})
USEFUL_SCHEMA = _object({"Useful": {"enum": ["yes", "no"]}, "Reason": _string(1000)})
ONLINE_SEARCH_SCHEMA = _object({"need_online_search": {"enum": ["Yes", "No"]}, "reasoning": _string(600)})
QUERIES_SCHEMA = _object({
    "Queries": {
        "type": "array",
        "items": _object({"searching_goal": _string(400), "query": _string(150)}),
        "minItems": 2,
        "maxItems": 2,
    },
})
ANSWER_SCHEMA = _object({"Answer": _string(1000), "Confidence": _integer(100)})
VIDEO_QUESTION_SCHEMA = _object({"Rewritten_Question": _string(300)})


def _ask(runtime, trace, prompt, data, schema, max_new_tokens):
    trace["llm_calls"] += 1
    return runtime.generate(
        prompt, data, max_new_tokens=max_new_tokens, output_model=schema, external_knowledge=True
    )


def _serper(session, api_key, query):
    return cached("serper10", query, lambda: _serper_top(session, api_key, query))


def _serper_top(session, api_key, query):
    response = request(
        session,
        "POST",
        SERPER_URL,
        provider="serper",
        headers={"X-API-KEY": api_key, "Content-Type": "application/json"},
        json={"q": query, "num": MAX_LINKS},
        timeout=20,
    )
    check_api_key("Serper", "SERPER_API_KEY", response)
    response.raise_for_status()
    return [
        {
            "url": item["link"],
            "title": trim(item.get("title"), 300),
            "snippet": trim(item.get("snippet"), 500),
            "date": item.get("date"),
            "rank": item.get("position") or rank,
        }
        for rank, item in enumerate((response.json().get("organic") or [])[:MAX_LINKS], 1)
        if item.get("link")
    ]


def _fetch_pages(session, urls, fetched, errors):
    missing = {}
    for url in urls:
        key = _url_key(url)
        if key not in fetched:
            missing.setdefault(key, url)
    if not missing:
        return
    with ThreadPoolExecutor(max_workers=len(missing)) as pool:
        futures = {key: pool.submit(inspect_page, session, url) for key, url in missing.items()}
    for key, future in futures.items():
        fetched[key] = None
        try:
            fetched[key] = future.result()
        except ImportError:
            raise
        except Exception as error:
            _error(errors, "retrieval.page", error)


def _bag(text):
    return Counter(re.findall(r"\w\w+", text.casefold()))


def _similarity(left, right):
    norm = math.sqrt(sum(count * count for count in left.values()) * sum(count * count for count in right.values()))
    return sum(count * right[word] for word, count in left.items()) / norm if norm else 0.0


def _window(body, snippet):
    words = body.split()
    if len(words) < 50:
        return None
    if len(words) <= 2 * RELEVANCE_WINDOW:
        return " ".join(words)
    sentences, start = [], 0
    for end, word in enumerate(words, 1):
        if SENTENCE_END.search(word) or end == len(words):
            sentences.append((start, end))
            start = end
    target = _bag(snippet)
    first, last = max(sentences, key=lambda span: _similarity(target, _bag(" ".join(words[span[0]:span[1]]))))
    last = min(last, first + RELEVANCE_WINDOW)
    return " ".join(words[max(0, first - RELEVANCE_WINDOW):last + RELEVANCE_WINDOW])


def _result_date(result, page):
    for text in (result.get("date"), result.get("snippet")):
        match = DATE_TEXT.search(str(text or ""))
        if not match:
            continue
        for pattern in ("%b %d %Y", "%B %d %Y"):
            try:
                return datetime.strptime(" ".join(match.groups()), pattern).date()
            except ValueError:
                pass
    try:
        return date.fromisoformat(str(page.get("published_at") or "")[:10])
    except ValueError:
        return None


def _newness(day, today):
    if day is None:
        return 0
    age = (today - day).days
    return next((10 - index for index, limit in enumerate(NEWNESS_DAYS) if age <= limit), 1)


def _query_results(runtime, trace, session, api_key, base, question, key, query, fetched, errors):
    try:
        results = _serper(session, api_key, query)
    except (ImportError, StopRun):
        raise
    except Exception as error:
        _error(errors, "retrieval.search", error)
        return []
    results = [item for item in results if _allowed_url(item["url"])]
    _fetch_pages(session, [item["url"] for item in results], fetched, errors)
    found = []
    for item in results:
        page = fetched.get(_url_key(item["url"]))
        content = _window(page["body"], item["snippet"]) if page else None
        if content:
            found.append({**item, "query": query, "site": urlsplit(item["url"]).hostname, "content": content, "page": page})
    if not found:
        return []
    sites = list(dict.fromkeys(item["site"] for item in found))
    quality = _ask(
        runtime, trace, WEBSITE_PROMPT, {**base, "Relate_Website": sites},
        _object({site: _object({"website_qualityScore": _integer(10), "justification": _string(300)}) for site in sites}),
        min(4096, 128 + 192 * len(sites)),
    )
    evidences = {
        "evidence" + str(index): {
            "title": item["title"],
            "link": item["url"],
            "displayLink": item["site"],
            "snippet": item["snippet"],
            "website_content": item["content"],
        }
        for index, item in enumerate(found)
    }
    relevance = _ask(
        runtime, trace, RELEVANCE_PROMPT,
        {
            **base,
            "New_Question": {"Question": question},
            "Current Evidence Searching queries on google": {key: query},
            "Evidences": evidences,
        },
        _object({
            name: _object({"RelevanceScore": _integer(10), "Relevance Justification": _string(300)})
            for name in evidences
        }),
        min(4096, 128 + 192 * len(evidences)),
    )
    today = datetime.now(timezone.utc).date()
    for index, item in enumerate(found):
        item["website_quality"] = quality[item["site"]]["website_qualityScore"]
        item["newness"] = _newness(_result_date(item, item["page"]), today)
        item["relevance"] = relevance["evidence" + str(index)]["RelevanceScore"]
        item["score"] = (
            SCORE_WEIGHTS["website_quality"] * item["website_quality"]
            + SCORE_WEIGHTS["newness"] * item["newness"]
            + SCORE_WEIGHTS["relevance"] * item["relevance"]
        )
    found.sort(key=lambda item: item["score"], reverse=True)
    for rank, item in enumerate(found, 1):
        item["key"] = key + "_evidence_" + str(rank)
    return found


def _good_evidence(selected):
    return {
        item["key"]: {"title": item["title"], "link": item["url"], "snippet": item["snippet"], "content": item["content"]}
        for item in selected
    }


def _answer_question(runtime, trace, session, api_key, claim, info, contexts, question, frames, fetched, errors, step):
    step["online_search"] = _ask(
        runtime, trace, ONLINE_SEARCH_PROMPT, {"Claim": claim, "Question": question}, ONLINE_SEARCH_SCHEMA, 768
    )
    if step["online_search"]["need_online_search"] == "No" and frames and runtime.vision:
        rewritten = _ask(
            runtime, trace, VIDEO_QUESTION_PROMPT,
            {"Original_Question": question, "Claim": claim, "Video_information": info},
            VIDEO_QUESTION_SCHEMA, 512,
        )["Rewritten_Question"]
        trace["llm_calls"] += 1
        return {"Question": question, "Rewritten_Question": rewritten, "Answer": runtime.ask_frames(frames, rewritten)}, []
    base = {"Claim": claim, "Video_information": info, "QA_CONTEXTS": contexts}
    data = {**base, "New_Question": {"Question": question}}
    tried, planned, selected = [], [], []
    step["rounds"] = []
    for _ in range(MAX_ATTEMPTS):
        if tried:
            planned = _ask(
                runtime, trace, QUERY_PROMPT + RETRY_QUERIES_NOTE, {**data, "Previous_Queries": tried}, QUERIES_SCHEMA, 768
            )["Queries"]
        else:
            planned = _ask(runtime, trace, QUERY_PROMPT, data, QUERIES_SCHEMA, 768)["Queries"]
        tried += [item["query"] for item in planned]
        results, candidates = [], []
        for number, item in enumerate(planned, 1):
            found = _query_results(
                runtime, trace, session, api_key, base, question, "Query" + str(number), item["query"], fetched, errors
            )
            results += found
            candidates += found[:MAX_EVIDENCES]
        selected, sources = [], set()
        for item in sorted(candidates, key=lambda item: item["score"], reverse=True):
            if item["page"]["source"] not in sources and len(selected) < MAX_EVIDENCES:
                sources.add(item["page"]["source"])
                selected.append(item)
        attempt = {
            "queries": planned,
            "results": [
                {name: item[name] for name in ("key", "url", "site", "website_quality", "newness", "relevance", "score")}
                for item in results
            ],
            "selected": [item["key"] for item in selected],
        }
        step["rounds"].append(attempt)
        if not selected:
            continue
        attempt["evidence_check"] = _ask(
            runtime, trace, EVIDENCE_CHECK_PROMPT, {**data, "Evidences": _good_evidence(selected)}, USEFUL_SCHEMA, 1024
        )
        if attempt["evidence_check"]["Useful"] == "yes":
            break
    answer = _ask(
        runtime, trace, ANSWER_PROMPT,
        {**data, "Queries": planned, "Good_evidence_information": _good_evidence(selected)},
        ANSWER_SCHEMA, 1024,
    )
    return {"Question": question, "Answer": answer["Answer"], "Confidence": answer["Confidence"]}, selected


def _new_question(runtime, trace, prompt, schema, data, rejected, step):
    for attempt in range(MAX_ATTEMPTS):
        if rejected:
            generated = _ask(runtime, trace, prompt + REJECTED_NOTE, {**data, "Rejected_Questions": rejected}, schema, 1024)
        else:
            generated = _ask(runtime, trace, prompt, data, schema, 1024)
        question = generated["Primary_Question"] if "Primary_Question" in generated else generated["Question"]
        check = _ask(
            runtime, trace, QUESTION_CHECK_PROMPT,
            {"Claim": data["Claim"], "Video_information": data["Video_information"], "Generated_Question": question},
            USEFUL_SCHEMA, 1024,
        )
        step.setdefault("question_checks", []).append({"question": question, **check})
        if check["Useful"] == "yes" or attempt == MAX_ATTEMPTS - 1:
            return question, generated.get("Secondary_Questions")
        rejected.append(question)


def _add_page(store, page, text):
    observation = text
    for label, field in (
        ("Page author", "author"),
        ("Site name", "site_name"),
        ("Publication date (not capture date)", "published_at"),
    ):
        if page.get(field):
            observation += "\n" + label + ": " + str(page[field])
    return store.add(
        "retrieved_page",
        page["source"],
        observation,
        method="http",
        published_at=page["published_at"],
        verified=True,
        title=page["title"],
        final_url=page["final_url"],
        canonical_url=page["canonical_url"],
        author=page.get("author"),
        site_name=page.get("site_name"),
    )


def _add_answer(store, qa, selected, archive_urls, number):
    evidence_ids = {}
    for item in selected:
        page = item["page"]
        evidence_ids[item["key"]] = _add_page(store, page, item["content"])
        observation = _clean(item["title"] + " " + item["snippet"], 1000)
        if observation:
            store.add(
                "search_candidate",
                page["source"],
                observation,
                method="serper",
                verified=False,
                query=item["query"],
                rank=item["rank"],
                canonical_url=page["canonical_url"],
            )
        if page["source"] not in archive_urls and not page.get("published_at"):
            archive_urls.append(page["source"])
    store.add(
        "question_answer",
        "retrieval:question_" + str(number),
        json.dumps(qa, ensure_ascii=False),
        method="llm",
        verified=False,
        evidence_ids=evidence_ids,
    )


def _investigate(runtime, payload, media, store, errors, session, api_key, archive_urls):
    claim = payload["claim"]
    info = _video_context(store, payload, media.get("analysis"))
    frames = media.get("frames") or []
    trace = {"llm_calls": 0, "cycles": []}
    contexts, rejected, secondary, fetched = [], [], [], {}
    for cycle in range(MAX_CYCLES):
        entry = {"attempts": []}
        trace["cycles"].append(entry)
        try:
            entry["claim_verifier"] = _ask(
                runtime, trace, CLAIM_VERIFIER_PROMPT,
                {"Claim": claim, "Video_information": info, "QA_CONTEXTS": contexts},
                SUFFICIENCY_SCHEMA, 1024,
            )
        except (ImportError, StopRun):
            raise
        except Exception as error:
            _error(errors, "retrieval.claim_verifier", error)
        else:
            check = entry["claim_verifier"]
            if check["Judgment"] == "Yes" and check["Confidence"] >= CONFIDENCE_THRESHOLD:
                break
        for _ in range(MAX_ATTEMPTS):
            step = {}
            entry["attempts"].append(step)
            question = None
            try:
                if cycle == 0:
                    question, secondary = _new_question(
                        runtime, trace, INITIAL_QUESTION_PROMPT, QUESTIONS_SCHEMA,
                        {"Claim": claim, "Video_information": info}, rejected, step,
                    )
                else:
                    question, _ = _new_question(
                        runtime, trace, FOLLOW_UP_PROMPT, QUESTION_SCHEMA,
                        {"Claim": claim, "Video_information": info, "QA_CONTEXTS": contexts,
                         "Secondary_Questions": secondary},
                        rejected, step,
                    )
                step["question"] = question
                qa, selected = _answer_question(
                    runtime, trace, session, api_key, claim, info, contexts, question, frames, fetched, errors, step
                )
                step["qa"] = qa
                step["qa_check"] = _ask(
                    runtime, trace, QA_CHECK_PROMPT,
                    {"Claim": claim, "Video_information": info, "QA_CONTEXTS": [qa]},
                    USEFUL_SCHEMA, 1024,
                )
            except (ImportError, StopRun):
                raise
            except Exception as error:
                _error(errors, "retrieval.question", error)
                if question and question not in rejected:
                    rejected.append(question)
                continue
            if step["qa_check"]["Useful"] == "yes":
                contexts.append(qa)
                _add_answer(store, qa, selected, archive_urls, len(contexts))
                break
            if question not in rejected:
                rejected.append(question)
    trace["qa_contexts"] = contexts
    return trace


def collect_evidence(payload, components, media, store, errors, work_dir, runtime):
    from dotenv import load_dotenv

    load_dotenv()
    serper_key = os.environ.get("SERPER_API_KEY")
    if not serper_key:
        raise RuntimeError("No text-search API key: set SERPER_API_KEY")
    vision_key = os.environ.get("GOOGLE_CLOUD_VISION_API_KEY")
    session = requests.Session()
    session.headers["User-Agent"] = "eTRUE-verification/1.0"
    pages = {}
    inspected = set()
    attempts = {"metadata": 0, "image": 0}
    limits = {"metadata": 4, "image": 4}
    archive_urls = []
    thumbnail = None
    trace = None

    def page_for(url, *, purpose):
        if not _allowed_url(url):
            return None
        key = _url_key(url)
        if key in inspected:
            return pages.get(key)
        if attempts[purpose] >= limits[purpose]:
            return None
        inspected.add(key)
        attempts[purpose] += 1
        try:
            page = inspect_page(session, url, require_body=False)
        except ImportError:
            raise
        except Exception as error:
            _error(errors, "retrieval.page", error)
            return None
        if not page:
            return None
        pages[key] = page
        source = page["source"]
        if page["body"]:
            if source not in archive_urls and not page.get("published_at"):
                archive_urls.append(source)
            _add_page(store, page, page["body"])
        return page

    try:
        post_url = payload.get("post_url")
        if post_url and _allowed_url(post_url):
            archive_urls.insert(0, post_url)
            page_for(post_url, purpose="metadata")
            found = _platform_metadata(post_url, session, errors)
            if found:
                metadata, field_sources, thumbnail_url = found
                if thumbnail_url and _allowed_url(thumbnail_url):
                    try:
                        thumbnail = save_thumbnail(thumbnail_url, session, Path(work_dir))
                    except ImportError:
                        raise
                    except Exception as error:
                        _error(errors, "retrieval.thumbnail", error)
                store.add(
                    "platform_metadata",
                    post_url,
                    json.dumps(metadata, ensure_ascii=False),
                    method="platform_metadata",
                    verified=True,
                    metadata=metadata,
                    field_sources=field_sources,
                    requested_url=post_url,
                )

        trace = _investigate(runtime, payload, media, store, errors, session, serper_key, archive_urls)

        images = [thumbnail] if thumbnail else []
        images += select_keyframes([Path(frame) for frame in media.get("frames") or []], 3 - len(images))
        if vision_key and images:
            try:
                image_search = google_image_matches(session, vision_key, images)
                for message in image_search.get("errors") or []:
                    _error(errors, "retrieval.image", message)
                for item in image_search.get("pages") or []:
                    page = page_for(item.get("url"), purpose="image")
                    if page:
                        store.add(
                            "image_candidate",
                            page["source"],
                            _clean(item.get("title"), 1000)
                            or "Page containing an image similar to a supplied keyframe.",
                            method="google_vision",
                            verified=False,
                            matched_frames=item.get("matched_frames") or [],
                            match_types=item.get("match_types") or [],
                            match_count=item.get("match_count"),
                            image_urls=[
                                url
                                for url in item.get("image_urls") or []
                                if _allowed_url(url)
                            ],
                        )
            except ImportError:
                raise
            except Exception as error:
                _error(errors, "retrieval.image", error)
        elif not vision_key:
            _error(
                errors,
                "retrieval.image",
                "GOOGLE_CLOUD_VISION_API_KEY is not set; reverse image retrieval skipped",
            )

        for url in archive_urls[:5]:
            try:
                archive = wayback_earliest(url, session)
                if archive and _allowed_url(archive.get("url")):
                    store.add(
                        "archive_record",
                        archive["snapshot_url"],
                        "Earliest successful Wayback snapshot of "
                        + archive["url"]
                        + " was recorded on "
                        + archive["date"]
                        + "; this is an online availability date, not a capture date.",
                        method="wayback",
                        verified=True,
                        archive=archive,
                        requested_url=url,
                    )
            except ImportError:
                raise
            except Exception as error:
                _error(errors, "retrieval.archive", error)

        try:
            _geocode_places(components, media, store, errors, session)
        except ImportError:
            raise
        except Exception as error:
            _error(errors, "retrieval.geocode", error)
    finally:
        session.close()
    return trace


@lru_cache(maxsize=1)
def _place_recognizer():
    return load_recognizer()


def _geocode_places(components, media, store, errors, session):
    analysis = media.get("analysis") or {}
    vision_places = [*(analysis.get("candidate_locations") or []), *(analysis.get("landmarks") or [])]
    sources = [
        {"category": "claim", "text": c.get("location") or c["text"], "source": c["id"],
         "known": (), "support_group": "claim"}
        for c in components
    ] + [
        {"category": "vision", "text": "\n".join(str(line) for line in analysis.get("ocr_text") or []),
         "source": "keyframe_analysis", "known": [str(place) for place in vision_places], "support_group": "vision"},
    ] + [
        {"category": "retrieved_page", "text": e["observation"], "source": e["id"],
         "known": (), "support_group": e["id"]}
        for e in store.items if e["type"] == "retrieved_page"
    ]
    candidates = extract_candidates(sources, _place_recognizer())
    claimed = [c for c in candidates if "claim" in c["sources"]]
    if not claimed:
        return
    selected = (claimed + [c for c in candidates if "claim" not in c["sources"]])[:MAX_GEOCODED_PLACES]
    claimed_names = [c["name"] for c in claimed]
    rows = {}
    for candidate in selected:
        result = geocode(candidate["name"], session, context=claimed_names)
        if result.get("error"):
            _error(errors, "retrieval.geocode", result["error"])
        rows[candidate["name"]] = result.get("result")
    for candidate in selected:
        row = rows[candidate["name"]]
        if not row:
            continue
        address = row.get("address") or {}
        observation = {
            "place": candidate["name"],
            "named_in": candidate["sources"],
            "named_as_event_place_in": candidate["event_sources"],
            "geocoded_as": row.get("display_name"),
            "place_type": row.get("addresstype") or row.get("type"),
            **{key: address[key] for key in ("city", "county", "state", "country", "country_code") if address.get(key)},
            "latitude": row.get("lat"),
            "longitude": row.get("lon"),
        }
        if "claim" not in candidate["sources"]:
            observation["relation_to_claimed_place"] = {
                name: {"unknown": "no mismatch found"}.get(relation, relation)
                for name in claimed_names
                if rows.get(name)
                and (relation := classify_location_mismatch(name, candidate["name"], rows[name], row))
            }
        store.add(
            "geocoder_result",
            "https://nominatim.openstreetmap.org/search?q=" + quote(candidate["name"]),
            json.dumps(observation, ensure_ascii=False),
            method="nominatim",
            verified=True,
            query=candidate["name"],
        )
