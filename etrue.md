# Pillar 1: Provenance

**Goal.** Determine whether the video is original, reused, reposted, manipulated, cropped, or presented outside its original context.

## Questions

- **Q1.** Was the same or near-duplicate video, keyframe, audio segment, or transcript phrase available online before the claimed context?
- **Q2.** What is the earliest known online version of the video or visually matching keyframe sequence?
- **Q3.** Is the video an original upload, repost, edited excerpt, cropped version, compilation, or screen recording?
- **Q4.** Did earlier versions of the video have a different title, caption, description, or event context?
- **Q5.** Does the provenance evidence contradict the claim's asserted event, date, location, source, or framing?

## Required Fields and Tools

| **Required field** | **Retrieval tool(s)** | **Tool input and output** |
| --- | --- | --- |
| `provenance_status` | Rule over reverse-image matches, exact-phrase matches, and their dates; LLM extractor | Input: dated matches, fact-check article, and retrieved evidence. Output: original, earlier version found, repost, or unknown. |
| `earliest_known_url` | Reverse image search (RIS), exact-phrase text search, `Wayback Machine CDX API` | Input: thumbnail, sampled keyframes, quoted phrases, and the video URL. Output: earliest matching page or platform URL; the video URL when no earlier copy is found. |
| `earliest_known_date` | `Wayback Machine CDX API`, page-metadata scraper, platform-metadata scraper | Input: candidate duplicate URL. Output: first archived date, publication date, or upload date. |
| `near_duplicate_matches` | Reverse image search (full or partial image match) and exact transcript/caption phrase search | Input: thumbnail, sampled keyframes and quoted phrases. Output: matching web pages with match type and date. Copies among the TRUE records themselves (CLIP) are not used. |
| `previous_context_summary` | Page metadata (JSON-LD, `BeautifulSoup`) of the earliest matching page; LLM summarizer when there is no such page | Input: earliest matching page, or the fact-check article and retrieved evidence. Output: title and description of that page, or a concise summary of the original context. |
| `provenance_mismatch` | LLM extractor | Input: claim and provenance evidence. Output: Boolean mismatch label; null when there is no previous context summary. |

## Workflow

1. **Input.** Video URL, post thumbnail, TRUE keyframes, title, description, transcript, claim text, and metadata.
2. **Image and phrase selection.** Take the post thumbnail and evenly spaced TRUE keyframes, three images at most, thumbnail first. Quote the first 18 words of the transcript, the caption, and the claim as search phrases; account names are used only when fewer than three phrases remain (three queries at most).
3. **Reverse visual search.** Send the images to Google Cloud Vision Web Detection and keep the pages that hold a full or partial match of one of them.
4. **Transcript and text search.** Run the quoted phrases through a web search API (Serper). A result counts as a copy only when its title, description, or excerpt contains the exact transcript or caption phrase.
5. **Archive and date checking.** Date each candidate page (every image match and the first five text results) by its stated publication date, or else by its first Wayback capture. The video URL itself is also looked up in Wayback.
6. **Earliest copy.** Merge the matches by URL, sort them by date, and compare the earliest dated match with the video's upload date. Home pages and Wikipedia articles are not taken as copies.
7. **Context comparison.** When the earliest copy predates the upload, label the record "earlier version found" and keep that page's title and description as the previous context. A Wayback capture of the video's own URL dates the video but is not an earlier version. An LLM then reads the fact-check article and the retrieved evidence to fill the remaining provenance fields.
8. **Output.** Fill data fields.

# Pillar 2: Source

**Goal.** Identify who originally created, captured, published, or broadcast the video, while distinguishing the original source from the current uploader.

## Questions

- **Q1.** Who uploaded the video or the version used in the fact-check article?
- **Q2.** Is the uploader also the original creator, publisher, broadcaster, or eyewitness source?
- **Q3.** Who is the earliest or most authoritative source associated with the video?
- **Q4.** What type of source is it: eyewitness, news outlet, news agency, official account, political actor, activist group, entertainment source, satire source, or unknown?
- **Q5.** Does the source evidence support or contradict the claim's attribution of the video?

## Required Fields and Tools

| **Required field** | **Retrieval tool(s)** | **Tool input and output** |
| --- | --- | --- |
| `uploader_name` | `yt-dlp`, page HTML metadata, video URL pattern | Input: `video_url`. Output: uploader, channel, account, or page name. |
| `uploader_profile` | `yt-dlp`, metadata | Input: `video_url`. Output: public channel or profile URL. |
| `original_source_name` | Scraper, metadata, source extractor | Input: `earliest_known_url` and duplicate pages. Output: original creator, outlet, agency, or account. |
| `source_type` | LLM classifier, known news-outlet list, satire-term rule | Input: source name, known outlets, and evidence around the source name. Output: source category. |
| `source_is_uploader` | Rule-based entity matcher | Input: current uploader and original source. Output: Boolean value. |
| `source_mismatch` | LLM extractor | Input: claim attribution and original-source fields. Output: Boolean mismatch label; null when there is no original source. |

## Workflow

1. **Input.** Use the video URL, uploader metadata, earliest known URL, duplicate pages, captions, and retrieved provenance evidence.
2. **Current-uploader extraction.** Retrieve the uploader name and public profile URL from `yt-dlp` or the page's HTML metadata. When both are missing, read the account from the video URL path.
3. **Earliest-source inspection.** Take the author or site name of the earliest known copy. Without one, an LLM names the original source from the fact-check article and the retrieved evidence, and the name must appear in that evidence. A video hosted on a known news site takes that outlet as its source.
4. **Source normalization.** Normalize source names across pages by resolving aliases, channel names, outlet names, and account handles.
5. **Uploader–source comparison.** Compare the current uploader with the earliest or most authoritative source to decide whether the uploader is also the original source.
6. **Claim-attribution comparison.** An LLM compares the claim's attribution with the recovered original source and decides whether there is a source mismatch.
7. **Output.** Fill data fields.

# Pillar 3: Date

**Goal.** Establish when the video was captured, when the depicted event occurred, and whether that date matches the claim. The upload date should not be treated as the capture date by default.

## Questions

- **Q1.** What date or time period does the claim explicitly or implicitly assert?
- **Q2.** What is the upload or publication date of the video version?
- **Q3.** What is the earliest known online date of the same or near-duplicate video?
- **Q4.** What is the most plausible capture date or event date supported by evidence?
- **Q5.** Does the estimated capture or event date match the claimed date?

## Required Fields and Tools

| **Required field** | **Retrieval tool(s)** | **Tool input and output** |
| --- | --- | --- |
| `claimed_date` | LLM extractor | Input: `claim`, headline, description, transcript, and article content. Output: normalized claimed date or date range. |
| `video_upload_date` | `video_date`, `yt-dlp`, metadata | Input: JSON and video URL. Output: platform upload or publication date. |
| `earliest_online_date` | `Wayback Machine CDX API`, publication or archive date of earlier copies | Input: video URL and URLs of earlier copies. Output: earliest archived date of the video URL or publication date of an earlier copy; null when neither is found (the video's own upload date does not count). |
| `estimated_date` | LLM extractor, upload-date rule | Input: fact-check article, transcript, keyframe analysis, title, description, and pages found by provenance search. Output: date or date range, kept only when it appears in evidence other than the claim and is no more than 30 days after the upload date. |
| `capture_date_granularity` | Date normalizer | Input: estimated date. Output: day, month, year, range, or unknown. |
| `date_mismatch_type` | Rule-based comparator | Input: claimed date and estimated capture or event date. Output: same, older video, newer video, wrong event date, or unknown. |

## Workflow

1. **Claim-date extraction.** An LLM extracts the explicit or implicit date that the claim asserts. The date is kept only when it appears in the supplied evidence.
2. **Upload-date extraction.** Retrieve the platform upload date from the dataset metadata, platform page, or video-metadata extraction tool.
3. **Earliest-online-date retrieval.** Take the first Wayback capture of the video URL or the date of the earliest copy found by provenance, whichever is earlier. The video's own upload date does not count.
4. **Event-date evidence.** Collect date clues from the fact-check article, the transcript, the keyframe analysis, the title and description, and the pages found by provenance search. No separate event search is run.
5. **Capture-date estimation.** An LLM estimates the capture or event date from that evidence. The estimate is kept only when the date appears in evidence other than the claim and falls no more than 30 days after the upload date.
6. **Date normalization.** Normalize the estimated date into day-level, month-level, year-level, range-level, or unknown granularity.
7. **Temporal mismatch detection.** Compare the claimed and estimated dates as time intervals: overlapping intervals are "same", an earlier estimate is "older video", and a later one is "newer video". "Wrong event date" is kept only when the LLM gives it.
8. **Output.** Fill data fields.

# Pillar 4: Location

**Goal.** Determine where the video was captured or where the depicted event occurred, then compare that verified location with the claimed location.

## Questions

- **Q1.** What location does the claim explicitly or implicitly assert?
- **Q2.** What candidate locations are mentioned in the transcript, title, description, captions, or retrieved pages?
- **Q3.** What visual clues are visible in keyframes, such as landmarks, road signs, shop names, terrain, language, license plates, uniforms, or weather?
- **Q4.** What is the most specific verified location supported by map, visual, textual, or external evidence?
- **Q5.** Does the verified location match the claimed location at the venue, city, region, or country level?

## Required Fields and Tools

| **Required field** | **Retrieval tool(s)** | **Tool input and output** |
| --- | --- | --- |
| `claimed_location` | Location NER, LLM extractor, geocoder | Input: claim, title, description, transcript, and article text. Output: claimed place name and normalized location. |
| `candidate_locations` | NER (`dslim/distilbert-NER`), MLLM keyframe analysis | Input: claim, title, description, transcript, fact-check article, retrieved pages, and keyframes. Output: list of candidate places. |
| `visual_location_clues` | MLLM keyframe analysis | Input: four keyframes. Output: visible text (OCR), landmarks, signs and logos, languages, and terrain and weather clues, three items at most each. |
| `verified_location` | LLM extractor, fact-check phrase rules (e.g. "actually filmed in X"), NER agreement across sources, `Nominatim` check | Input: candidate places, fact-check article, and retrieved evidence. Output: verified place name; a place that Nominatim resolves only below city level is dropped. |
| `verified_coordinates` | `Nominatim` | Input: verified location. Output: latitude and longitude. |
| `location_mismatch_type` | Spatial comparator and administrative-hierarchy matcher | Input: claimed and verified locations. Output: same, different city, different region, different country, or unknown. |

## Workflow

1. **Claim-location extraction.** An LLM extracts the place that the claim asserts; the name is kept only when it appears in the supplied evidence. A fact-check phrase such as "in X, not Y" overrides it. When neither gives a place, the single NER location that the claim gives as the event location fills it.
2. **Candidate-location generation.** Run NER (`dslim/distilbert-NER`) over the claim, title, description, transcript, fact-check article, and retrieved pages, and add the places named by the keyframe analysis. Keep names that look like places: capitalized, short, and not a street, building, or similar site.
3. **Visual-clue extraction.** An MLLM reads four keyframes and lists visible text (OCR), landmarks, signs and logos, languages, and terrain and weather, three items at most each. A place it names becomes a candidate only when the name appears in what it saw.
4. **Location selection.** Take the verified location from an LLM reading of the evidence (the name must appear in evidence other than the claim), or from a fact-check phrase such as "actually filmed in X". Otherwise take the one NER candidate that the most independent sources, at least two and not counting the claim, give as the event location.
5. **Geocoding.** Geocode the verified and claimed locations with Nominatim, keeping city-, county-, region-, state-, or country-level results. A verified location that Nominatim finds only below that level is dropped.
6. **Spatial mismatch detection.** Compare the Nominatim addresses of the claimed and verified locations at country, region or state, and city level; the first level that differs gives the mismatch type.
7. **Output.** Fill data fields.

# Pillar 5: Motivation

**Goal.** Infer the original purpose or framing of the video and determine whether the current claim reframes that purpose.

## Questions

- **Q1.** What purpose or framing does the claim assign to the video?
- **Q2.** What was the likely original purpose of the video according to the earliest caption, description, source, or event context?
- **Q3.** Was the video originally news / factual footage (news report, eyewitness, official record, archive), campaign / activism, entertainment / commercial, satire, or unknown?
- **Q4.** Has the video been reframed by a new caption, claim, edited excerpt, or misleading context?
- **Q5.** Does the motivation or framing mismatch help explain the verification label?

## Required Fields and Tools

| **Required field** | **Retrieval tool(s)** | **Tool input and output** |
| --- | --- | --- |
| `claimed_framing` | Copied from the claim | Input: claim. Output: the claim text, which states what the video is said to show or prove. |
| `original_caption` | `yt-dlp`, metadata, scraper | Input: earliest known URL. Output: original caption or title. |
| `original_description` | `yt-dlp`, metadata, scraper | Input: earliest known page or video page. Output: original description or surrounding page text. |
| `original_context_category` | LLM classifier | Input: original caption, description, source type, and event context. Output: news / factual, campaign / activism, entertainment / commercial, satire, or unknown. |
| `context_mismatch_type` | LLM-as-a-judge | Input: claimed framing and original context category. Output: honest, satire transformed as real, entertainment transformed as news, old news transformed as current, political reframing, or unknown. |

## Workflow

1. **Claimed framing.** Use the claim text as the claimed framing.
2. **Original-caption retrieval.** Take the original caption and description from the earliest known copy, or else from the video page (platform metadata, then the TRUE record).
3. **Source-context analysis.** Use the source type, source profile, page context, and event context to infer why the video was originally produced or published.
4. **Context-category classification.** An LLM classifies the original context as news / factual (news report, eyewitness, official record, archive), campaign / activism, entertainment / commercial, satire, or unknown. Without a valid answer, a known news outlet as original source gives "news / factual" and a satire source gives "satire".
5. **Reframing detection.** Compare the claimed framing with the original caption, description, source type, and context category to determine whether the video has been reframed.
6. **Motivation-mismatch classification.** An LLM picks the mismatch type, and rules drop labels that the other fields do not support: "satire transformed as real" needs the category satire, "entertainment transformed as news" needs entertainment / commercial, "old news transformed as current" needs an estimated date before the claimed date, and "honest" needs the claim to share at least a quarter of its words with the original caption or description.
7. **Output.** Fill data fields.
