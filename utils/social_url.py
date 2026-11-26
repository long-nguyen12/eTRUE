import re
from functools import lru_cache
from urllib.parse import parse_qs, unquote, urlparse

from utils.cache import cached
from utils.http import thread_session

FACEBOOK_HOSTS = {"facebook.com", "m.facebook.com", "web.facebook.com", "fb.watch"}
X_HOSTS = {"twitter.com", "x.com", "mobile.twitter.com", "mobile.x.com"}
YOUTUBE_HOSTS = {"youtube.com", "m.youtube.com", "youtu.be"}
INSTAGRAM_HOSTS = {"instagram.com", "m.instagram.com"}


def normalize_social_url(url: str, resolve_redirects: bool = True) -> str:
    # The canonical post URL on supported platforms; any other URL is only cleaned.
    url = str(url or "").strip().strip("'\"").replace(r"\&", "&").replace("&amp;", "&")
    parsed = urlparse(url)
    host = parsed.netloc.lower().removeprefix("www.")
    path, params = parsed.path, parse_qs(parsed.query)

    def resolved():
        # A short link is followed once; its target is normalized without further redirects.
        target = _resolve_redirect(url) if resolve_redirects else None
        return normalize_social_url(target, resolve_redirects=False) if target and target != url else url

    if host in FACEBOOK_HOSTS:
        if "/plugins/video.php" in path and params.get("href"):
            return normalize_social_url(unquote(params["href"][0]), resolve_redirects)
        videos = re.findall(r"/(\d+)(?:/|$)", path) if "/videos/" in path else []
        reel = re.search(r"/reel/(\d+)", path)
        if path.rstrip("/") == "/watch" and params.get("v"):
            return f"https://www.facebook.com/watch/?v={params['v'][0]}"
        if videos:
            return f"https://www.facebook.com/watch/?v={videos[-1]}"
        if reel:
            return f"https://www.facebook.com/reel/{reel.group(1)}/"
        if host == "fb.watch" or "/share/v/" in path or "/share/r/" in path:
            return resolved()
        return f"https://www.facebook.com{path}"
    if host in X_HOSTS:
        status = re.search(r"/status(?:es)?/(\d+)", path)
        return f"https://x.com/i/web/status/{status.group(1)}" if status else url
    if host == "t.co":
        return resolved()
    if host in YOUTUBE_HOSTS:
        if host == "youtu.be":
            video_id = path.strip("/").split("/")[0]
        elif path == "/watch":
            video_id = (params.get("v") or [None])[0]
        else:
            match = re.match(r"/(?:embed|shorts)/([^/?]+)", path)
            video_id = match.group(1) if match else None
        return f"https://www.youtube.com/watch?v={video_id}" if video_id else url
    if "tiktokcdn.com" in host:
        return url  # an expiring media URL, not a post
    if host.endswith("tiktok.com"):
        video = re.search(r"/@([^/]+)/video/(\d+)", path)
        embed = re.match(r"/embed/(\d+)", path)
        if video:
            return f"https://www.tiktok.com/@{video.group(1)}/video/{video.group(2)}"
        return f"https://www.tiktok.com/embed/{embed.group(1)}" if embed else url
    if host in INSTAGRAM_HOSTS:
        match = re.search(r"/(p|reel|tv)/([^/?#]+)", path)
        return f"https://www.instagram.com/{match.group(1)}/{match.group(2)}/" if match else url
    if host.endswith("reddit.com") or host == "redd.it":
        return f"https://www.reddit.com{path}"
    return url


BROWSER_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/130.0 Safari/537.36"
)


@lru_cache(maxsize=4096)
def _resolve_redirect(url: str) -> str | None:
    import requests

    def resolve():
        session = thread_session(BROWSER_USER_AGENT)
        response = session.get(url, allow_redirects=True, timeout=10, stream=True)
        response.close()
        return response.url

    try:
        return cached("redirect", url, resolve)
    except requests.RequestException:
        return None
