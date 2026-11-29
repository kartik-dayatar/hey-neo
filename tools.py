from langchain_ollama import ChatOllama




import requests
from tavily import TavilyClient
from bs4 import BeautifulSoup

from retrival import bm25_search, similarity_search, package_search, article_search

import os
import re
import sys
import shlex
import platform
import subprocess
from datetime import datetime
from dotenv import load_dotenv


load_dotenv()

TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")
from langchain.tools import tool


def rewrite_query(query:str):

    llm = ChatOllama(model="qwen2.5:1.5b", temperature=0.2)
    system_prompt="""
    You are a query rewriting engine for a local AI assistant.
    Your goal is to transform the user's query into a clear, concise, and optimized version.
    The rewritten query should:
    - expain problem and mentain all relavent details
    - not contain any question marks
    - be suitable for a search engine
    - preserve the original intent and keywords
    - make sure to mentain user perspective not your's eg: he ask for "my" system so answer should be about user system not about my system
    - don't generate any extra lines just give the rewritten query
    - don't use "you" perspective use "my" perspective
    - if input is in different language then convert it to english and give responce in english
    
    Input Query: '{query}'.
    """

    prompt=system_prompt.format(query=query)
    try:
        response= llm.invoke(prompt)
        return response.content
    except Exception as e:
        print(e)
        return query

@tool
def web_search_tool(query:str):
    """
    this tool will be used to search the web for missing/latest information if it is not present in context.
    """

    content = []
    client = TavilyClient(TAVILY_API_KEY)
    response = client.search(
        query=query,
        search_depth="basic",
        max_results=3,
        include_images=False
    )

    for result in response['results']:
        content.append(f"Title: {result['title']}\nURL: {result['url']}\nContent: {result['content']}")

    return "\n\n".join(content)
     

@tool
def bm25_search_tool(query:str):
    """
    this tools is used to retrive any information regarding any perticular package,library or path 
    use this tools if needed to retrive or check any specific detail from local context.
    this tool should only be used on exact package/path/library search query not for general search query
    """

    return bm25_search(query)

@tool
def similarity_search_tool(query:str):
    """
    this tool is used to retrive information regarding system information
    use this tool if needed to retrive any general information from local context.
    """
    return similarity_search(query)

@tool
def package_search_tool(query:str):
    """
    this tool is only and only be used to retrive information regarding installed packages
    """
    return package_search(query)


@tool
def article_search_tool(query: str):
    """
    Search locally ingested web articles, tutorials, and technical guides stored in the Qdrant vector database.
    Use this BEFORE web_search_tool when the user asks about topics, tutorials, commands, or documentation
    that may have been saved into the local article knowledge base (e.g., Linux tutorials, guides, reference articles).
    """
    return article_search(query)


# =====================================================================
#  DEEP WEB SEARCH  (Tavily + BeautifulSoup scraping)
# =====================================================================

_SCRAPE_TIMEOUT  = 15          # seconds per HTTP request
_MAX_SCRAPE_CHARS = 4000       # max chars per scraped article
_MAX_TOTAL_CHARS  = 10000      # total output cap sent back to the LLM
_SCRAPE_HEADERS   = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/131.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml",
    "Accept-Language": "en-US,en;q=0.9",
}

# Skip URLs that are unlikely to have scrape-worthy article content
_SKIP_DOMAINS = {
    "youtube.com", "youtu.be", "twitter.com", "x.com",
    "reddit.com", "instagram.com", "facebook.com", "tiktok.com",
    "linkedin.com", "pinterest.com",
}


def _should_skip_url(url: str) -> bool:
    """Return True if the URL is from a domain we can't usefully scrape."""
    try:
        from urllib.parse import urlparse
        host = urlparse(url).hostname or ""
        host = host.lower().removeprefix("www.")
        return host in _SKIP_DOMAINS
    except Exception:
        return False


def _scrape_article(url: str) -> str:
    """Fetch a URL and extract the main text content with BeautifulSoup.

    Returns a cleaned plain-text string, truncated to _MAX_SCRAPE_CHARS.
    On any failure returns an empty string (never raises).
    """
    try:
        resp = requests.get(
            url,
            headers=_SCRAPE_HEADERS,
            timeout=_SCRAPE_TIMEOUT,
            allow_redirects=True,
        )
        resp.raise_for_status()

        # Only parse HTML responses
        content_type = resp.headers.get("Content-Type", "")
        if "html" not in content_type.lower():
            return ""

        soup = BeautifulSoup(resp.text, "lxml")

        # Remove noise elements
        for tag in soup.find_all(["script", "style", "nav", "footer",
                                   "header", "aside", "iframe", "noscript",
                                   "form", "button", "svg"]):
            tag.decompose()

        # Try to find the main article body first
        article = (
            soup.find("article")
            or soup.find("main")
            or soup.find("div", {"role": "main"})
            or soup.find("div", class_=re.compile(r"(article|post|content|entry)", re.I))
        )

        target = article if article else soup.body
        if not target:
            return ""

        # Extract text, collapse whitespace
        lines = []
        for element in target.find_all(["p", "h1", "h2", "h3", "h4", "li", "pre", "code", "blockquote", "td"]):
            text = element.get_text(separator=" ", strip=True)
            if text and len(text) > 15:  # skip tiny fragments
                # Prefix headings for structure
                if element.name in ("h1", "h2", "h3", "h4"):
                    text = f"## {text}"
                elif element.name == "li":
                    text = f"- {text}"
                lines.append(text)

        full_text = "\n".join(lines)
        return full_text[:_MAX_SCRAPE_CHARS] if full_text else ""

    except Exception:
        return ""


@tool
def deep_web_search(query: str) -> str:
    """
    Perform an in-depth web research by searching the web with Tavily and then
    scraping the full article content from the top results using BeautifulSoup.

    Use this tool ONLY when the user needs a thorough, detailed explanation of a
    topic — tutorials, how-to guides, in-depth technical explanations, or when
    the basic web_search_tool returned insufficient or shallow results.

    Do NOT use this for quick factual lookups (use web_search_tool instead).
    This tool is slower because it fetches and parses full web pages.
    """
    # Step 1: Use Tavily to discover relevant URLs
    client = TavilyClient(TAVILY_API_KEY)
    try:
        search_response = client.search(
            query=query,
            search_depth="advanced",
            max_results=5,
            include_images=False,
        )
    except Exception as e:
        return f"ERROR: Tavily search failed: {e}"

    results = search_response.get("results", [])
    if not results:
        return "No results found for this query."

    # Step 2: Scrape full content from each URL
    output_parts = []
    total_chars = 0

    for result in results:
        url   = result.get("url", "")
        title = result.get("title", "Untitled")

        # Use Tavily snippet as fallback if scraping fails or is skipped
        tavily_snippet = result.get("content", "")

        if _should_skip_url(url):
            # For social media / video sites, just use the Tavily snippet
            if tavily_snippet:
                section = f"### {title}\nSource: {url}\n\n{tavily_snippet}"
                output_parts.append(section)
                total_chars += len(section)
            continue

        # Attempt full scrape
        scraped = _scrape_article(url)

        if scraped and len(scraped) > len(tavily_snippet):
            # Scraped content is richer — use it
            section = f"### {title}\nSource: {url}\n\n{scraped}"
        elif tavily_snippet:
            # Scraping failed or returned less — fall back to Tavily snippet
            section = f"### {title}\nSource: {url}\n\n{tavily_snippet}"
        else:
            continue

        output_parts.append(section)
        total_chars += len(section)

        # Stop if we've accumulated enough content
        if total_chars >= _MAX_TOTAL_CHARS:
            break

    if not output_parts:
        return "Could not retrieve any article content for this query."

    final = "\n\n---\n\n".join(output_parts)

    # Truncate if somehow over the limit
    if len(final) > _MAX_TOTAL_CHARS:
        final = final[:_MAX_TOTAL_CHARS] + "\n\n...[content truncated]"

    return final


# =====================================================================
#  COMMAND EXECUTION  (with security layers)
# =====================================================================

IS_WINDOWS = platform.system() == "Windows"

CMD_TIMEOUT = 20                 # seconds before a command is killed
MAX_OUTPUT_CHARS = 6000          # output sent back to the LLM is truncated
MAX_COMMAND_LENGTH = 300         # reject absurdly long commands
ASK_APPROVAL_FOR_UNKNOWN = True  # False = deny everything not on the safe list
REQUIRE_APPROVAL_FOR_ALL = True  # True = always ask user permission before running any command
AUDIT_LOG_FILE = "command_audit.log"

# Optional UI callback: (command: str, verdict: str, reason: str) -> bool
_APPROVAL_HANDLER = None


def set_approval_handler(handler) -> None:
    """Register a custom UI callback for command execution approval prompts."""
    global _APPROVAL_HANDLER
    _APPROVAL_HANDLER = handler

# Layer 1: shell tricks. We never use a shell, so chaining/redirects are rejected.
SHELL_OPERATORS = ["|", "&", ";", ">", "<", "`", "$(", "${", "\n", "\r"]
if IS_WINDOWS:
    SHELL_OPERATORS += ["%", "^"]

# Layer 2: HARD BLOCK. Never run these, even if the user clicks "yes".
BLOCKED_PROGRAMS = {
    # deleting / disk / formatting / file mutation
    "rm", "rmdir", "rd", "del", "erase", "shred", "dd", "mkfs", "format",
    "fdisk", "parted", "diskpart", "mount", "umount", "mv", "cp", "ln",
    "mkdir", "touch", "tee", "truncate", "chmod", "chown", "chgrp",
    # power & process killing
    "shutdown", "reboot", "poweroff", "halt", "init", "kill", "killall", "pkill",
    # privilege / accounts
    "sudo", "su", "runas", "passwd", "useradd", "userdel", "usermod",
    # system config / package mutation
    "reg", "regedit", "iptables", "ufw", "netsh", "crontab",
    "apt", "apt-get", "dpkg", "systemctl", "service", "docker",
    # network exfiltration / remote access
    "curl", "wget", "nc", "ncat", "socat", "telnet", "ftp", "sftp",
    "ssh", "scp", "rsync",
    # shells / interpreters / wrappers that can bypass checks
    "bash", "sh", "zsh", "fish", "cmd", "powershell", "pwsh", "eval", "exec",
    "perl", "ruby", "php", "lua", "awk", "gawk", "sed", "xargs", "env",
    "nohup", "timeout", "strace", "vi", "vim", "nano", "ed",
}

# Layer 2b: never touch secrets (the output goes to the LLM / the internet)
SENSITIVE_PATTERN = re.compile(
    r"(\.env\b|id_rsa|id_ed25519|\.ssh|\.aws|\.gnupg|\.pem\b|\.pfx\b|shadow|"
    r"\.git-credentials|\.netrc|\.pgpass|\.bash_history|\.zsh_history|"
    r"/proc/[^/]+/environ|credentials|secrets?\b|api_?key|token)",
    re.IGNORECASE,
)

# Layer 3: SAFE LIST. Read-only programs that run automatically.
SAFE_READONLY = {
    "ls", "dir", "pwd", "cat", "type", "head", "tail", "wc", "echo",
    "whoami", "hostname", "date", "uptime", "uname", "ver",
    "df", "du", "free", "ps", "tasklist", "top", "lscpu", "lsblk",
    "lsusb", "lspci", "nvidia-smi", "systeminfo",
    "which", "where", "grep", "find", "stat", "file",
    "ip", "ifconfig", "ipconfig", "ss", "netstat",
}

# Programs that are only safe with specific first arguments
SAFE_SUBCOMMANDS = {
    "git":     {"status", "log", "diff", "show", "ls-files", "rev-parse", "describe"},
    "pip":     {"list", "show", "freeze", "check", "--version"},
    "pip3":    {"list", "show", "freeze", "check", "--version"},
    "npm":     {"list", "ls", "--version", "-v"},
    "python":  {"--version", "-V"},
    "python3": {"--version", "-V"},
    "node":    {"--version", "-v"},
}
VERSION_ONLY = {"python", "python3", "node"}   # must be exactly "<prog> --version"

# `find` can delete or execute things
FIND_DANGEROUS_ARGS = {"-delete", "-exec", "-execdir", "-ok", "-okdir",
                       "-fprint", "-fprintf", "-fls"}

# cmd.exe builtins that are not real executables on Windows
WINDOWS_BUILTINS = {"dir", "echo", "type", "ver"}


def _audit(command: str, verdict: str, reason: str = ""):
    """Append every attempt (allowed or not) to a log file."""
    try:
        with open(AUDIT_LOG_FILE, "a", encoding="utf-8") as f:
            f.write(f"{datetime.now().isoformat(timespec='seconds')} | {verdict} | {command} | {reason}\n")
    except Exception:
        pass


def _clean_env():
    """Run commands without API keys/tokens from this process's environment."""
    bad = ("KEY", "TOKEN", "SECRET", "PASSWORD", "PASSWD", "CREDENTIAL")
    return {k: v for k, v in os.environ.items() if not any(b in k.upper() for b in bad)}


def _split(command: str):
    parts = shlex.split(command, posix=not IS_WINDOWS)
    return [p[1:-1] if len(p) > 1 and p[0] == p[-1] and p[0] in "\"'" else p for p in parts]


def _is_safe(parts):
    prog = parts[0].lower()
    if IS_WINDOWS and prog.endswith(".exe"):
        prog = prog[:-4]
    args = parts[1:]

    if prog in SAFE_READONLY:
        if prog == "find" and any(a in FIND_DANGEROUS_ARGS for a in args):
            return False
        return True

    if prog == "ping":                       # only bounded pings
        return "-c" in args or "-n" in args

    if prog in SAFE_SUBCOMMANDS:
        if not args or args[0] not in SAFE_SUBCOMMANDS[prog]:
            return False
        if prog in VERSION_ONLY and len(args) != 1:
            return False
        if prog == "git" and any(a.startswith("--output") for a in args):
            return False                     # git diff --output=file writes files
        return True

    return False


def _evaluate(command: str):
    """Returns (verdict, reason, parts). verdict is 'block', 'allow' or 'ask'."""
    if not isinstance(command, str) or not command.strip():
        return "block", "empty command", None
    if len(command) > MAX_COMMAND_LENGTH:
        return "block", "command too long", None
    if any(op in command for op in SHELL_OPERATORS):
        return "block", "pipes, chaining, redirects and substitutions are not allowed; send one simple command per call", None

    try:
        parts = _split(command.strip())
    except ValueError:
        return "block", "could not parse command (unbalanced quotes?)", None
    if not parts:
        return "block", "empty command", None

    prog = os.path.basename(parts[0]).lower()
    if IS_WINDOWS and prog.endswith(".exe"):
        prog = prog[:-4]

    if prog in BLOCKED_PROGRAMS:
        return "block", f"'{prog}' is a blocked (destructive/system-level) program", None
    if prog in VERSION_ONLY and not _is_safe([prog] + parts[1:]):
        return "block", f"'{prog}' is only allowed for version checks (--version / -V)", None
    if SENSITIVE_PATTERN.search(command):
        return "block", "command touches a sensitive file or secret", None

    if _is_safe([prog] + parts[1:]):
        return "allow", "safe read-only command", parts
    return "ask", "not on the safe list", parts


@tool
def command_execution(command: str):
    """
    Run ONE simple command on the user's system and return its live output
    (exit code, stdout, stderr). Use it to inspect live system state:
    disk, memory, processes, network, files, versions, git status, etc.

    Rules:
    - One command per call. No pipes (|), no chaining (&&, ;), no redirects (> <).
    - Prefer read-only commands (ls, cat, df, ps, pip list, git status ...).
    - Dangerous commands (delete, format, shutdown, sudo, shells ...) are always
      refused. If you get 'BLOCKED', do not retry the same thing; choose another
      approach or tell the user.
    - Commands that change the system need the user's approval and may be DENIED.
    """
    verdict, reason, parts = _evaluate(command)

    if verdict == "block":
        _audit(command, "BLOCKED", reason)
        return f"BLOCKED: {reason}."

    needs_approval = REQUIRE_APPROVAL_FOR_ALL or verdict == "ask"
    if needs_approval:
        if verdict == "ask" and not ASK_APPROVAL_FOR_UNKNOWN:
            _audit(command, "DENIED", "unknown command disallowed by policy")
            return "DENIED: this command is not on the safe list."

        if _APPROVAL_HANDLER is not None:
            approved = bool(_APPROVAL_HANDLER(command, verdict, reason))
        elif sys.stdin.isatty():
            print(f"\n[APPROVAL NEEDED] ({verdict.upper()}: {reason}) Agent wants to run:\n    {command}")
            approved = input("Allow? (y/N): ").strip().lower() == "y"
        else:
            _audit(command, "DENIED", "approval unavailable")
            return "DENIED: interactive approval is unavailable."

        if not approved:
            _audit(command, "DENIED", "user denied permission")
            return "DENIED: the user did not approve this command."
        _audit(command, "APPROVED", f"{verdict}: user approved")
    else:
        _audit(command, "ALLOWED", reason)

    run_parts = list(parts)
    if IS_WINDOWS and run_parts[0].lower() in WINDOWS_BUILTINS:
        run_parts = ["cmd", "/c"] + run_parts

    try:
        result = subprocess.run(
            run_parts,
            shell=False,                    # no shell = no injection tricks
            capture_output=True,
            text=True,
            errors="replace",
            timeout=CMD_TIMEOUT,
            stdin=subprocess.DEVNULL,       # nothing can wait for input forever
            env=_clean_env(),
        )
        output = (
            f"exit_code: {result.returncode}\n"
            f"stdout:\n{result.stdout}\n"
            f"stderr:\n{result.stderr}"
        )
    except subprocess.TimeoutExpired:
        output = f"ERROR: command timed out after {CMD_TIMEOUT}s and was killed."
    except FileNotFoundError:
        output = f"ERROR: program '{run_parts[0]}' not found on this system."
    except Exception as e:
        output = f"ERROR: {e}"

    if len(output) > MAX_OUTPUT_CHARS:
        output = output[:MAX_OUTPUT_CHARS] + "\n...[output truncated]"
    return output