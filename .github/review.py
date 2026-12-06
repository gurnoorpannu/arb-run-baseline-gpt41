"""Baseline reviewer: one plain LLM call through GitHub Models, posted as one PR comment.

It runs inside the provider's run repository on `pull_request`. It sees what a reviewer installed
on that repository could see: the PR title and description, the diff, and every file in the
repository at the head commit. It has no tools, no search and no memory between PRs. The prompt
is generic and was frozen before any case was reviewed: it names no case and no defect type.
"""

import json
import os
import subprocess
import urllib.error
import urllib.request

ENDPOINT = "https://models.github.ai/inference/chat/completions"

PROMPT = """You are reviewing a pull request as a senior engineer. Decide what, if anything, the \
author must change before shipping.

Report only problems you can tie to a concrete failure: say what input or situation triggers it \
and what goes wrong. If the change is correct, say so plainly; a short approval is a good review. \
If whether it is safe depends on facts about the deployment that are not in the pull request, \
say exactly which facts you need instead of guessing. Do not comment on style or naming."""


def git(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout


def api(url, payload, token):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={
        "Authorization": f"Bearer {token}", "Content-Type": "application/json",
        "Accept": "application/vnd.github+json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            body = r.read()
            status, headers = r.status, dict(r.headers)
    except urllib.error.HTTPError as e:
        body, status, headers = e.read(), e.code, dict(e.headers)
    try:
        return json.loads(body)
    except ValueError:
        raise SystemExit(f"{url} -> HTTP {status}\n{headers}\n{body[:1000]!r}")


def main():
    event = json.load(open(os.environ["GITHUB_EVENT_PATH"]))
    if "pull_request" not in event:  # manual self-test of the model endpoint
        print(api(ENDPOINT, {"model": os.environ["MODEL"], "messages": [{"role": "user", "content": "Reply: ok"}]},
                  os.environ["GITHUB_TOKEN"]))
        return
    pr = event["pull_request"]
    base, head = pr["base"]["sha"], pr["head"]["sha"]
    files = [f for f in git("ls-tree", "-r", "--name-only", head).split() if not f.startswith(".github/")]
    repo_text = "\n\n".join(f"=== {f}\n{git('show', f'{head}:{f}')}" for f in files)
    diff = git("diff", f"{git('merge-base', base, head).strip()}..{head}")
    user = (f"# {pr['title']}\n\n{pr['body'] or ''}\n\n## Diff\n```diff\n{diff}```\n\n"
            f"## Repository at the head commit\n{repo_text}")
    model = os.environ["MODEL"]
    reply = api(ENDPOINT, {
        "model": model, "temperature": 0,
        "messages": [{"role": "system", "content": PROMPT}, {"role": "user", "content": user}],
    }, os.environ["GITHUB_TOKEN"])
    text = reply["choices"][0]["message"]["content"]
    api(pr["comments_url"], {"body": f"{text}\n\n<sub>model: {model}</sub>"}, os.environ["GITHUB_TOKEN"])
    print(text)


if __name__ == "__main__":
    main()
