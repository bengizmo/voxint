"""Docs site crawl-trap contract.

The docs vhost once answered unknown /docs/ paths with the home page, whose
relative links then resolved against the unknown path and nested without end.
Crawlers entered through links to pages the build excludes. Pinned here:

* no published page links into an excluded tree;
* the home page carries a ``<base>`` so its links cannot nest;
* robots.txt ships with the site, stops the runaway space and leaves every
  published page crawlable (matched as RFC 9309 specifies: longest rule wins,
  Allow wins a tie, ``*`` spans ``/``).
"""

import re
from pathlib import Path
from typing import Any

import pytest
import yaml

from tests.contracts.conftest import REPO_ROOT

_DOCS = REPO_ROOT / "docs"
_WEBSITE = REPO_ROOT / "website"
_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "deploy-website.yml"
_ROBOTS = _WEBSITE / "robots.txt"
_MD_LINK = re.compile(r"\]\(([^)\s]+)\)")


def _mkdocs_config() -> dict[str, Any]:
    config: dict[str, Any] = yaml.safe_load((_WEBSITE / "mkdocs.yml").read_text())
    return config


def _excluded_trees() -> list[str]:
    return [line.rstrip("/") for line in _mkdocs_config()["exclude_docs"].split()]


def _published_markdown() -> list[Path]:
    excluded = _excluded_trees()
    return [
        path
        for path in _DOCS.rglob("*.md")
        if path.relative_to(_DOCS).parts[0] not in excluded
    ]


def _robots_rules() -> list[tuple[str, str]]:
    rules: list[tuple[str, str]] = []
    for line in _ROBOTS.read_text().splitlines():
        field, _, value = line.partition(":")
        if field.strip().lower() in {"allow", "disallow"}:
            rules.append((field.strip().lower(), value.strip()))
    return rules


def _crawlable(path: str) -> bool:
    best = ("allow", "")
    for verdict, pattern in _robots_rules():
        if not re.match(".*".join(map(re.escape, pattern.split("*"))), path):
            continue
        if len(pattern) > len(best[1]) or (len(pattern) == len(best[1]) and verdict == "allow"):
            best = (verdict, pattern)
    return best[0] == "allow"


def _published_page_paths() -> list[str]:
    paths = ["/docs/"]
    for md in _published_markdown():
        rel = md.relative_to(_DOCS).with_suffix("")
        parts = rel.parts[:-1] if rel.name == "README" else rel.parts
        paths.append("/docs/" + "".join(f"{part}/" for part in parts))
    return paths


def test_no_published_page_links_into_an_excluded_tree() -> None:
    excluded = _excluded_trees()
    offenders = []
    for md in _published_markdown():
        for target in _MD_LINK.findall(md.read_text()):
            if "://" in target or target.startswith(("#", "mailto:")):
                continue
            resolved = (md.parent / target.split("#")[0]).resolve()
            if not resolved.is_relative_to(_DOCS.resolve()):
                continue
            if resolved.relative_to(_DOCS.resolve()).parts[:1] in [(tree,) for tree in excluded]:
                offenders.append(f"{md.relative_to(_DOCS)} -> {target}")
    assert not offenders


def test_home_page_pins_its_base_before_the_theme_head() -> None:
    template = (_WEBSITE / "overrides" / "main.html").read_text()
    block = template[template.index("{% block site_meta %}") :]
    assert block.index("page.is_homepage") < block.index("<base href=") < block.index("super()")


def test_build_validation_fails_on_unrecognized_links() -> None:
    assert _mkdocs_config()["validation"]["links"]["unrecognized_links"] == "warn"


def test_assemble_step_ships_robots_txt() -> None:
    doc = yaml.safe_load(_WORKFLOW.read_text())
    steps = doc["jobs"]["build-deploy"]["steps"]
    assemble = next(s for s in steps if s.get("name") == "Assemble site")
    assert "cp website/robots.txt website/_site/" in assemble["run"]


def test_every_published_page_stays_crawlable() -> None:
    pages = _published_page_paths()
    assert "/docs/adr/0001-media-identity-vs-location/" in pages
    assert "/docs/how-to/translating-transcripts/" in pages
    assert [page for page in pages if not _crawlable(page)] == []


def test_theme_assets_stay_crawlable_past_the_depth_cap() -> None:
    assert _crawlable("/docs/assets/javascripts/lunr/min/lunr.stemmer.support.min.js")


@pytest.mark.parametrize(
    "path",
    [
        "/docs/security/audit-2026-08-18/",
        "/docs/reports/attribution-calibration-2026-09-13/adr/",
        "/docs/src/voxint/plugins/synthdetect/setup/",
        "/docs/typo/adr/0001-media-identity-vs-location/",
        "/docs/typo/benchmark/how-to/settings-and-troubleshooting/operations/",
    ],
)
def test_runaway_paths_are_disallowed(path: str) -> None:
    assert not _crawlable(path)
