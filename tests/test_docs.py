"""The documentation: generated pages are up to date, the navigation and every link resolve, every command written in a code block
exists, tutorials name only `tested` recipes and cover all of them, the shrunk examples still match their recipes, and the licence
files say what the code says. MkDocs is not needed (it is only built when it is installed)."""
import importlib.util
import re
import shutil
import subprocess

import pytest
import yaml

from patternenhancer import ROOT
from patternenhancer.Bridge import cli
from patternenhancer.Bridge.Registry import recipes

REPO = ROOT  # a wheel has no docs next to its package: then the tests are skipped
DOCS = REPO / "docs"
pytestmark = pytest.mark.skipif(not (DOCS / "generate.py").is_file(), reason="needs the source tree")
# written by hand elsewhere or not part of the site
NOT_IN_SITE = {"generate.py"}
OWNED = [REPO / "README.md", REPO / "NOTICE", REPO / "CHANGELOG.md", REPO / "CITATION.cff", REPO / "mkdocs.yml",
         *[p for p in DOCS.rglob("*") if p.suffix in (".md", ".yaml", ".py")
           and p.name != "contract.md"]]


def generator():
    spec = importlib.util.spec_from_file_location("docs_generate", DOCS / "generate.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def markdown_files():
    return sorted(p for p in [REPO / "README.md", *DOCS.rglob("*.md")])


def slug(heading):
    heading = re.sub(r"[`*_]", "", heading.strip().lower())
    return re.sub(r"\s", "-", re.sub(r"[^\w\s-]", "", heading))


def anchors(path):
    text = re.sub(r"```.*?```", "", path.read_text(), flags=re.S)
    return {slug(m.group(1)) for m in re.finditer(r"^#{1,6}\s+(.*)$", text, re.M)}


def test_generated_pages_are_up_to_date():
    stale = [name for name, text in generator().pages().items()
             if not (DOCS / name).is_file() or (DOCS / name).read_text() != text]
    assert not stale, f"run `python docs/generate.py`: {stale}"


def test_generated_pages_list_only_tested_recipes_as_supported():
    page = (DOCS / "recipes.md").read_text()
    for name, recipe in recipes().items():
        row = next(line for line in page.splitlines() if line.startswith(f"| `{name}` |"))
        assert (" | yes | " in row) == (recipe.status == "tested"), row
    matrix = (DOCS / "support-matrix.md").read_text().split("## Settings with a tested recipe")[1]
    assert {n for n in recipes() if f"`{n}`" in matrix} == {n for n, r in recipes().items() if r.status == "tested"}


def test_navigation_points_to_existing_pages_and_covers_all_pages():
    config = yaml.safe_load((REPO / "mkdocs.yml").read_text())
    listed = []

    def walk(node):
        if isinstance(node, str):
            listed.append(node)
        elif isinstance(node, list):
            for item in node:
                walk(item)
        elif isinstance(node, dict):
            for value in node.values():
                walk(value)

    walk(config["nav"])
    missing = [p for p in listed if not (DOCS / p).is_file()]
    assert not missing, f"in the navigation but not on disk: {missing}"
    on_disk = {p.relative_to(DOCS).as_posix() for p in DOCS.rglob("*.md")}
    assert on_disk == set(listed), f"not in the navigation: {sorted(on_disk - set(listed))}"
    assert config["theme"]["name"] == "material"


@pytest.mark.parametrize("path", markdown_files(), ids=lambda p: p.relative_to(REPO).as_posix())
def test_relative_links_and_anchors_resolve(path):
    text = re.sub(r"```.*?```", "", path.read_text(), flags=re.S)
    for target in re.findall(r"\]\(([^)\s]+)\)", text):
        if re.match(r"[a-z]+:", target):
            continue
        file, _, anchor = target.partition("#")
        found = (path.parent / file).resolve() if file else path
        assert found.exists(), f"{path.name}: {target} does not exist"
        if anchor and found.suffix == ".md":
            assert anchor in anchors(found), f"{path.name}: {target}: no such heading"


def test_every_command_in_a_code_block_exists():
    for module in cli.MODULES:
        __import__(f"patternenhancer.{module}")
    known = set(cli.COMMANDS)
    seen = set()
    for path in markdown_files():
        for block in re.findall(r"```(?:bash|sh)\n(.*?)```", path.read_text(), flags=re.S):
            for line in block.replace("\\\n", " ").splitlines():
                m = re.match(r"\s*(?:\$ )?patternenhancer (\w[\w-]*)", line)
                if m and not m.group(1).startswith("-"):
                    seen.add(m.group(1))
                    assert m.group(1) in known, f"{path.name}: `patternenhancer {m.group(1)}` is not a command"
    assert {"list", "train", "infer", "simulate", "evaluate", "finetune", "chain", "weights", "launch", "gui", "explain", "cohort",
            "pcct", "profile", "lineage"} <= seen, "every command has an example"


def test_recipe_names_in_the_docs_exist_and_the_tutorials_use_tested_ones():
    known = recipes()
    for path in (*DOCS.glob("tutorials/*.md"), DOCS / "quickstart.md"):
        pattern = r"--config docs/examples/([\w-]+)\.yaml\b" if path.name == "quickstart.md" else \
            r"--config (?:docs/examples/)?([\w-]+)(?:\.yaml)?\b"
        for name in re.findall(pattern, path.read_text()):
            assert name in known, f"{path.name}: no recipe {name}"
    tutorial_text = "\n".join(p.read_text() for p in DOCS.glob("tutorials/*.md"))
    for name, recipe in known.items():
        if recipe.status != "tested":
            assert f"| `{name}` | tested |" not in tutorial_text, f"{name} is {recipe.status}, not tested"
        else:
            assert f"`{name}`" in tutorial_text, f"tested recipe {name} has no tutorial"
    for row in re.findall(r"\| `([\w-]+)` \| tested \|", tutorial_text):
        assert known[row].status == "tested"


def test_shrunk_examples_match_their_recipe():
    files = sorted((DOCS / "examples").glob("*.yaml"))
    assert files
    for file in files:
        recipe = recipes()[file.stem]
        assert recipe.status == "tested", f"{file.name}: the recipe is {recipe.status}"
        example, original = (yaml.safe_load(f.read_text()) for f in (file, recipe.path))
        assert example["recipe"]["setting"] == original["recipe"]["setting"], f"{file.name}: the setting changed in the recipe"
        assert example["model"]["arch"] == original["model"]["arch"]
    tested = {n for n, r in recipes().items() if r.status == "tested" and not n.startswith("pcct-")}
    assert tested == {f.stem for f in files}, "every tested recipe (except pcct) has a shrunk example, and none is left over"


def test_notice_names_existing_files_and_keeps_the_mit_text():
    notice = (REPO / "NOTICE").read_text()
    assert "Copyright (c) 2022 phernst" in notice and "Permission is hereby granted, free of charge" in notice
    assert "THE SOFTWARE IS PROVIDED \"AS IS\"" in notice
    for path in re.findall(r"^((?:Bridge|Engineering|utils)/\S+)", notice, re.M):
        assert (REPO / path.removesuffix("(simulate_coil_maps)").rstrip("/")).exists(), f"NOTICE names {path}"
    for word in ("tricorder", "pytorch-complex", "fastMRI", "ASTRA", "superres", "pd-unet-conebeam"):
        assert word in notice


def test_citation_file_lists_every_paper_of_the_pack():
    cff = yaml.safe_load((REPO / "CITATION.cff").read_text())
    assert cff["cff-version"] and cff["license"] == "Apache-2.0" and cff["authors"]
    titles = {r["title"] for r in cff["references"]}
    assert all(r["authors"] for r in cff["references"])
    pack = REPO.parent / "megarecon" / "papers-md" / "own"
    if not pack.is_dir():
        pytest.skip("paper pack not found")
    for file in pack.glob("*.md"):
        head = file.read_text().split("---")[1]
        title = re.search(r'^title: "(.*)"$', head, re.M).group(1)
        assert title in titles, f"{file.name} is not in CITATION.cff"
        doi = re.search(r'^doi: "(10\.[^"]+)"$', head, re.M)
        if doi:
            assert any(r.get("doi") == doi.group(1) for r in cff["references"]), f"DOI of {file.name}"


def test_every_paper_doi_of_an_architecture_or_recipe_is_cited():
    from patternenhancer.Bridge.Registry import architectures

    cited = {r.get("doi") for r in yaml.safe_load((REPO / "CITATION.cff").read_text())["references"]}
    papers = {a.paper for a in architectures().values() if a.paper}
    papers |= {yaml.safe_load(r.path.read_text())["recipe"].get("paper") for r in recipes().values()} - {None}
    missing = {p for p in papers if p.startswith("10.") and p not in cited}
    assert not missing, f"DOIs used by the code but absent from CITATION.cff: {missing}"


def test_counts_written_by_hand_match_the_lock_file():
    """The prose says 27 weights, 21 / 5 / 1 by training data, 19 Cartesian and 7 radial, no metric, and a licence
    that follows the training data."""
    cards = generator().lock_cards(REPO / "Cargo" / "weights.lock.json").values()
    by_data = {k: sum(c.data.startswith(k) for c in cards) for k in ("IXI", "7T MRA", "CHAOS")}
    assert (len(cards), by_data) == (27, {"IXI": 21, "7T MRA": 5, "CHAOS": 1})
    assert sum(c.setting.sampling == "cartesian" for c in cards) == 19 and sum(c.setting.sampling == "radial" for c in cards) == 7
    assert not any(c.metrics for c in cards)
    licences = {"IXI": "CC-BY-SA-4.0", "7T MRA": "Apache-2.0", "CHAOS": "CC-BY-NC-SA-4.0"}
    assert all(c.licence == next(v for k, v in licences.items() if c.data.startswith(k)) for c in cards)


def test_readme_says_what_it_has_to_say():
    text = (REPO / "README.md").read_text()
    for needle in ("Not a medical device", "PATTERNENHANCER_WEIGHTS_PATH", "PATTERNENHANCER_WEIGHTS", "weights.lock.json", "GPLv3",
                   "converted", "CITATION.cff", "uv ", "gui", "cone", "raw", "xai"):
        assert needle in text, needle
    table = text.split("## Commands")[1].split("##")[0]
    assert {m for m in re.findall(r"^\| `(\w+)` \|", table, re.M)} == set(cli.COMMANDS), "every command is in the README table"


def test_no_em_dashes():
    for path in OWNED:
        text = path.read_text()
        assert "—" not in text, f"{path.relative_to(REPO)}: em dash"


@pytest.mark.skipif(shutil.which("mkdocs") is None, reason="mkdocs is not installed")
def test_site_builds_strictly(tmp_path):
    result = subprocess.run(["mkdocs", "build", "--strict", "-d", str(tmp_path / "site")], cwd=REPO, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr[-2000:]
