"""Contract tests for the report sources and the bibliography."""

from __future__ import annotations

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LATEX = ROOT.parent / "latex"
SKIP = {
    "Title.tex",
    "PracticeSetup.tex",
    "TESIS2026.tex",
    "Assignment.tex",
    "Presentation.tex",
    "ProgressSheet.tex",
    "Generated.tex",
    "Progress.tex",
}


def _strip_comments(text: str) -> str:
    return "\n".join(re.sub(r"(?<!\\)%.*$", "", line) for line in text.splitlines())


def _strip_math_and_commands(text: str) -> str:
    text = re.sub(r"\$[^$]*\$", "0", text)
    text = re.sub(r"\\\[.*?\\\]", "0", text, flags=re.S)
    text = re.sub(r"\\(?:cite|ref|eqref|label|includegraphics|input|url)\*?(?:\[[^\]]*\])?\{[^{}]*\}", "", text)
    return text


def _main_sources() -> list[Path]:
    return [path for path in sorted(LATEX.glob("*.tex")) if path.name not in SKIP]


def _titles() -> list[tuple[Path, str, str]]:
    result = []
    pattern = re.compile(r"\\(chapter|section)\{([^{}]*)\}")
    for path in _main_sources():
        for match in pattern.finditer(_strip_comments(path.read_text(encoding="utf-8"))):
            result.append((path, match.group(1), match.group(2)))
    return result


def _sentences(block: str) -> int:
    flat = _strip_math_and_commands(block)
    flat = re.sub(r"\\[a-zA-Z]+\*?", "", flat)
    return len(re.findall(r"[.!?](?:\s|$|\})", flat))


class SourceContractTests(unittest.TestCase):
    def test_no_forbidden_characters(self) -> None:
        for path in _main_sources():
            text = _strip_comments(path.read_text(encoding="utf-8"))
            prose = _strip_math_and_commands(text)
            self.assertNotRegex(text, r"[\u0451\u0401]", f"{path.name}: letter yo")
            self.assertNotRegex(text, r"---|\u2014|\u2013", f"{path.name}: long dash")
            self.assertNotRegex(prose, r"(?<!\\);", f"{path.name}: semicolon")
            self.assertNotRegex(prose, r"\d\{,\}\d|\d+,\d+", f"{path.name}: decimal comma")
            self.assertNotRegex(text, r"\\begin\{(enumerate|itemize|description)\}", f"{path.name}: list")
            self.assertNotRegex(text, r"\\(textbf|textit)\{", f"{path.name}: manual emphasis")

    def test_headings_have_five_words(self) -> None:
        for path, kind, title in _titles():
            words = re.findall(r"[A-Za-zА-Яа-я0-9]+(?:-[A-Za-zА-Яа-я0-9]+)*", title)
            self.assertGreaterEqual(len(words), 5, f"{path.name}: {kind} '{title}' has {len(words)} words")

    def test_five_tasks_and_results(self) -> None:
        intro = (LATEX / "Intro.tex").read_text(encoding="utf-8")
        tasks = re.search(r"\\begin\{practiceTasks\}(.*?)\\end\{practiceTasks\}", intro, re.S)
        self.assertIsNotNone(tasks, "practiceTasks block is missing")
        self.assertEqual(len(re.findall(r"\\item", tasks.group(1))), 5)
        conclusions = (LATEX / "Conclusions.tex").read_text(encoding="utf-8")
        for marker in ("Первый результат", "Второй результат", "Третий результат", "Четвертый результат", "Пятый результат"):
            self.assertIn(marker, conclusions)
        for code in ("УК-1", "УК-4", "ПК-1", "ПК-4", "ПК-5"):
            self.assertIn(code, conclusions)

    def test_references_precede_floats(self) -> None:
        for path in _main_sources():
            text = _strip_comments(path.read_text(encoding="utf-8"))
            for kind in ("fig", "tab"):
                for label in re.findall(rf"\\label\{{{kind}:([^}}]+)\}}", text):
                    ref = text.find(rf"\ref{{{kind}:{label}}}")
                    self.assertGreaterEqual(ref, 0, f"{path.name}: {kind}:{label} is not referenced")
                    start = text.find(rf"\label{{{kind}:{label}}}")
                    self.assertLess(ref, start, f"{path.name}: {kind}:{label} referenced after float")

    def test_figure_descriptions_have_three_sentences(self) -> None:
        for path in _main_sources():
            text = path.read_text(encoding="utf-8")
            for match in re.finditer(r"\\begin\{figure\}", text):
                before = text[: match.start()]
                blocks = [block for block in re.split(r"\n\s*\n", before) if block.strip()]
                block = blocks[-1] if blocks else ""
                self.assertGreaterEqual(
                    _sentences(block), 3, f"{path.name}: paragraph before figure has fewer than 3 sentences"
                )

    def test_figures_exist(self) -> None:
        for path in _main_sources():
            for name in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", path.read_text(encoding="utf-8")):
                self.assertTrue((LATEX / name).exists(), f"{path.name}: missing figure {name}")

    def test_generated_is_input(self) -> None:
        thesis = (LATEX / "TESIS2026.tex").read_text(encoding="utf-8")
        self.assertIn(r"\input{Generated.tex}", thesis)
        generated = (LATEX / "Generated.tex")
        self.assertTrue(generated.exists(), "Generated.tex is missing")
        content = generated.read_text(encoding="utf-8")
        for macro in ("NumTests", "NumBibAll", "PoissonTableRows", "SolverTableRows"):
            self.assertIn(rf"\newcommand{{\{macro}}}", content)


class BibliographyContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.text = (LATEX / "Bib.bib").read_text(encoding="utf-8")
        self.entries = re.findall(r"@(\w+)\{([^,]+),", self.text)
        self.keys = [key for _, key in self.entries]

    def test_counts(self) -> None:
        total = len(self.entries)
        english = len(re.findall(r"hyphenation\s*=\s*\{english\}", self.text))
        russian = total - english
        years = [int(year) for year in re.findall(r"\byear\s*=\s*\{(\d{4})\}", self.text)]
        recent = sum(1 for year in years if year >= 2016)
        self.assertGreaterEqual(total, 10)
        self.assertGreaterEqual(russian, 7)
        self.assertGreaterEqual(english, 2)
        self.assertGreaterEqual(recent, 7)
        self.assertLessEqual(english / total, 0.5)

    def test_every_entry_is_cited_and_every_cite_exists(self) -> None:
        cited = set()
        for path in _main_sources():
            for group in re.findall(r"\\cite(?:\[[^\]]*\])?\{([^}]*)\}", path.read_text(encoding="utf-8")):
                cited.update(key.strip() for key in group.split(","))
        self.assertEqual(set(self.keys) - cited, set(), "uncited bibliography entries")
        self.assertEqual(cited - set(self.keys), set(), "citations without bibliography entries")

    def test_book_fields(self) -> None:
        for kind, key in self.entries:
            body = re.search(rf"@{kind}\{{{re.escape(key)},(.*?)\n\}}", self.text, re.S)
            self.assertIsNotNone(body, key)
            block = body.group(1)
            if kind.lower() == "book":
                self.assertIn("pagetotal", block, f"{key}: book without pagetotal")
            if "hyphenation = {english}" in block:
                self.assertIn("language", block, f"{key}: English entry without language")


if __name__ == "__main__":
    unittest.main()
