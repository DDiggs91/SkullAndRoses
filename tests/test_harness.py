import json
import re
import tempfile
import unittest
from pathlib import Path

from skull import report, tournament

ROOT = Path(__file__).resolve().parent.parent
BROKEN = {
    "raises": "def act(self, view): return 1 / 0",
    "hangs": "def act(self, view):\n        while True: pass",
    "dies": "def act(self, view):\n        import os; os._exit(3)",
    "unserialisable": "def act(self, view): return object()",
    "bad_init": "def __init__(self, **kw): raise ValueError('no')",
}


def example_bot():
    blocks = re.findall(r"```python\n(.*?)```", (ROOT / "AGENT_BRIEF.md").read_text(encoding="utf-8"), re.S)
    return blocks[-1]


class HarnessTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dir = Path(temp.name)
        (self.dir / "bots").mkdir()

    def bot(self, name, source):
        (self.dir / "bots" / f"{name}.py").write_text(source, encoding="utf-8")

    def run_games(self, games=30, budget=1.0, workers=2, sizes=(4,)):
        bots = tournament.find_bots([self.dir / "bots", ROOT / "baselines"])
        return bots, list(tournament.run_games(bots, games, list(sizes), 7, budget, workers))

    def test_example_in_brief_plays_without_faults(self):
        self.bot("example", example_bot())
        _, games = self.run_games(200, sizes=(3, 4))
        self.assertTrue(any("bots/example" in g["players"] for g in games))
        self.assertEqual([f for g in games for f in g["faults"]], [])

    def test_same_seed_gives_same_games_on_any_number_of_workers(self):
        self.bot("example", example_bot())
        self.assertEqual(self.run_games(60, workers=1)[1], self.run_games(60, workers=3)[1])

    def test_broken_bots_only_hurt_themselves(self):
        for name, method in BROKEN.items():
            with self.subTest(name):
                for old in (self.dir / "bots").glob("*.py"):
                    old.unlink()
                self.bot(name, example_bot() + f"\n    {method}\n")
                _, games = self.run_games(12, budget=0.3)
                self.assertEqual(len(games), 12)
                faulty = {g["players"][f["seat"]] for g in games for f in g["faults"]}
                self.assertEqual(faulty, {f"bots/{name}"})

    def test_bots_are_told_who_is_in_each_seat(self):
        self.bot("nosy", example_bot().replace("self.rng = ", "self.names = players; self.rng = ")
                 + "\n    def place(self, view): raise ValueError([self.names, view['players'], view['me']])\n")
        _, games = self.run_games(20, sizes=(3, 4))
        faults = [(g, f) for g in games for f in g["faults"]]
        self.assertTrue(faults)
        for game, fault in faults:
            expected = [game["players"], game["players"], game["players"].index("bots/nosy")]
            self.assertIn(f"ValueError: {expected}", fault["error"])

    def test_unloadable_bot_is_named(self):
        self.bot("oops", "import does_not_exist")
        with self.assertRaisesRegex(SystemExit, "bots/oops.*\n(.*\n)*.*does_not_exist"):
            tournament.check_loads(tournament.find_bots([self.dir / "bots"]))

    def test_feedback_folder(self):
        self.bot("example", example_bot() + "\n    def discard(self, view): return 1 / 0\n")
        bots, games = self.run_games(100)
        path = self.dir / "games.jsonl"
        path.write_text("".join(json.dumps(g) + "\n" for g in games), encoding="utf-8")
        stats = report.write_reports(path, bots, self.dir)
        self.assertEqual(sum(s.count["wins"] for s in stats.values()), 100)

        folder = self.dir / "feedback" / "bots_example"
        self.assertEqual({p.name for p in folder.iterdir()}, {"REPORT.md", "bot.py", "AGENT_BRIEF.md", "games.jsonl"})
        mine = [json.loads(x) for x in (folder / "games.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(mine, [g for g in games if "bots/example" in g["players"]])
        self.assertIn("ZeroDivisionError", (folder / "REPORT.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
