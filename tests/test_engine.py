import random
import unittest

from skull.engine import BotFault, play_game


class Scripted:
    """Answers from per-phase lists, then falls back to a passive default."""

    def __init__(self, **script):
        self.script = {k: list(v) for k, v in script.items()}
        self.views = []

    def decide(self, phase, view, history):
        self.views.append({**view, "history": list(history)})
        if self.script.get(phase):
            action = self.script[phase].pop(0)
            if isinstance(action, Exception):
                raise action
            return action
        return view["legal"][0] if view["legal"] else None


class RandomPlayer:
    def __init__(self, seed):
        self.rng = random.Random(seed)

    def decide(self, phase, view, history):
        return self.rng.choice(view["legal"]) if view["legal"] else None


class Starter0(random.Random):
    """Always gives seat 0 the first turn."""

    def randrange(self, *args):
        return 0


def play(*players):
    return play_game(players, Starter0(1))


class RulesTest(unittest.TestCase):
    def test_two_successful_challenges_win(self):
        a = Scripted(act=[1, 1])
        game = play(a, Scripted(), Scripted())
        self.assertEqual((game["winner"], game["win_by"], len(game["rounds"])), (0, "points", 2))
        self.assertEqual(game["rounds"][1]["points"], [1, 0, 0])

    def test_own_stack_is_flipped_first_even_past_the_bid(self):
        a = Scripted(place=["skull"], act=["rose", 1], discard=["skull"])
        first = play(a, Scripted(act=["rose"]), Scripted(act=["rose"]))["rounds"][0]
        self.assertEqual(first["flips"], [[0, "rose"], [0, "skull"]])
        self.assertEqual((first["skull_owner"], first["lost"], first["bid"]), (0, "skull", 1))

    def test_hitting_anothers_skull_loses_a_random_disc(self):
        a = Scripted(act=[2], flip=[1])
        rounds = play(a, Scripted(place=["skull"]), Scripted())["rounds"]
        self.assertEqual(rounds[0]["skull_owner"], 1)
        self.assertIn(rounds[0]["lost"], ("rose", "skull"))
        self.assertEqual(rounds[1]["discs"], [3, 4, 4])
        self.assertEqual(rounds[1]["starter"], 0)

    def test_flips_take_the_top_disc(self):
        a = Scripted(act=["rose", 3], flip=[1])
        b = Scripted(place=["skull"], act=["rose"])
        first = play(a, b, Scripted(act=["rose"]))["rounds"][0]
        self.assertEqual(first["flips"], [[0, "rose"], [0, "rose"], [1, "rose"]])
        self.assertTrue(first["success"])

    def test_bidding_the_whole_table_ends_the_bidding(self):
        a, b = Scripted(act=[1]), Scripted(bid=[3])
        first = play(a, b, Scripted())["rounds"][0]
        self.assertEqual(first["actions"][3:], [[0, 1], [1, 3]])
        self.assertEqual(first["challenger"], 1)

    def test_a_passed_player_is_skipped(self):
        a, b, c = Scripted(act=[1], bid=[3]), Scripted(act=["rose"]), Scripted(bid=[2])
        a.script["act"] = ["rose", 1]
        c.script["act"] = ["rose"]
        first = play(a, b, c)["rounds"][0]
        self.assertEqual(first["actions"][6:], [[0, 1], [1, "pass"], [2, 2], [0, 3], [2, "pass"]])

    def test_eliminated_player_and_next_starter(self):
        # Seat 0 always bids on seat 1's skull until it is out of discs.
        a = Scripted(act=[2] * 4, flip=[1] * 4)
        b = Scripted(place=["skull"] * 9)
        # Its own skull may come up first once it is short of roses, so only check the end.
        rounds = play(a, b, Scripted())["rounds"]
        out = next(r for r in rounds if r["eliminated"])
        after = rounds[out["round"]]
        self.assertEqual(after["discs"][0], 0)
        self.assertEqual(after["starter"], 1)
        self.assertNotIn(0, [seat for seat, _ in after["actions"]])


class InformationTest(unittest.TestCase):
    def test_views_hide_what_players_cannot_see(self):
        a, b = Scripted(act=[2, 1, 1], flip=[1]), Scripted(place=["skull"])
        play(a, b, Scripted())
        for view in a.views:
            seen = str([view["actions"], [r["actions"] for r in view["history"]]])
            self.assertNotIn("rose", seen)
            self.assertNotIn("skull", seen)
            for rnd in view["history"]:
                self.assertFalse({"lost", "has_skull"} & rnd.keys())

    def test_first_placement_is_simultaneous(self):
        players = [Scripted(act=[1, 1]), Scripted(), Scripted()]
        play(*players)
        for p in players:
            for view in p.views:
                if view["phase"] == "place":
                    self.assertEqual((view["actions"], sum(view["stacks"])), ([], 0))


class GameOverTest(unittest.TestCase):
    def test_every_seat_sees_how_the_game_ended(self):
        players = [Scripted(act=[1, 1]), Scripted(), Scripted()]
        game = play(*players)
        for seat, player in enumerate(players):
            view = player.views[-1]
            self.assertEqual((view["phase"], view["me"], view["legal"]), ("game_over", seat, []))
            self.assertEqual((view["winner"], view["win_by"], view["round"]), (0, "points", 2))
            self.assertEqual((view["points"], len(view["history"])), ([2, 0, 0], 2))
            self.assertFalse({"lost", "has_skull"} & view["history"][-1].keys())
        self.assertEqual(game["faults"], [])


class FaultTest(unittest.TestCase):
    def test_bad_answers_are_replaced_and_logged(self):
        for bad in (99, True, 1.0, None, ["rose"], BotFault("boom")):
            with self.subTest(bad=bad):
                game = play(Scripted(act=[bad, 1, 1]), Scripted(), Scripted())
                self.assertEqual(len(game["faults"]), 1)
                self.assertEqual(game["rounds"][0]["actions"][3], [0, "rose"])


class RandomGamesTest(unittest.TestCase):
    def test_invariants(self):
        for seed in range(2000):
            n = 3 + seed % 4
            game = play_game([RandomPlayer(seed * 10 + i) for i in range(n)], random.Random(seed))
            self.assertEqual(game["faults"], [])
            discs, points = [4] * n, [0] * n
            for r in game["rounds"]:
                self.assertEqual((r["discs"], r["points"]), (discs, points))
                self.assertTrue(discs[r["starter"]])
                me = r["challenger"]
                bids = [a for _, a in r["actions"] if isinstance(a, int)]
                self.assertEqual(bids, sorted(set(bids)))
                self.assertEqual(r["bid"], bids[-1])
                self.assertEqual(r["success"], all(d == "rose" for _, d in r["flips"]))
                self.assertEqual(r["success"], r["lost"] is None)
                if r["success"]:
                    self.assertGreaterEqual(len(r["flips"]), r["bid"])
                    points[me] += 1
                else:
                    discs[me] -= 1
            if game["win_by"] == "points":
                self.assertEqual(points[game["winner"]], 2)
            else:
                self.assertEqual([i for i in range(n) if discs[i]], [game["winner"]])


if __name__ == "__main__":
    unittest.main()
