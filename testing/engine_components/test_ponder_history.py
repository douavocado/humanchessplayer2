"""Guards the FEN-chain threading through the re-evaluation / ponder tree.

Before this, only the root node fed the M2 policy nets the full move
history (4 moves) and both previous boards: every node inside re_evaluate /
recursive_ponder / ponder got 1-2 moves reconstructed from just the
prev_board it carried, so the model ranked tree nodes on a distribution it
was never trained on (same cold history as the first plies of a game).

The traversal now carries the root FEN chain (engine.current_fen_chain())
and appends each pushed board, so each node's _context_for reconstructs the
same last-4-moves history the root gets. These tests pin the chain passing
at each seam of the traversal with a recording fake engine.
"""
import types
import unittest

import chess

from engine_components import ponderer
from engine_components.human_move_logic import _context_for

# A real consecutive FEN chain (the 2026-12-23 17:04 session position, to
# move Black) whose last 4 moves are reconstructable.
FENS = [
    'r1bq1rk1/pp2ppbp/2p2np1/6B1/3PB3/2P2N2/PP2QPPP/R3K2R w KQ - 4 11',
    'r1bq1rk1/pp2ppbp/2p2np1/6B1/3P4/2PB1N2/PP2QPPP/R3K2R b KQ - 5 11',
    'r2q1rk1/pp2ppbp/2p2np1/6B1/3P2b1/2PB1N2/PP2QPPP/R3K2R w KQ - 6 12',
    'r2q1rk1/pp2ppbp/2p2np1/6B1/3P2b1/2PB1N2/PP2QPPP/2KR3R b - - 7 12',
    'r2qr1k1/pp2ppbp/2p2np1/6B1/3P2b1/2PB1N2/PP2QPPP/2KR3R w - - 8 13',
    'r2qr1k1/pp2ppbp/2p2np1/6B1/3P2b1/2PB1N1P/PP2QPP1/2KR3R b - - 0 13',
    'r2qr1k1/pp2ppbp/2p1bnp1/6B1/3P4/2PB1N1P/PP2QPP1/2KR3R w - - 1 14',
    'r2qr1k1/pp2ppbp/2p1bnp1/6B1/3P4/2PB1N1P/PP2QPP1/1K1R3R b - - 2 14',
]
ROOT_FEN = FENS[-1]


def _factory():
    """A recording fake engine: get_human_move_probs records (board fen,
    fens_chain) and returns a small legal distribution; _ponder_moves
    returns a legal response; the stockfish analyse returns one pv line."""
    class Stockfish:
        def analyse(self, board, limit=None, root_moves=None, multipv=None):
            legal = [m for m in board.legal_moves]
            if root_moves:
                legal = [m for m in root_moves if m in board.legal_moves] or legal
            mv = legal[0] if legal else None
            return {"pv": [mv] if mv is not None else [],
                    "score": chess.engine.PovScore(chess.engine.Cp(10),
                                                   board.turn)}

    eng = types.SimpleNamespace(
        input_info={"fens": list(FENS), "side": chess.BLACK,
                    "self_initial_time": 60, "self_clock_times": [30],
                    "opp_clock_times": [30], "last_moves": []},
        _fen_history=list(FENS), log="", mood="confident",
        playing_level=3, eval_noise_scale=0.75, game_ponder_width=None,
        stockfish_engine=Stockfish(), ponder_stockfish_engine=Stockfish(),
        gethuman=[], reeval=[])
    eng.current_fen_chain = lambda: list(eng._fen_history)
    eng.get_human_move_probs = (
        lambda board=None, prev_board=None, prev_prev_board=None, log=True,
        fens_chain=None:
        eng.gethuman.append((board.fen(), fens_chain)) or
        {m.uci(): 1.0 for m in list(board.legal_moves)[:6]})
    eng._ponder_moves = (
        lambda board, move_ucis, search_width, prev_board=None, log=True,
        use_ponder=False, fens_chain=None:
        {f"{m}": [str(next(iter(board.legal_moves))), 1]
         for m in move_ucis})
    eng._recursive_ponder = (
        lambda board, move_uci, no_root_moves, depth, prev_board=None,
        limit=None, use_ponder=False, fens_chain=None:
        eng.reeval.append((board.fen(), move_uci, limit, fens_chain)) or [0, 1])
    eng._re_evaluate = (
        lambda board, moves, no_root_moves, depth=0, prev_board=None,
        limit=None, use_ponder=False, fens_chain=None:
        eng.reeval.append((board.fen(), list(moves), depth, fens_chain)) or
        {m: [0, 1] for m in moves})
    return eng


def _push(board, uci):
    b = board.copy()
    b.push_uci(uci)
    return b


class TestContextWithExplicitChain(unittest.TestCase):

    def test_lookahead_node_gets_full_history_from_chain(self):
        """A depth-2 look-ahead node with the threaded chain sees 4 moves
        and both previous boards, the same as the root."""
        eng = _factory()
        root = chess.Board(ROOT_FEN)
        after = _push(root, 'e8f8')
        reply = _push(after, 'g2g4')
        chain = FENS + [after.fen(), reply.fen()]
        ctx = _context_for(eng, reply, prev_board=after, fens_chain=chain)
        self.assertEqual(len(ctx.hist), 4)
        self.assertIsNotNone(ctx.prev_board)
        self.assertIsNotNone(ctx.prev_prev_board)
        # without a chain the same look-ahead node only gets the last move(s)
        ctx_plain = _context_for(eng, reply, prev_board=after)
        self.assertLess(len(ctx_plain.hist or []), 4)


class TestTraversalSeams(unittest.TestCase):

    def test_ponder_moves_extends_chain_by_the_pushed_board(self):
        eng = _factory()
        root = chess.Board(ROOT_FEN)
        ponderer.ponder_moves(eng, root, ['e8f8'], 2, log=False,
                              fens_chain=FENS)
        board_fen, chain = eng.gethuman[0]
        after = _push(root, 'e8f8')
        self.assertEqual(board_fen, after.fen())
        self.assertEqual(chain, FENS + [after.fen()])

    def test_re_evaluate_threads_chain_to_recursive_ponder(self):
        eng = _factory()
        ponderer.re_evaluate(eng, chess.Board(ROOT_FEN), ['e8f8', 'd8d7'], 2,
                             depth=2, fens_chain=FENS)
        self.assertEqual(len(eng.reeval), 2)
        for _, _, _, chain in eng.reeval:
            self.assertEqual(chain, FENS)

    def test_recursive_ponder_extends_chain_on_recursion(self):
        # depth > 1 without a limit takes the "not using limits" branch,
        # which recurses once the ponder_moves call returned a response.
        eng = _factory()
        root = chess.Board(ROOT_FEN)
        ponderer.recursive_ponder(eng, root, 'e8f8', 2, 3, fens_chain=FENS)
        # second call is the recursion on root + e8f8, whose chain appends it
        after = _push(root, 'e8f8')
        self.assertEqual(eng.reeval[0][0], after.fen())
        self.assertEqual(eng.reeval[0][3], FENS + [after.fen()])

    def test_ponder_threads_chain_into_human_probs_and_re_evaluate(self):
        eng = _factory()
        after = _push(chess.Board(ROOT_FEN), 'e8f8')
        chain = FENS + [after.fen()]
        ponderer.ponder(eng, after, time_allowed=2.0, search_width=2,
                        prev_board=chess.Board(ROOT_FEN), fens_chain=chain)
        self.assertTrue(eng.gethuman, "no human-prob call recorded")
        for board_fen, c in eng.gethuman:
            self.assertEqual(c[:-1], chain)
            self.assertEqual(c[-1], board_fen)
        self.assertTrue(eng.reeval, "no re_evaluate call recorded")
        for board_fen, moves, depth, c in eng.reeval:
            self.assertEqual(c[:-1], chain)
            self.assertEqual(c[-1], board_fen)


class TestTransformerModelHistoryThreading(unittest.TestCase):
    """The default transformer checkpoint gets the same 4-move history at a
    look-ahead (ponder / re-evaluation) node as at the root, via the threaded
    FEN chain, and the distribution actually changes with it."""

    WEIGHTS = "policy_tr_mixed_pin_e8.pt"

    @classmethod
    def setUpClass(cls):
        import os

        from common.platform_compat import REPO_ROOT
        path = os.path.join(str(REPO_ROOT), "models", "model_weights",
                            cls.WEIGHTS)
        if not os.path.isfile(path):
            raise unittest.SkipTest("transformer checkpoint not present")
        from engine import Engine
        cls.engine = Engine(log_file=None, prob_model=cls.WEIGHTS)
        cls.engine.input_info["fens"] = list(FENS)
        cls.engine.input_info["side"] = chess.BLACK
        cls.engine.input_info["last_moves"] = []
        cls.engine._fen_history = list(FENS)

    @classmethod
    def tearDownClass(cls):
        cls.engine.close_engines()

    def test_root_gets_four_moves_of_history(self):
        root = chess.Board(ROOT_FEN)
        ctx = _context_for(self.engine, root)
        self.assertEqual(len(ctx.hist), 4)

    def test_lookahead_node_gets_full_history_through_chain(self):
        root = chess.Board(ROOT_FEN)
        after = root.copy(); after.push_uci("e8f8")
        reply = after.copy(); reply.push_uci("g2g4")
        chain = FENS + [after.fen(), reply.fen()]
        ctx_chain = _context_for(self.engine, reply, prev_board=after,
                                 fens_chain=chain)
        ctx_plain = _context_for(self.engine, reply, prev_board=after)
        self.assertEqual(len(ctx_chain.hist), 4)
        self.assertLess(len(ctx_plain.hist or []), 4)
        # the last move in the threaded history is the move played into `reply`
        self.assertEqual(ctx_chain.hist[-1]["to"], chess.G4)

    def test_transformer_output_depends_on_history(self):
        root = chess.Board(ROOT_FEN)
        after = root.copy(); after.push_uci("e8f8")
        reply = after.copy(); reply.push_uci("g2g4")
        chain = FENS + [after.fen(), reply.fen()]
        p_chain = self.engine.get_human_move_probs(
            reply, prev_board=after, fens_chain=chain, log=False)
        p_plain = self.engine.get_human_move_probs(
            reply, prev_board=after, log=False)
        self.assertNotEqual(p_chain, p_plain)


if __name__ == "__main__":
    unittest.main()
