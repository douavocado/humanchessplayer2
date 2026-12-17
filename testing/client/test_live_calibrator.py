"""Unit tests for auto_calibration.live_calibrator helpers and audit reporting."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from auto_calibration.live_calibrator import (
    START_FEN,
    CaptureCoverage,
    LiveCalibrator,
    PlaythroughRecorder,
    build_missing_report,
    detect_highlighted_move,
    detect_one_ply_from_start,
    detect_starting_position,
    digits_in_time,
    estimate_base_square_colours,
    iter_recorded_frames,
    parse_clock_text,
    parse_result_text,
    resolve_replay_videos,
    write_sidecar,
)
from auto_calibration.offline_fitter import OfflineFitter


def _make_synthetic_board(
    step: int = 80,
    light_bgr=(210, 238, 238),
    dark_bgr=(86, 150, 118),
    hl_light_bgr=(111, 246, 246),
    hl_dark_bgr=(68, 203, 186),
    pieces=None,
    highlights=None,
) -> np.ndarray:
    """Build a synthetic 8x8 BGR board.

    ``pieces`` maps ``(row, col) -> 'w' | 'b'``.
    ``highlights`` is a set of ``(row, col)`` squares painted with highlight colours.
    """
    board = np.zeros((step * 8, step * 8, 3), dtype=np.uint8)
    pieces = pieces or {}
    highlights = highlights or set()

    for r in range(8):
        for c in range(8):
            is_light = (r + c) % 2 == 0
            if (r, c) in highlights:
                col = hl_light_bgr if is_light else hl_dark_bgr
            else:
                col = light_bgr if is_light else dark_bgr
            board[r * step:(r + 1) * step, c * step:(c + 1) * step] = col

            if (r, c) in pieces:
                p_col = (245, 245, 245) if pieces[(r, c)] == "w" else (30, 30, 30)
                m = step // 4
                board[
                    r * step + m:(r + 1) * step - m,
                    c * step + m:(c + 1) * step - m,
                ] = p_col
                # Thin dark outline around white pieces like real chess sets
                if pieces[(r, c)] == "w":
                    board[r * step + m:r * step + m + 2, c * step + m:(c + 1) * step - m] = (20, 20, 20)
    return board


class TestLiveCalibratorHelpers(unittest.TestCase):
    def test_detect_starting_position_white_and_black_bottom(self):
        white_pieces = {
            **{(r, c): "b" for r in (0, 1) for c in range(8)},
            **{(r, c): "w" for r in (6, 7) for c in range(8)},
        }
        black_pieces = {
            **{(r, c): "w" for r in (0, 1) for c in range(8)},
            **{(r, c): "b" for r in (6, 7) for c in range(8)},
        }
        self.assertEqual(detect_starting_position(_make_synthetic_board(pieces=white_pieces)), "w")
        self.assertEqual(detect_starting_position(_make_synthetic_board(pieces=black_pieces)), "b")

        # After e2-e4 it is no longer the starting position, but IS one ply from start
        after_e4 = dict(white_pieces)
        del after_e4[(6, 4)]
        after_e4[(4, 4)] = "w"
        board_e4 = _make_synthetic_board(pieces=after_e4, highlights={(6, 4), (4, 4)})
        self.assertIsNone(detect_starting_position(board_e4))
        self.assertTrue(detect_one_ply_from_start(board_e4))

    def test_detect_highlighted_move(self):
        base_board = _make_synthetic_board()
        base_l, base_d = estimate_base_square_colours(base_board)

        # e2 (row 6, col 4 -> light) to e4 (row 4, col 4 -> light? Wait: 6+4=10 light, 4+4=8 light)
        # Use e2 (row 6, col 4 -> light) to e3 (row 5, col 4 -> dark) to test both light & dark
        moved_board = _make_synthetic_board(highlights={(6, 4), (5, 4)})
        mv, hl_l, hl_d = detect_highlighted_move(moved_board, base_l, base_d, bottom="w")
        self.assertIsNotNone(mv)
        self.assertEqual({mv[:2], mv[2:]}, {"e2", "e3"})
        self.assertTrue(hl_l)
        self.assertTrue(hl_d)

        # No highlights -> None
        mv_none, hl_l2, hl_d2 = detect_highlighted_move(base_board, base_l, base_d, bottom="w")
        self.assertIsNone(mv_none)
        self.assertFalse(hl_l2)
        self.assertFalse(hl_d2)

    def test_parse_clock_text(self):
        self.assertEqual(parse_clock_text("01:00"), 60)
        self.assertEqual(parse_clock_text("0:59"), 59)
        self.assertEqual(parse_clock_text("03:45\n"), 225)
        self.assertEqual(parse_clock_text("00:10"), 10)
        # Tenths-of-a-second format (Lichess "Show tenths always" or <10s)
        self.assertEqual(parse_clock_text("00:38.1\n"), 38)
        self.assertEqual(parse_clock_text("00:34.0"), 34)
        self.assertEqual(parse_clock_text("0:08.4"), 8)
        self.assertEqual(parse_clock_text("00:00.0"), 0)
        self.assertIsNone(parse_clock_text("garbage"))
        self.assertIsNone(parse_clock_text("01:75"))
        self.assertIsNone(parse_clock_text("2019"))

    def test_parse_result_text(self):
        self.assertEqual(parse_result_text("1-0\nWhite is victorious"), "white_win")
        self.assertEqual(parse_result_text("0-1\nWhite resigned"), "black_win")
        self.assertEqual(parse_result_text("1/2-1/2\nDraw by repetition"), "draw")
        self.assertEqual(parse_result_text("Stalemate"), "draw")
        self.assertIsNone(parse_result_text("1. e4 e5 2. Nf3 Nc6"))

    def test_sidecar_roundtrip_with_offline_fitter(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            fitter = OfflineFitter(tmp_dir, profile_name="test_prof")

            # Start frame with FEN
            start_img = tmp_dir / "start1_001.png"
            start_img.write_bytes(b"")
            write_sidecar(start_img, fen=START_FEN, top_time=60, bottom_time=60, side="w")
            gt_start = fitter._load_ground_truth(str(start_img))
            self.assertEqual(gt_start["fen"], START_FEN)
            self.assertEqual(gt_start["top_time"], 60)
            self.assertEqual(gt_start["bottom_time"], 60)
            self.assertEqual(gt_start["side"], "w")

            # Play frame WITHOUT FEN — line 1 must stay empty so top_time isn't eaten as FEN
            play_img = tmp_dir / "play_002.png"
            play_img.write_bytes(b"")
            write_sidecar(play_img, fen=None, top_time=54, bottom_time=47, side="w", move="e2e3")
            gt_play = fitter._load_ground_truth(str(play_img))
            self.assertEqual(gt_play["fen"], "")
            self.assertEqual(gt_play["top_time"], 54)
            self.assertEqual(gt_play["bottom_time"], 47)
            self.assertEqual(gt_play["move"], "e2e3")

            # Coverage loader picks up existing captures for incremental resume
            cov = CaptureCoverage()
            cov.load_existing(tmp_dir)
            self.assertTrue(cov.has_start_fen)
            self.assertEqual(cov.states.get("start1"), 1)
            self.assertEqual(cov.states.get("play"), 1)
            self.assertTrue(cov.has_highlight_light)
            self.assertTrue(cov.has_highlight_dark)
            self.assertTrue({"0", "4", "5", "7"}.issubset({d for d, c in cov.digit_counts.items() if c > 0}))

    def test_build_missing_report_flags_gaps(self):
        cov = CaptureCoverage()
        cov.states = {"play": 2}
        cov.digit_counts = {str(d): (1 if d in (0, 1, 5) else 0) for d in range(10)}
        fake_config = {
            "calibration_info": {"clock_states_detected": ["play"]},
            "coordinates": {"board": {"x": 0, "y": 0, "width": 800, "height": 800}},
            "digit_positions": {"d1_start": 0.0, "d1_end": 0.2},
        }
        critical, optional = build_missing_report(cov, fake_config, "nonexistent_profile_xyz", "lichess")
        joined_crit = "\n".join(critical)
        joined_opt = "\n".join(optional)
        self.assertIn("start1", joined_crit)
        self.assertIn("end1", joined_crit)
        self.assertIn("piece templates", joined_crit)
        self.assertIn("Clock digits not directly captured", joined_opt)
        self.assertIn("highlight_light", joined_opt)
        self.assertIn("result template", joined_opt)

    def test_digits_in_time(self):
        self.assertEqual(digits_in_time(60), {"0", "1"})
        self.assertEqual(digits_in_time(12 * 60 + 39), {"1", "2", "3", "9"})

    def test_lossless_record_and_replay_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            vid_path = tmp_dir / "rec" / "session_01.mkv"

            f1 = _make_synthetic_board(step=32)
            f2 = _make_synthetic_board(step=32, highlights={(6, 4), (5, 4)})
            rec = PlaythroughRecorder(vid_path, fps=2.5)
            rec.write(f1, timestamp=100.0)
            rec.write(f2, timestamp=100.45)
            count = rec.close()
            self.assertEqual(count, 2)
            self.assertTrue(vid_path.exists())
            self.assertTrue(vid_path.with_suffix(".meta.json").exists())

            # Directory & single-file discovery
            self.assertEqual(resolve_replay_videos(vid_path), [vid_path])
            self.assertEqual(resolve_replay_videos(vid_path.parent), [vid_path])

            # Bit-exact frame + timestamp round-trip
            frames = list(iter_recorded_frames(vid_path))
            self.assertEqual(len(frames), 2)
            self.assertAlmostEqual(frames[0][0], 0.0, places=3)
            self.assertAlmostEqual(frames[1][0], 0.45, places=3)
            self.assertTrue(np.array_equal(f1, frames[0][1]))
            self.assertTrue(np.array_equal(f2, frames[1][1]))

            # Headless LiveCalibrator in replay mode never constructs screen capture
            out_dir = tmp_dir / "out"
            cal = LiveCalibrator(
                profile="replay_test",
                output_dir=out_dir,
                auto_fit=False,
                visualise=False,
                replay=vid_path.parent,
            )
            self.assertIsNone(cal.capture)
            self.assertIsNone(cal.recorder)
            cal.run()


if __name__ == "__main__":
    unittest.main()
