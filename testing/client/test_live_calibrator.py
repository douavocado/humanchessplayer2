"""Unit tests for auto_calibration.live_calibrator helpers and audit reporting."""

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from auto_calibration.coordinate_calculator import CoordinateCalculator
from auto_calibration.live_calibrator import (
    START_FEN,
    CaptureCoverage,
    LiveCalibrator,
    PlaythroughRecorder,
    build_missing_report,
    detect_chess_com_modal,
    detect_highlighted_move,
    detect_one_ply_from_start,
    detect_starting_position,
    digits_in_time,
    estimate_base_square_colours,
    iter_recorded_frames,
    parse_chess_com_modal_text,
    parse_clock_text,
    parse_result_text,
    resolve_replay_videos,
    write_sidecar,
)
from auto_calibration.offline_fitter import OfflineFitter, detect_digit_positions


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
        # chess.com omits leading zero on minutes < 10 ("1:45" shows 1, 4, 5 only)
        self.assertEqual(digits_in_time(105, leading_zero_minutes=False), {"1", "4", "5"})
        self.assertEqual(digits_in_time(59, leading_zero_minutes=False), {"0", "5", "9"})
        self.assertEqual(digits_in_time(600, leading_zero_minutes=False), {"0", "1"})

    def test_chess_com_modal_detection_and_text_parsing(self):
        self.assertEqual(parse_chess_com_modal_text("White Won\nby checkmate"), "white_win")
        self.assertEqual(parse_chess_com_modal_text("Black Won\non time"), "black_win")
        self.assertEqual(parse_chess_com_modal_text("You Won!", bottom_side="w"), "white_win")
        self.assertEqual(parse_chess_com_modal_text("You Won!", bottom_side="b"), "black_win")
        self.assertIsNone(parse_chess_com_modal_text("You Won!", bottom_side=None))
        self.assertEqual(parse_chess_com_modal_text("Draw\nby repetition"), "draw")
        self.assertEqual(parse_chess_com_modal_text("Game Aborted"), "aborted")
        self.assertIsNone(parse_chess_com_modal_text("1. e4 e5"))

        # Normal bright board has no dark centre modal
        board_img = _make_synthetic_board(step=80)
        board_box = {"x": 0, "y": 0, "size": 640}
        self.assertEqual(detect_chess_com_modal(board_img, board_box), (False, None))

        # Dark modal painted over board centre with white title text
        modal_frame = board_img.copy()
        modal_frame[200:440, 210:430] = (34, 36, 38)
        cv2.putText(
            modal_frame,
            "White Won",
            (250, 280),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (245, 245, 245),
            2,
            cv2.LINE_AA,
        )
        visible, label = detect_chess_com_modal(modal_frame, board_box)
        self.assertTrue(visible)
        self.assertEqual(label, "white_win")

    def test_build_missing_report_chess_com_skips_lichess_clock_states(self):
        cov = CaptureCoverage()
        cov.states = {"play": 3, "start1": 1}
        cov.has_start_fen = True
        cov.has_highlight_light = True
        cov.has_highlight_dark = True
        cov.digit_counts = {str(d): 2 for d in range(10)}
        fake_config = {
            "calibration_info": {"clock_states_detected": ["play", "start1"]},
            "coordinates": {"board": {"x": 0, "y": 0, "width": 800, "height": 800}},
            "digit_positions": {"d2_start": 0.2, "d2_end": 0.35},
        }
        critical, optional = build_missing_report(
            cov, fake_config, "nonexistent_profile_xyz", "chess_com"
        )
        joined_crit = "\n".join(critical)
        joined_opt = "\n".join(optional)
        self.assertNotIn("end1", joined_crit)
        self.assertNotIn("start2", joined_crit)
        self.assertNotIn("start2", joined_opt)
        self.assertNotIn("end2", joined_opt)
        self.assertIn("end1", joined_opt)
        self.assertNotIn("start2", cov.status_line(site="chess_com"))

    def test_chess_com_clock_estimation_uses_zero_offset(self):
        calc = CoordinateCalculator(
            board_detection={"x": 400, "y": 100, "size": 800},
            site="chess_com",
        )
        detected = {
            "bottom_clock": {"play": {"x": 1050, "y": 910, "width": 140, "height": 40}},
            "top_clock": {"play": {"x": 1050, "y": 50, "width": 140, "height": 40}},
        }
        estimated = calc.estimate_missing_clock_states(detected)
        for state, box in estimated["bottom_clock"].items():
            with self.subTest(clock="bottom", state=state):
                self.assertEqual(box["y"], 910)
        for state, box in estimated["top_clock"].items():
            with self.subTest(clock="top", state=state):
                self.assertEqual(box["y"], 50)

    def test_detect_digit_positions_handles_chess_com_dark_and_three_digit_clocks(self):
        def make_clock(text, bg, fg, add_icon=False):
            img = np.full((44, 160, 3), bg, dtype=np.uint8)
            if add_icon:
                cv2.circle(img, (18, 22), 9, fg, 2)
            cv2.putText(
                img,
                text,
                (45 if add_icon else 30, 34),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                fg,
                2,
                cv2.LINE_AA,
            )
            return img

        # Dark theme 3-digit ("0:59") -> d2..d4 only
        pos_dark_3 = detect_digit_positions(make_clock("0:59", (40, 38, 36), (210, 210, 210)))
        self.assertIsNotNone(pos_dark_3)
        self.assertNotIn("d1_start", pos_dark_3)
        self.assertTrue({"d2_start", "d3_start", "d4_start"}.issubset(pos_dark_3))

        # Dark theme 4-digit ("10:00") -> d1..d4
        pos_dark_4 = detect_digit_positions(make_clock("10:00", (40, 38, 36), (210, 210, 210)))
        self.assertIsNotNone(pos_dark_4)
        self.assertTrue({"d1_start", "d2_start", "d3_start", "d4_start"}.issubset(pos_dark_4))

        # Active clock with leading stopwatch icon + 3 digits -> excludes icon (d2..d4 only)
        pos_icon = detect_digit_positions(
            make_clock("0:59", (245, 245, 245), (35, 35, 35), add_icon=True)
        )
        self.assertIsNotNone(pos_icon)
        self.assertNotIn("d1_start", pos_icon)
        self.assertTrue({"d2_start", "d3_start", "d4_start"}.issubset(pos_icon))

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
