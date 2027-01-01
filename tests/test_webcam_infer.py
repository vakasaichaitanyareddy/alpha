from src.webcam_infer import RollingMajorityVote, build_arg_parser


def test_rolling_vote_tracks_majority_and_ignores_missing_label():
    vote = RollingMajorityVote(window=3)

    assert vote.update(None) == "..."
    assert vote.update("A") == "A"
    assert vote.update("B") == "A"
    assert vote.update("B") == "B"
    assert vote.update(None) == "B"


def test_rolling_vote_reset_clears_history():
    vote = RollingMajorityVote(window=2)
    vote.update("A")
    vote.update("A")

    vote.reset()

    assert vote.update("B") == "B"


def test_parser_accepts_landmark_recording_options():
    args = build_arg_parser().parse_args(
        [
            "--model", "landmarks", "--camera", "0", "--smooth-window", "7",
            "--record-output", "demo.mp4", "--max-frames", "360",
        ]
    )

    assert args.record_output.name == "demo.mp4"
    assert args.max_frames == 360
