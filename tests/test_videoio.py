from smarthive.videoio import to_h264


def test_truncated_video_is_kept_instead_of_crashing(tmp_path):
    """A half-written file (e.g. the machine ran out of memory) must not stop a demo or a run."""
    bad = tmp_path / "broken.mp4"
    bad.write_bytes(b"not a video")
    out = to_h264(bad)
    assert out == bad
    assert bad.exists()
    assert not (tmp_path / "broken_h264.mp4").exists()
