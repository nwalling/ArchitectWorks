

def test_image_size_from_the_header(tmp_path):
    import cv2
    import numpy as np

    from architectworks.cli import image_size

    img = np.zeros((30, 50, 3), np.uint8)
    cv2.imwrite(str(tmp_path / "a.jpg"), img)
    cv2.imwrite(str(tmp_path / "a.png"), img)
    assert image_size(tmp_path / "a.jpg") == [50, 30]
    assert image_size(tmp_path / "a.png") == [50, 30]
    assert image_size(tmp_path / "missing.jpg") is None
