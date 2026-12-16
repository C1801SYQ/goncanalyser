import pytest
from PyQt6.QtCore import QPoint, QSize, Qt

from ui.viewer import Viewer


@pytest.fixture
def viewer(qapp):
    viewer = Viewer()
    # The layout minimum would silently clamp the resizes below and make every
    # expected number wrong; the mapping itself is what is under test here.
    viewer.setMinimumSize(0, 0)
    return viewer


def test_horizontal_letterbox(viewer):
    viewer.resize(800, 300)
    viewer.source_size = QSize(400, 300)  # scale 1.0, ox = 200, oy = 0
    assert viewer.to_image(QPoint(200, 0)) == QPoint(0, 0), viewer.to_image(QPoint(200, 0))
    assert viewer.to_image(QPoint(300, 150)) == QPoint(100, 150)
    # Off the edges clamps into the image rather than going negative or over.
    assert viewer.to_image(QPoint(0, 0)) == QPoint(0, 0)
    assert viewer.to_image(QPoint(799, 299)) == QPoint(399, 299)


def test_vertical_letterbox(viewer):
    viewer.resize(400, 600)
    viewer.source_size = QSize(400, 300)  # scale 1.0, ox = 0, oy = 150
    assert viewer.to_image(QPoint(0, 150)) == QPoint(0, 0), viewer.to_image(QPoint(0, 150))
    assert viewer.to_image(QPoint(40, 190)) == QPoint(40, 40)


def test_scaled_coordinates(viewer):
    viewer.resize(600, 150)
    viewer.source_size = QSize(400, 300)  # scale 0.5, ox = 200, oy = 0
    assert viewer.to_image(QPoint(200, 0)) == QPoint(0, 0)
    assert viewer.to_image(QPoint(300, 50)) == QPoint(200, 100)


def test_coordinates_stay_on_image(viewer):
    viewer.source_size = QSize(400, 300)
    for w, h in ((800, 300), (400, 600), (600, 150), (137, 991)):
        viewer.resize(w, h)
        for px, py in ((0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1), (w // 2, h // 2)):
            got = viewer.to_image(QPoint(px, py))
            assert 0 <= got.x() < 400 and 0 <= got.y() < 300, (w, h, px, py, got)


def test_empty_viewer_cannot_arm(viewer):
    viewer.source_size = QSize(0, 0)
    assert viewer.to_image(QPoint(10, 10)) == QPoint(0, 0)
    viewer.arm(True)
    assert not viewer.armed, "arming with no frame loaded should not take"


def test_double_click_only_opens_empty_viewer(viewer):
    from PyQt6.QtCore import QEvent, QPointF
    from PyQt6.QtGui import QMouseEvent

    asks = []
    viewer.open_requested.connect(lambda: asks.append(1))

    def double_click() -> None:
        viewer.mouseDoubleClickEvent(
            QMouseEvent(
                QEvent.Type.MouseButtonDblClick,
                QPointF(10, 10),
                Qt.MouseButton.LeftButton,
                Qt.MouseButton.LeftButton,
                Qt.KeyboardModifier.NoModifier,
            )
        )

    double_click()
    assert asks == [1], "double-click on the empty placeholder should ask to open"
    viewer.source_size = QSize(400, 300)
    double_click()
    assert asks == [1], "double-click over a loaded frame should not open a dialog"
