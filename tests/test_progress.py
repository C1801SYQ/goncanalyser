from ui.progress import JobDialog, PieProgress, _clock


def test_pie_tracks_progress(qapp):
    pie = PieProgress()
    assert pie.isHidden(), "an idle job must not leave a pie in the status bar"
    pie.track(0, 100)
    assert pie.isVisible() and "0/100" in pie.toolTip()
    pie.track(25, 100, "optimising")
    pie.close()
    assert "25/100" in pie.toolTip() and "25%" in pie.toolTip(), pie.toolTip()


def test_pie_paints_boundary_values(qapp):
    pie = PieProgress()
    for done, total in ((0, 0), (0, 10), (10, 10), (7, 3)):
        pie.track(done, total)
        pie.render(pie.grab())  # forces paintEvent, which is where the maths is
    pie.close()


def test_pie_click_requests_window(qapp):
    pie = PieProgress()
    seen = []
    pie.clicked.connect(lambda: seen.append(True))
    pie.mousePressEvent(None)
    assert seen, "clicking the pie must ask for the window back"


def test_job_dialog_can_be_reopened(qapp):
    dialog = JobDialog(None, "Optimising", "a search")
    assert not dialog.isModal(), "a job window must not block the workspace"
    dialog.track(3, 60, "trial 3/60")
    assert dialog.bar.maximum() == 60 and dialog.bar.value() == 3
    assert "elapsed" in dialog.detail.text()

    dialog.show()
    dialog.close()  # the X, not the button
    assert dialog.isHidden(), "closing must hide"
    dialog.show()
    assert dialog.isVisible(), "and it must come back"
    dialog.close()


def test_only_cancel_stops_job(qapp):
    dialog = JobDialog(None, "Optimising", "a search")
    dialog.show()
    stops = []
    dialog.cancelled.connect(lambda: stops.append(True))
    dialog.hide()
    assert not stops, "hiding must not stop the job"

    dialog.cancel.click()
    assert stops == [True] and dialog.stopping
    assert not dialog.cancel.isEnabled(), "cancel must not be clickable twice"
    assert "stopping" in dialog.detail.text()

    # Ticks already in flight when Cancel was pressed must not paint over it.
    dialog.track(4, 60, "trial 4/60")
    assert "stopping" in dialog.detail.text(), dialog.detail.text()


def test_elapsed_time_units():
    assert _clock(9) == "9s" and _clock(75) == "1m 15s" and _clock(3700) == "1h 01m"
