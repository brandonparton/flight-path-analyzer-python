import numpy as np
import pandas as pd
import pytest

from flight_analyzer.trajectory import project_track


def test_cross_dateline_forecast_does_not_use_target_fix():
    frame = pd.DataFrame(
        {
            "time": [0, 5, 10, 15],
            "latitude": [0, 0, 0, 0],
            "longitude": [179.8, 179.9, -180, -179.9],
        }
    )
    expected = project_track(frame, 5)
    assert expected.horizontal_residual_nm.dropna().max() < 1e-9
    assert expected.expected_longitude.iloc[-1] == pytest.approx(-179.9)
    frame.loc[2, ["latitude", "longitude"]] = [np.nan, -171]
    changed = project_track(frame, 5)
    assert abs(changed.expected_longitude.iloc[2]) == pytest.approx(180)
    assert np.isnan(changed.horizontal_residual_nm.iloc[2])
    assert np.isnan(changed.expected_latitude.iloc[3])


def test_stale_fix_stationary_and_absent_channels():
    frame = pd.DataFrame({"time": [0, 20, 25, 30], "latitude": [10] * 4, "longitude": [20] * 4})
    result = project_track(frame, 5)
    assert result.expected_latitude.iloc[:3].isna().all()
    assert result.expected_latitude.iloc[3] == pytest.approx(10)
    assert project_track(frame[["time"]], 5).isna().all().all()
    with pytest.raises(ValueError, match="positive"):
        project_track(frame, 0)
