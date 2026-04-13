from __future__ import annotations

import torch


def _bev_index(x_m: float, y_m: float, *, bev_range: float = 50.0, resolution: float = 0.5) -> tuple[int, int]:
    col = int((x_m + bev_range) / resolution)
    row = int((y_m + bev_range) / resolution)
    return row, col


def test_project_points_to_bev_places_points_in_expected_cells():
    from bev_wan.data.lidar_bev_projection import project_points_to_bev

    points = torch.tensor(
        [
            [0.0, 0.0, 1.5],
            [10.0, -10.0, 2.0],
            [-12.5, 7.5, 0.75],
        ],
        dtype=torch.float32,
    )

    bev = project_points_to_bev(points, bev_range=50.0, resolution=0.5, grid_size=200)

    assert bev.shape == (1, 200, 200)
    center_row, center_col = _bev_index(0.0, 0.0)
    front_right_row, front_right_col = _bev_index(10.0, -10.0)
    rear_left_row, rear_left_col = _bev_index(-12.5, 7.5)
    assert torch.isclose(bev[0, center_row, center_col], torch.tensor(1.5))
    assert torch.isclose(bev[0, front_right_row, front_right_col], torch.tensor(2.0))
    assert torch.isclose(bev[0, rear_left_row, rear_left_col], torch.tensor(0.75))


def test_project_points_to_bev_keeps_max_height_per_cell():
    from bev_wan.data.lidar_bev_projection import project_points_to_bev

    points = torch.tensor(
        [
            [1.0, 1.0, 0.5],
            [1.0, 1.0, 2.5],
            [1.0, 1.0, 1.25],
        ],
        dtype=torch.float32,
    )

    bev = project_points_to_bev(points, bev_range=50.0, resolution=0.5, grid_size=200)
    row, col = _bev_index(1.0, 1.0)

    assert torch.isclose(bev[0, row, col], torch.tensor(2.5))
    assert bev.count_nonzero() == 1
