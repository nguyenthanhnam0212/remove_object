import cv2
import numpy as np

import inpaint


def scene(h=600, w=900):
    """Smooth gradient with a red disc on it."""
    y, x = np.mgrid[0:h, 0:w]
    clean = np.dstack([60 + 60 * x / w, 120 + 60 * y / h, np.full((h, w), 150.0)]).astype(np.uint8)
    image = clean.copy()
    cv2.circle(image, (450, 300), 60, (220, 20, 20), -1)
    return clean, image


def test_box_selects_object_and_lama_removes_it():
    clean, image = scene()
    mask = inpaint.select_box(image, 540, 390, 360, 210)  # dragged bottom-right to top-left
    disc = (image != clean).any(axis=2)
    assert mask[disc].all()
    assert mask.sum() < 1.5 * disc.sum()

    result = inpaint.remove(image, mask)
    assert result.shape == image.shape
    assert np.abs(result[disc].astype(int) - clean[disc]).mean() < 12
    far = ~cv2.dilate(mask.astype(np.uint8), np.ones((21, 21))).astype(bool)
    assert (result[far] == image[far]).all()


def test_edges_two_objects_and_non_square_small_image():
    clean, _ = scene(200, 300)
    image = clean.copy()
    mask = np.zeros((200, 300), bool)
    mask[0:40, 0:40] = mask[150:200, 250:300] = True
    image[mask] = (220, 20, 20)
    result = inpaint.remove(image, mask)
    assert result.shape == image.shape
    assert np.abs(result[mask].astype(int) - clean[mask]).mean() < 20


def test_box_edge_cases_do_not_crash():
    _, image = scene()
    assert inpaint.select_box(image, 10, 10, 12, 12).sum() == 4
    assert inpaint.select_box(image, -50, -50, 5000, 5000).any()
    assert inpaint.select_box(np.full((100, 100, 3), 90, np.uint8), 20, 20, 80, 80).any()


def test_tiny_image_and_crop_larger_than_model_input():
    clean, _ = scene(20, 30)
    mask = np.zeros((20, 30), bool)
    mask[5:12, 5:12] = True
    assert inpaint.remove(clean, mask).shape == clean.shape

    clean, _ = scene(1300, 1701)
    image, mask = clean.copy(), np.zeros((1300, 1701), bool)
    mask[300:1000, 500:1200] = True
    image[mask] = (220, 20, 20)
    result = inpaint.remove(image, mask)
    assert np.abs(result[mask].astype(int) - clean[mask]).mean() < 25
