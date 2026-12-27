"""YOLO mask conversion tests that do not load weights or run inference."""

import numpy as np
import pytest
from types import SimpleNamespace

from analyzer import yolo_segment
from analyzer.yolo_segment import masks_to_label_mask


def test_higher_confidence_instance_owns_overlapping_pixels():
    masks = np.zeros((2, 5, 7), dtype=np.uint8)
    masks[0, 1:4, 1:5] = 1  # lower confidence, left side
    masks[1, 1:4, 3:6] = 1  # higher confidence, overlapping right side
    labels = masks_to_label_mask(masks, [0.4, 0.9], (5, 7))

    assert labels.dtype == np.int32
    assert labels[2, 3] == 1  # overlap belongs to the higher-confidence instance
    assert labels[2, 1] == 2
    assert labels[2, 5] == 1
    assert set(np.unique(labels)) == {0, 1, 2}


def test_empty_detections_return_zero_label_mask():
    labels = masks_to_label_mask(np.empty((0, 5, 7)), [], (5, 7))
    assert labels.shape == (5, 7)
    assert labels.dtype == np.int32
    assert not np.any(labels)


def test_yolo_prediction_requests_retina_masks_and_configured_limits(monkeypatch):
    class FakeTensor:
        def __init__(self, data):
            self.data = np.asarray(data)

        def detach(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return self.data

    class FakeModel:
        def predict(self, **kwargs):
            self.kwargs = kwargs
            result = SimpleNamespace(
                masks=SimpleNamespace(data=FakeTensor(np.ones((1, 4, 5), dtype=np.float32))),
                boxes=SimpleNamespace(conf=FakeTensor([0.8])),
            )
            return [result]

    model = FakeModel()
    monkeypatch.setattr(yolo_segment, "_load_model", lambda path: model)
    image = np.zeros((4, 5, 3), dtype=np.uint8)
    masks, confidences = yolo_segment.predict_yolo_masks(
        image, "local.pt", 0.2, 0.6, 512, 2400
    )
    assert masks.shape == (1, 4, 5)
    assert confidences.tolist() == [pytest.approx(0.8)]
    assert model.kwargs["retina_masks"] is True
    assert model.kwargs["max_det"] == 2400
    np.testing.assert_array_equal(model.kwargs["source"][0, 0], [0, 0, 0])


def test_yolo_prediction_handles_no_detections(monkeypatch):
    model = SimpleNamespace(predict=lambda **kwargs: [SimpleNamespace(masks=None)])
    monkeypatch.setattr(yolo_segment, "_load_model", lambda path: model)
    image = np.zeros((4, 5, 3), dtype=np.uint8)
    masks, confidences = yolo_segment.predict_yolo_masks(image, "local.pt")
    assert masks.shape == (0, 4, 5)
    assert confidences.size == 0


def test_confidence_threshold_filters_masks_and_resizes_them():
    masks = np.ones((2, 2, 3), dtype=np.float32)
    labels = masks_to_label_mask(masks, [0.2, 0.8], (4, 6), confidence_threshold=0.5)
    assert labels.shape == (4, 6)
    assert int(labels.max()) == 1
    assert np.all(labels == 1)


@pytest.mark.parametrize(
    "args",
    [
        (np.zeros((2, 4, 4)), [0.5], (4, 4)),
        (np.zeros((1, 4, 4)), [float("nan")], (4, 4)),
        (np.zeros((1, 4, 4)), [0.5], (0, 4)),
        (np.zeros((1, 4, 4)), [0.5], (4, 4), 1.5),
    ],
)
def test_mask_converter_rejects_invalid_inputs(args):
    with pytest.raises(ValueError):
        masks_to_label_mask(*args)
