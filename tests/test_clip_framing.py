import wave
from unittest.mock import Mock

import numpy as np
import pytest

from openwakeword import Model


@pytest.mark.parametrize("length", [0, 1279, 1280, 1281, 2560])
def test_predict_clip_processes_every_complete_frame(length):
    audio = np.arange(length, dtype=np.int16)
    model = Mock(spec=Model)

    predictions = Model.predict_clip(model, audio, padding=0)

    assert len(predictions) == length // 1280
    for index, call in enumerate(model.predict.call_args_list):
        np.testing.assert_array_equal(call.args[0], audio[index * 1280:(index + 1) * 1280])


def test_collect_positive_features_from_last_complete_frame(tmp_path):
    audio = np.zeros(2560, dtype=np.int16)
    path = str(tmp_path / "clip.wav")
    with wave.open(path, "wb") as output:
        output.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        output.writeframes(audio.tobytes())

    model = Mock(spec=Model)
    model.predict.side_effect = [{"wake": 0.1}, {"wake": 0.9}]
    model.get_parent_model_from_label.return_value = "wake"
    model.model_inputs = {"wake": 1}
    model.preprocessor = Mock()
    model.preprocessor.get_features.return_value = np.array([[42]])

    features = Model._get_positive_prediction_frames(model, path)
    np.testing.assert_array_equal(features["wake"], [[42]])
