"""Regression fixture for confirmation from a nonempty blank image."""

from types import SimpleNamespace

from swarmsar.perception.vision.simulated_detector import YoloDetector


def test_blank_camera_frame_cannot_confirm_a_nearby_victim():
    # Match the mission call's coincident DoA and camera yaw. A valid buffer
    # has no visible person, even when the simulator supplies a nearby target.
    frame = SimpleNamespace(
        width=64,
        height=64,
        image_data_uint8=bytes(64 * 64 * 4),
    )

    confirmed, confidence = YoloDetector().process_frame(
        image_response=frame,
        distance_to_target=4.0,
        doa_angle_rad=0.0,
        camera_yaw_rad=0.0,
    )

    assert not confirmed, f"Blank image was accepted with confidence {confidence}"
