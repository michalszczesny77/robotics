import pytest

from robotics.envs.so101.config import load_config

from .fixtures import CAM_VS_TOUCH, load_rgb, load_script_twin, read_samples, require


@pytest.fixture(scope="session")
def cfg():
    config = load_config()
    require(config["twin"]["model_path"])
    return config


@pytest.fixture(scope="session")
def twin(cfg):
    return load_script_twin(cfg)


@pytest.fixture(scope="session")
def table_z(cfg):
    return float(cfg["twin"].get("table_z", 0.0))


@pytest.fixture(scope="session")
def top_cam(cfg):
    from robotics.envs.so101.calibration import extrinsics_path, intrinsics_path
    from robotics.envs.so101.perception import load_camera

    require(intrinsics_path(cfg, "top"))
    require(extrinsics_path(cfg, "top"))
    return load_camera(cfg)


@pytest.fixture(scope="session")
def wrist_cam(cfg):
    from robotics.envs.so101.calibration import extrinsics_path, intrinsics_path
    from robotics.envs.so101.wrist_refine import load_wrist_camera

    require(intrinsics_path(cfg, "wrist"))
    require(extrinsics_path(cfg, "wrist"))
    return load_wrist_camera(cfg)


@pytest.fixture(scope="session")
def top_samples():
    cache = {}

    def get(dataset):
        if dataset not in cache:
            cache[dataset] = read_samples(CAM_VS_TOUCH / dataset)
        return cache[dataset]

    return get


@pytest.fixture(scope="session")
def top_detection(top_cam, twin, table_z, top_samples):
    """Live top-camera path on the first recorded frame of a sample (RGB in, BGR out), cached."""
    from robotics.envs.so101 import perception

    cache = {}

    def detect(dataset, index):
        key = (dataset, index)
        if key not in cache:
            sample = top_samples(dataset)[index]
            rgb = load_rgb(CAM_VS_TOUCH / dataset / sample["images"][0])
            bgr = perception.live_frame_to_bgr(rgb, top_cam)
            cache[key] = perception.detect_scene(
                bgr, top_cam, twin, perception.home_joints_dict(twin), table_z
            )
        return cache[key]

    return detect
