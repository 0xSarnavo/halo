import pytest
from worlds.eval.launch_item_eval import ADAPTER_NAME, BASE_MODEL, build_server_command, resolve_adapter


def test_base_and_adapter_share_every_server_flag():
    base = build_server_command(None, 8000)
    ours = build_server_command("/adapters/run-a", 8000)
    assert ours[: len(base)] == base
    assert ours[len(base) :] == ["--lora-modules", f"{ADAPTER_NAME}=/adapters/run-a"]


def test_base_model_has_no_adapter():
    assert resolve_adapter("base") is None
    assert resolve_adapter(BASE_MODEL) is None


def test_a_folder_without_weights_is_refused(tmp_path):
    with pytest.raises(FileNotFoundError):
        resolve_adapter(str(tmp_path))
