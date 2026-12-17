"""Objective-C object lifetime: wrappers release their objects, pools drain."""

import gc
import subprocess
import sys

import pytest
import pymetal as pm


@pytest.fixture
def device():
    return pm.create_system_default_device()


def run_isolated(code, timeout=60):
    """Run code in a fresh interpreter, so peak RSS and hangs stay contained."""
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=timeout
    )
    assert result.returncode == 0, result.stderr
    return result.stdout


def test_uncommitted_command_buffers_are_released():
    # A queue allows 64 live command buffers; the 65th call blocks if they leak.
    out = run_isolated(
        "import pymetal as pm\n"
        "q = pm.create_system_default_device().new_command_queue()\n"
        "for _ in range(200): q.command_buffer()\n"
        "print('ok')\n",
        timeout=30,
    )
    assert out.strip() == "ok"


def test_buffer_memory_is_released(device):
    size = 64 << 20
    gc.collect()
    baseline = device.current_allocated_size
    buf = device.new_buffer(size, pm.ResourceStorageModeShared)
    assert device.current_allocated_size >= baseline + size
    del buf
    gc.collect()
    assert device.current_allocated_size < baseline + size


def test_autoreleased_strings_are_drained():
    # 20000 labels of 4 KiB is about 80 MiB if the NSStrings are never drained.
    out = run_isolated(
        "import resource, pymetal as pm\n"
        "q = pm.create_system_default_device().new_command_queue()\n"
        "rss = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss\n"
        "for _ in range(1000): q.label = 'x' * 4096\n"
        "r0 = rss()\n"
        "for _ in range(20000): q.label = 'x' * 4096\n"
        "print(rss() - r0)\n"
    )
    growth_mib = int(out) / 2**20  # ru_maxrss is in bytes on macOS
    assert growth_mib < 20


def test_child_object_outlives_parent_wrapper():
    rpd = pm.RenderPassDescriptor.render_pass_descriptor()
    attachment = rpd.color_attachment(0)
    del rpd
    gc.collect()
    attachment.load_action = pm.LoadAction.Clear
    assert attachment.load_action == pm.LoadAction.Clear


def test_returned_object_reuses_existing_wrapper(device):
    queue = device.new_command_queue()
    assert queue.device is device
