import pytest

from hwa.tools import Registry
from tests.fakes import FakeContext, build_root, default_outputs


@pytest.fixture
def make_ctx(tmp_path):
    def _make(dmidecode="dmidecode_memory.txt", battery=True, drop=()):
        outs = default_outputs(dmidecode)
        for k in drop:
            outs.pop(k, None)
        return FakeContext(build_root(tmp_path, battery), outs)
    return _make


@pytest.fixture
def ctx(make_ctx):
    return make_ctx()


@pytest.fixture
def reg(ctx):
    return Registry(ctx)
