# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

"""pytest 配置：把项目根/src 加入 sys.path（使 `import itebd` 可用）+ 注册 slow marker。"""

import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SRC = os.path.join(_ROOT, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "slow: 长退火对拍测试（校检1/2/4/5 与主结果；快速模式用 -m 'not slow'）",
    )
