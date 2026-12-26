# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Copyright (c) 2026 Eurekian (https://eurekian.github.io) — Non-Commercial Study Only

import os
import sys

# 让 pytest 从项目根导入 src/ 与 ref/ 包（磁盘现状即真相：此文件为主控所有）
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
