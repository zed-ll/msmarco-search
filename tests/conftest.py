"""只为本项目单元测试设置 src 导入路径。

这里不会下载、伪造或替换任何训练/评测数据；真实指标只能由服务器上的官方数据流程产生。
"""

from __future__ import annotations

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
