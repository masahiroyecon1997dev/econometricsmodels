"""重み付き2SLSの R `ivreg2r` 呼び出し（`run_ivreg2r_weighted.R`）。"""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

_R_SCRIPT = Path(__file__).resolve().parent / "run_ivreg2r_weighted.R"


def run_ivreg2r_weighted(
    csv_path: Path,
    y: str,
    x_exog: list[str],
    x_endog: list[str],
    instruments: list[str],
    configs: dict[str, dict],
) -> dict:
    """`ivreg2r::ivreg2(weights=)`の値を得る。

    Args:
        csv_path: データCSV。
        y: 被説明変数の列名。
        x_exog: 外生変数の列名（切片は`ivreg2`が自動で足す）。
        x_endog: 内生変数の列名。
        instruments: 除外操作変数の列名。
        configs: 名前をキーにした設定の辞書。各値は`weight`（重みの列名）・
            `vcov`（`"classical"`・`"robust"`・`"cluster"`・`"HAC"`）と、必要に応じて
            `cluster`・`bw`・`tvar`・`noconstant`（`run_ivreg2r_weighted.R`のヘッダ参照）。

    Returns:
        設定の名前をキーにした辞書。値は`coef`・`se`・`r_squared`・`overid`・
        `weak_cd`・`underid_lm`（`run_ivreg2r_weighted.R`のヘッダ参照）。

    Raises:
        RuntimeError: Rスクリプトが非ゼロ終了した場合（stderrを添えて送出）。
    """
    with tempfile.TemporaryDirectory() as tmp:
        config_path = Path(tmp) / "configs.json"
        config_path.write_text(json.dumps(configs))
        cmd = [
            "Rscript",
            str(_R_SCRIPT),
            str(csv_path),
            y,
            ",".join(x_exog),
            ",".join(x_endog),
            ",".join(instruments),
            str(config_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Rscript failed (exit {proc.returncode}): {proc.stderr}"
        )
    return json.loads(proc.stdout)
