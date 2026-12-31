import json
from datetime import date
from http.client import HTTPConnection
from threading import Thread

import numpy as np
import pandas as pd
import pytest

from src.cli import main
from src.data import DataCache, MarketDataRequest
from src.data.sessions import expected
from src.lab.server import page, server


@pytest.mark.parametrize("persist", [False, True])
def test_lab(tmp_path, capsys, persist):
    start, end = date(2023, 1, 3), date(2024, 7, 1)
    days = expected(start, end)
    for i, s in enumerate(["SPY", "QQQ"]):
        values = 100 + np.sin(np.arange(len(days)) * 0.1 + i)
        frame = pd.DataFrame(
            {key: values for key in ["open", "high", "low", "close", "adj_close"]},
            index=days,
        )
        frame["volume"] = 100
        DataCache(tmp_path).save(frame, MarketDataRequest(s, start, end))
    with server(tmp_path, 0, tmp_path / "history.db" if persist else None) as http:
        assert http.server_address[0] == "127.0.0.1"
        worker = Thread(target=http.serve_forever, daemon=True)
        worker.start()

        def send(path, options=None, headers=None):
            conn = HTTPConnection(*http.server_address, timeout=10)
            conn.request(
                "POST" if options is not None else "GET",
                path,
                json.dumps(options) if options is not None else None,
                {"Content-Type": "application/json", **(headers or {})},
            )
            res = conn.getresponse()
            payload = res.read()
            conn.close()
            return res.status, payload

        try:
            assert send("/")[0] == 200
            assert json.loads(send("/symbols")[1]) == ["QQQ", "SPY"]
            assert send("/", headers={"Host": "external.test"})[0] == 403
            assert send("/study", {}, {"Origin": "https://external.test"})[0] == 403
            assert send("/study", {"cache_dir": "/tmp"})[0] == 400
            opts = {
                "start": str(start),
                "end": str(end),
                "symbols": ["SPY", "QQQ"],
                "benchmark": "SPY",
                "style": "both",
                "train": 126,
                "test": 63,
            }
            status, body = send("/study", opts)
            assert status == 200
            study = json.loads(body)
            assert study["scenarios"]["paths"] == 1000
            assert len(study["ranking"]) == 14
            if persist:
                revision = study.pop("revision")
                assert revision["version"] == 1
                status, payload = send(
                    "/draft", {"idea": "Momentum on QQQ and SPY top 1"}
                )
                assert status == 200
                draft = json.loads(payload)
                assert draft["style"] == "momentum"
                assert len(json.loads(send("/history")[1])) == 1
                revised = {**opts, **draft, "lookback": 10, "capital": 10}
                status, payload = send("/study", revised)
                assert status == 200, payload
                assert json.loads(payload)["revision"]["version"] == 2
                assert json.loads(send("/history/1")[1]) == dict(
                    study, revision=revision
                )
                status, report = send("/report/1")
                assert status == 200 and b"Portfolio study" in report
            assert send("/study", dict(opts, symbols=["MISSING"]))[0] == 400
        finally:
            http.shutdown()
            worker.join()
    assert (
        main(
            [
                "portfolio-study",
                "SPY",
                "QQQ",
                "--train",
                "126",
                "--test",
                "63",
                "--start",
                str(start),
                "--end",
                str(end),
                "--cache-dir",
                str(tmp_path),
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out) == study
    assert "</script><script>" not in page({"test": "</script><script>"})
