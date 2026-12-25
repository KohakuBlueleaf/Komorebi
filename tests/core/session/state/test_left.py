from types import SimpleNamespace

from komorebi.session import process
from komorebi.session.dispatch import left


def test_a_card_a_live_process_holds_is_never_touched(monkeypatch):
    opened = []
    monkeypatch.setattr(left, "DriverFile", opened.append)
    monkeypatch.setattr(left.mock, "active", lambda: False)
    monkeypatch.delenv(process.MOCK, raising=False)
    monkeypatch.setattr(process, "card_arch", lambda card: "blackhole")
    monkeypatch.setattr(process, "chip_holder", lambda card, path=None: 4242)
    assert not left.take_back(0, SimpleNamespace(hart_words=opened.append))
    assert opened == []
