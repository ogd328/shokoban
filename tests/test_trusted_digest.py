"""許可したAIで要約・5欄・やることを1回で作る部分（``shokoban.trusted_digest``）の試験。文はすべて架空."""

from __future__ import annotations

import json
import stat
from pathlib import Path

import pytest

from shokoban.case_chat import answer_case_question
from shokoban.cloud_memo import CloudMemoError
from shokoban.mac_app import MacAppPaths
from shokoban.mask_r3 import mask_lines
from shokoban.name_dict import KIND_ORG, KIND_PERSON
from shokoban.reader_stage5 import ReaderReply
from shokoban.trusted_digest import (
    ASKED_COLUMNS,
    build_digest_prompt,
    digest_path,
    fake_digest_reply,
    load_digest,
    make_digest,
    mask_digest,
    parse_digest,
    save_digest,
    set_todo_done,
    share_text,
    terms_for_digest,
    ai_settings_path,
    fits_local,
    load_trusted_setting,
    save_trusted_setting,
    trusted_reader,
    trusted_reader_from_env,
)

SENTENCES = ["高梨が見積書を来週までに送ります。", "振込は架空銀行の口座でお願いします。", "ロゴは青に決めましょう。"]
REPLY = {
    "summary": "高梨が見積書を送る。振込先は架空銀行。",
    "details": ["ロゴの色を相談した。"],
    "decisions": [{"内容": "ロゴは青にする", "根拠": [3, 9]}],
    "todos": [{"内容": "見積書を送る", "担当": "高梨", "期限": "来週まで", "根拠": [1]}, "こわれた項目"],
    "columns": {"こちらがやること": [{"内容": "見積書を架空銀行あてにも送る", "根拠": [1]}]},
    "names": [{"語": "高梨", "種類": "人名"}, {"語": "架空銀行", "種類": "社名"}, {"語": "記録に無い名前", "種類": "人名"}],
}


def reader(prompt: str) -> ReaderReply:
    return ReaderReply(text=json.dumps(REPLY, ensure_ascii=False), model="spy")


def paths_in(root: Path) -> MacAppPaths:
    return MacAppPaths(
        work_dir=root, store_root=root / "store", inbox=root / "i", outbox=root / "o", held=root / "h",
        runtime_config=root / "r.json",
    )


@pytest.mark.parametrize(
    ("kind", "url", "model", "ok"),
    [
        ("ollama", "", "deepseek-v4.1-flash:cloud", True),
        ("ollama", "https://ollama.com/v1", "deepseek-v4.1-flash", True),
        ("local", "http://127.0.0.1:1234/v1", "gemma", True),
        ("local", "", "deepseek-v4.1-flash:cloud", False),
        ("local", "https://ollama.com/v1", "gemma", False),
        ("ollama", "https://api.example.com/v1", "x", False),
        ("ollama", "https://ollama.com.example.com/v1", "x", False),
        ("claude", "", "x", False),
        ("ollama", "", "", False),
    ],
)
def test_only_this_machine_or_ollama_may_receive_the_full_text(monkeypatch, kind, url, model, ok) -> None:
    monkeypatch.setenv("SHOKOBAN_TRUSTED_READER", kind)
    monkeypatch.setenv("SHOKOBAN_TRUSTED_URL", url)
    monkeypatch.setenv("SHOKOBAN_TRUSTED_MODEL", model)
    if ok:
        assert callable(trusted_reader_from_env()[0])
    else:
        with pytest.raises(CloudMemoError):
            trusted_reader_from_env()


def test_the_masked_reader_setting_never_enables_the_full_text_reader(monkeypatch) -> None:
    monkeypatch.delenv("SHOKOBAN_TRUSTED_READER", raising=False)
    monkeypatch.setenv("SHOKOBAN_CLOUD_READER", "opus")
    assert trusted_reader_from_env()[0] is None


def test_digest_is_parsed_saved_privately_and_keeps_done_marks(tmp_path: Path) -> None:
    record = make_digest(SENTENCES, reader=reader)
    digest = record["digest"]
    assert record["dropped"] == 2
    assert digest["decisions"] == [{"内容": "ロゴは青にする", "根拠": [3]}]
    assert digest["names"] == [["高梨", KIND_PERSON], ["架空銀行", KIND_ORG]]
    assert set(digest["columns"]) == set(ASKED_COLUMNS)
    path = digest_path(paths_in(tmp_path), "synthetic", "c001", "m001")
    save_digest(path, record)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    set_todo_done(path, 0, "見積書を送る", True)
    with pytest.raises(CloudMemoError):
        set_todo_done(path, 0, "別の作業", True)
    again = make_digest(SENTENCES, reader=reader, previous=load_digest(path))
    assert again["digest"]["todos"][0]["済み"] is True


def test_shared_text_hides_names_from_any_source() -> None:
    digest = make_digest(SENTENCES, reader=reader)["digest"]
    masked, _ = mask_digest(digest, terms_for_digest(digest, None, []))
    text = share_text(masked)
    assert "高梨" not in text and "架空銀行" not in text
    assert "担当: 〈名前1〉" in text and "ロゴは青にする" in text
    digest["names"] = []  # AIが挙げ忘れても、GiNZA・決まりの候補で伏せる
    masked, _ = mask_digest(digest, terms_for_digest(digest, None, [("高梨", KIND_PERSON), ("架空銀行", KIND_ORG)]))
    assert "高梨" not in share_text(masked) and "架空銀行" not in share_text(masked)


def test_mask_lines_hides_only_the_clause_and_person_can_show_it() -> None:
    lines = ["母の介護があるので、チラシの納品は来週にする", "費用は38000円"]
    masked, _ = mask_lines(lines)
    assert "介護" not in masked[0] and "チラシの納品は来週にする" in masked[0]
    assert "38000" not in masked[1]
    shown, _ = mask_lines(lines, show_circumstances=[1, 2])
    assert shown[0] == lines[0] and "38000" not in shown[1]


@pytest.mark.parametrize("text", [None, "こわれた返事", "[]", '{"summary":"a","columns":{}}'])
def test_unreadable_reply_is_refused(text) -> None:
    assert parse_digest(text, SENTENCES)[0] is None
    with pytest.raises(CloudMemoError):
        make_digest(SENTENCES, reader=lambda p: ReaderReply(text=text, model="x"))


def test_fake_reply_fits_the_format() -> None:
    assert parse_digest(fake_digest_reply(build_digest_prompt(SENTENCES)), SENTENCES)[0] is not None


def test_chat_passes_recent_turns_and_uses_them_to_pick_records() -> None:
    class Store:
        def list_meetings(self, customer_id):
            return [{"meeting_status": "confirmed", "occurred_at": "2026-12-01", "title": "打ち合わせ", "details": "チラシの納期は12月20日。"}]

        def current_information(self, customer_id):
            return []

    prompts: list[str] = []
    answer = answer_case_question(
        Store(), "c", "それはいつ？", generate=lambda p: prompts.append(p) or "12月20日です",
        history=[("チラシの納期は？", "決まっています")],
    )
    assert answer.answer == "12月20日です" and "チラシの納期は？" in prompts[0] and "これまでの会話" in prompts[0]


def test_screen_setting_wins_over_env_and_only_allows_local_or_ollama(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("SHOKOBAN_TRUSTED_READER", "fake")
    monkeypatch.delenv("SHOKOBAN_TRUSTED_URL", raising=False)
    path = ai_settings_path(paths_in(tmp_path), "real")
    local = lambda: (reader, "gemma")  # noqa: E731
    assert trusted_reader(path, local=local)[1] == "fake"
    save_trusted_setting(path, "local")
    assert trusted_reader(path, local=local) == (reader, "ローカルLLM（gemma）")
    save_trusted_setting(path, "ollama", "deepseek-v4.1-flash:cloud")
    assert trusted_reader(path, local=local)[1] == "Ollama Cloud（deepseek-v4.1-flash:cloud）"
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    for source, model in (("opus", ""), ("openai", "x:cloud"), ("ollama", ""), ("ollama", "gemma"), ("ollama", "a b:cloud")):
        with pytest.raises(CloudMemoError):
            save_trusted_setting(path, source, model)
    save_trusted_setting(path, "off")
    assert trusted_reader(path, local=local)[0] is None
    path.write_text("こわれた", encoding="utf-8")
    with pytest.raises(CloudMemoError):
        load_trusted_setting(path)
    assert ai_settings_path(paths_in(tmp_path), "synthetic") != path


def test_local_length_check() -> None:
    assert fits_local("あ" * 1000, 8192, 3000)
    assert not fits_local("あ" * 10000, 8192, 3000)
