"""要約（``shokoban.cloud_minutes``）と番号つきの札の試験。読む役はスパイ。文はすべて架空."""

from __future__ import annotations

import json
import stat
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import pytest

from shokoban.cloud_memo import CloudMemoError
from shokoban.cloud_minutes import (
    build_minutes_prompt,
    fake_minutes_reply,
    load_minutes,
    make_minutes,
    minutes_path,
    minutes_text,
    parse_minutes,
    restore_names,
    restored_minutes,
    save_edited_minutes,
    save_minutes,
)
from shokoban.mac_app import MacAppPaths
from shokoban.mask_r3 import mask_r3, without_numbers
from shokoban.name_dict import empty_dict
from shokoban.reader_stage5 import ReaderReply
from shokoban.send_review import approval_path, final_masked, payload_digest, prepare_send_review, save_approval

SENTENCES = [
    "高梨さんが見積書を来週までに送ります。",
    "チラシの原案は大槻さんにお願いします。",
    "では高梨さん、よろしくお願いします。",
]
NOW = datetime(2026, 12, 13, tzinfo=timezone.utc)
REPLY = {
    "summary": "〈名前1〉が見積書を送る。",
    "details": ["チラシは〈名前2〉が作る。"],
    "decisions": [{"内容": "チラシを作る", "根拠": [2, 99, "x"]}],
    "todos": [{"内容": "見積書を送る", "担当": "〈名前1〉", "期限": "来週", "根拠": [1]}, {"担当": "内容なし"}],
}


@pytest.fixture
def approved(tmp_path: Path):
    review = prepare_send_review(SENTENCES, name_dict=empty_dict(), candidates=[], number_names=True)
    paths = MacAppPaths(
        work_dir=tmp_path, store_root=tmp_path / "store", inbox=tmp_path / "i", outbox=tmp_path / "o",
        held=tmp_path / "h", runtime_config=tmp_path / "r.json",
    )
    path = approval_path(paths, "synthetic", "c001", "m001")
    save_approval(path, review, [], reviewed_at=NOW, read_all=True)
    return final_masked(review), path, paths


def test_numbers_keep_the_same_person_together_and_mask_the_same_places() -> None:
    plain = mask_r3(SENTENCES)
    numbered = mask_r3(SENTENCES, number_names=True)
    texts = [r.text for r in numbered.records]
    assert texts[0].startswith("〈名前1〉") and "〈名前2〉" in texts[1] and "〈名前1〉" in texts[2]
    assert without_numbers(numbered) == plain
    assert dict(numbered.name_labels) == {"〈名前1〉": "高梨", "〈名前2〉": "大槻"}
    assert plain.name_labels == ()


def test_name_table_never_leaves_in_payload_json_repr_or_prompt() -> None:
    masked = mask_r3(SENTENCES, number_names=True)
    for out in (json.dumps(masked.reader_payload(), ensure_ascii=False), json.dumps(masked.to_json(), ensure_ascii=False),
                repr(masked), build_minutes_prompt(masked)):
        assert "高梨" not in out and "大槻" not in out


def test_make_minutes_sends_masked_text_and_restores_names_locally(approved) -> None:
    masked, path, paths = approved
    prompts: list[str] = []

    def reader(prompt: str) -> ReaderReply:
        prompts.append(prompt)
        return ReaderReply(text=json.dumps(REPLY, ensure_ascii=False), model="spy")

    record = make_minutes(masked, approval_file=path, reader=reader)
    assert len(prompts) == 1 and "高梨" not in prompts[0]
    assert record["dropped"] == 1
    assert record["minutes"]["decisions"][0]["根拠"] == [2]
    shown = restored_minutes(record)
    assert shown["summary"] == "高梨が見積書を送る。"
    assert shown["todos"][0]["担当"] == "高梨"
    target = minutes_path(paths, "synthetic", "c001", "m001")
    save_minutes(target, record)
    assert stat.S_IMODE(target.stat().st_mode) == 0o600
    save_edited_minutes(target, "直した版")
    loaded = load_minutes(target)
    assert loaded["edited"] == "直した版" and loaded["minutes"] == record["minutes"]
    assert "担当: 高梨／期限: 来週" in minutes_text(shown)


def test_make_minutes_refuses_unapproved_or_changed_content(approved, tmp_path: Path) -> None:
    masked, path, _ = approved
    changed = replace(masked, records=(replace(masked.records[0], text="別の文"), *masked.records[1:]))

    def never(prompt: str):
        raise AssertionError("呼んではいけない")

    with pytest.raises(CloudMemoError):
        make_minutes(changed, approval_file=path, reader=never)
    with pytest.raises(CloudMemoError):
        make_minutes(masked, approval_file=tmp_path / "none.json", reader=never)


def test_approval_before_numbering_matches_the_unnumbered_payload(approved) -> None:
    masked, _, _ = approved
    old = prepare_send_review(SENTENCES, name_dict=empty_dict(), candidates=[])
    assert payload_digest(without_numbers(masked)) == payload_digest(final_masked(old))
    assert payload_digest(masked) != payload_digest(final_masked(old))


@pytest.mark.parametrize("text", [None, "", "こわれた返事", "[]", '{"summary":"a"}', '{"summary":"","details":[],"decisions":[],"todos":[]}'])
def test_unreadable_replies_are_refused(text, approved) -> None:
    masked, path, _ = approved
    assert parse_minutes(text, [1])[0] is None
    with pytest.raises(CloudMemoError):
        make_minutes(masked, approval_file=path, reader=lambda p: ReaderReply(text=text, model="x"))


def test_fenced_reply_is_read_and_unknown_label_stays(approved) -> None:
    masked, _, _ = approved
    parsed, _ = parse_minutes("```json\n" + json.dumps(REPLY, ensure_ascii=False) + "\n```", [1, 2, 3])
    assert parsed is not None
    assert restore_names("〈名前9〉と〈名前1〉", masked.name_labels) == "〈名前9〉と高梨"
    assert parse_minutes(fake_minutes_reply(build_minutes_prompt(masked)), [1, 2, 3])[0] is not None
