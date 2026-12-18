import pytest

from trace_edu.data import Item, half_up, load_asap, load_mohler, overlaps, split

SIZES = {"router_train": 8, "dev": 8, "calibration": 14}


def items(n_questions=5, per=10):
    return [Item(id=f"q{q}.{i}", dataset="t", question_id=str(q), question="Q",
                 reference_answer="R", student_answer="A", mark_raw=4.5, mark=5, max_mark=5)
            for q in range(n_questions) for i in range(per)]


def test_split_sizes_no_overlap_all_used():
    m = split(items(), SIZES, 42)
    assert [len(v) for v in m.values()] == [8, 8, 14, 20]
    assert overlaps(m) == 0
    assert set().union(*m.values()) == {it.id for it in items()}


def test_split_covers_every_question():
    for ids in split(items(), SIZES, 42).values():
        assert {i.split(".")[0] for i in ids} == {f"q{q}" for q in range(5)}


def test_split_is_reproducible_and_order_independent():
    assert split(items(), SIZES, 42) == split(items()[::-1], SIZES, 42)
    assert split(items(), SIZES, 42) != split(items(), SIZES, 43)


def test_marks():
    assert [half_up(x) for x in (0.5, 2.5, 3.49, 4.5)] == [1, 3, 3, 5]
    with pytest.raises(ValueError):
        Item(**{**items()[0].model_dump(), "mark": 6})


def test_load_mohler(tmp_path):
    for d in ("docs", "raw", "scores/1.1"):
        (tmp_path / d).mkdir(parents=True)
    (tmp_path / "docs/files").write_text("1.1\n#1.2\n")
    (tmp_path / "raw/questions").write_text("1.1 What?\n")
    (tmp_path / "raw/answers").write_text("1.1 This.\n")
    (tmp_path / "raw/1.1").write_bytes(b"1.1 a &lt; b<br><br>\n1.1 caf\xe9\n")
    (tmp_path / "scores/1.1/ave").write_text("4.5\n0\n")
    a, b = load_mohler(tmp_path)
    assert (a.student_answer, a.mark, b.student_answer) == ("a < b", 5, "café")


def test_load_asap(tmp_path):
    f = tmp_path / "train.tsv"
    f.write_text('Id\tEssaySet\tScore1\tScore2\tEssayText\n1\t1\t2\t2\tsaid "x"\n2\t9\t1\t1\ty\n')
    (it,) = load_asap(f, {1: {"question": "Q", "max_mark": 3}})
    assert (it.mark, it.student_answer, it.reference_answer) == (2, 'said "x"', None)
